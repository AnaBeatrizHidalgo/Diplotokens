"""
Treino do seq2matrix.

Uso (na raiz do projeto):
    # teste de sanidade: o modelo precisa conseguir MEMORIZAR 16 janelas (perda perto de zero)
    python -m diplo_graph03.modeling.seq2matrix.train --config configs/seq2matrix_base.yaml --overfit 16

    # treino de verdade (treino do splits.json; validação, se houver, para escolher o melhor ponto)
    python -m diplo_graph03.modeling.seq2matrix.train --config configs/seq2matrix_base.yaml --name base

    # trocar chaves sem editar o YAML (ablações rápidas):
    python -m diplo_graph03.modeling.seq2matrix.train --config configs/seq2matrix_base.yaml --set window_lines=2 --set max_nodes=30

Saídas em models/seq2matrix/<nome>/: config.yaml (a usada), history.jsonl (uma linha por época),
best.pt (melhor validação) e last.pt. Se o encoder está congelado, o checkpoint guarda só o resto
(o encoder volta do PubMedBERT original).

Atenção: aqui a escolha do melhor ponto usa a PERDA de validação, porque a decodificação do grafo e a
avaliação por F1 (predict.py e evaluation.py) ainda não existem. As métricas impressas (acerto de tipo,
posição exata e F1 de arestas) são diagnósticos sobre os alvos pareados, não a avaliação final.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import Subset

from diplo_graph03 import config, schema
from diplo_graph03.modeling.seq2matrix.config import Seq2MatrixConfig
from diplo_graph03.modeling.seq2matrix.data import WindowDataset, build_tokenizer, make_loader, select_docs
from diplo_graph03.modeling.seq2matrix.losses import compute_loss
from diplo_graph03.modeling.seq2matrix.matching import match
from diplo_graph03.modeling.seq2matrix.model import Seq2Matrix
from diplo_graph03.preprocessing import dataset

LOSS_KEYS = ("loss", "loss_nodes", "loss_type", "loss_span", "loss_edges")

# Valores usados no teste de sanidade (sem dropout, taxa de aprendizado maior, mais épocas).
# Qualquer --set do usuário vale mais do que estes.
OVERFIT_DEFAULTS = dict(decoder_dropout=0.0, edge_dropout=0.0, epochs=300, lr=5e-4,
                        edge_neg_ratio=None, early_stopping_patience=10_000)


# ================================================================ utilidades


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def pick_device(name: str = "auto") -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)


def to_device(batch: dict, device: torch.device) -> dict:
    return {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}


# ================================================================ checkpoints


def save_checkpoint(model: Seq2Matrix, path, extra: dict | None = None) -> None:
    """Salva configuração e pesos. Com o encoder congelado, os pesos dele não são guardados."""
    state = model.state_dict()
    if model.cfg.freeze_encoder:
        state = {k: v for k, v in state.items() if not k.startswith("encoder.")}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": model.cfg.to_dict(), "state_dict": state, **(extra or {})}, path)


def load_checkpoint(path, device="cpu", encoder=None):
    """Reconstrói o modelo a partir do checkpoint. `encoder` permite injetar um encoder (testes)."""
    ck = torch.load(path, map_location=device)
    cfg = Seq2MatrixConfig.from_dict(ck["config"])
    model = Seq2Matrix(cfg, encoder=encoder).to(device)
    missing, unexpected = model.load_state_dict(ck["state_dict"], strict=False)
    bad = [k for k in missing if not k.startswith("encoder.")]
    if bad or unexpected:
        raise RuntimeError(f"checkpoint incompatível: faltam {bad[:5]}, sobram {list(unexpected)[:5]}")
    return model, ck


# ================================================================ diagnósticos (sobre os alvos pareados)


@torch.no_grad()
def batch_counts(out: dict, m) -> Counter:
    """Contagens do lote: acertos de tipo, de posição exata e de arestas (sem a diagonal)."""
    matched = m.matched
    type_pred = out["type_logits"].argmax(-1)
    c = Counter()
    c["type_ok"] = int((type_pred[matched] == m.type_target[matched]).sum())
    c["type_n"] = int(matched.sum())
    c["empty_ok"] = int((type_pred[~matched] == schema.EMPTY_ID).sum())
    c["empty_n"] = int((~matched).sum())
    span_ok = (out["start_logits"].argmax(-1) == m.start_target) & (out["end_logits"].argmax(-1) == m.end_target)
    c["span_ok"] = int(span_ok[matched].sum())

    edge_pred = out["edge_logits"].argmax(-1)
    off_diag = ~torch.eye(edge_pred.size(1), dtype=torch.bool, device=edge_pred.device)
    pos = (m.edge_target != schema.NO_EDGE_ID) & off_diag
    pred_pos = (edge_pred != schema.NO_EDGE_ID) & off_diag
    c["edge_pos"] = int(pos.sum())
    c["edge_pred_pos"] = int(pred_pos.sum())
    c["edge_tp"] = int(((edge_pred == m.edge_target) & pos).sum())
    return c


def finalize(c: Counter) -> dict:
    ratio = lambda a, b: a / b if b else float("nan")
    prec, rec = ratio(c["edge_tp"], c["edge_pred_pos"]), ratio(c["edge_tp"], c["edge_pos"])
    p0, r0 = (0.0 if prec != prec else prec), (0.0 if rec != rec else rec)
    return {
        "type_acc": ratio(c["type_ok"], c["type_n"]),            # tipo certo nas queries pareadas
        "empty_acc": ratio(c["empty_ok"], c["empty_n"]),         # queries sem nó previstas como vazias
        "span_exact": ratio(c["span_ok"], c["type_n"]),          # início e fim certos
        "edge_precision": prec, "edge_recall": rec,
        "edge_f1": 2 * p0 * r0 / (p0 + r0) if (p0 + r0) > 0 else 0.0,
    }


# ================================================================ treino e avaliação


def _forward(model, batch, cfg, device, use_amp):
    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
        out = model(batch["input_ids"], batch["attention_mask"], batch["token_mask"])
    m = match(out, batch, cfg)
    return out, m, compute_loss(out, m, cfg)


def train_one_epoch(model, loader, optimizer, scheduler, scaler, cfg, device, use_amp) -> dict:
    model.train()
    sums, n = Counter(), 0
    for batch in loader:
        batch = to_device(batch, device)
        optimizer.zero_grad(set_to_none=True)
        _, _, res = _forward(model, batch, cfg, device, use_amp)
        scaler.scale(res["loss"]).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        for k in LOSS_KEYS:
            #sums[k] += float(res[k])
            sums[k] += float(res[k].detach())
        n += 1
    return {k: sums[k] / max(n, 1) for k in LOSS_KEYS}


@torch.no_grad()
def evaluate(model, loader, cfg, device, use_amp) -> dict:
    model.eval()
    sums, counts, n = Counter(), Counter(), 0
    for batch in loader:
        batch = to_device(batch, device)
        out, m, res = _forward(model, batch, cfg, device, use_amp)
        for k in LOSS_KEYS:
            #sums[k] += float(res[k])
            sums[k] += float(res[k].detach())
        counts.update(batch_counts(out, m))
        n += 1
    return {**{k: sums[k] / max(n, 1) for k in LOSS_KEYS}, **finalize(counts)}


def _make_scheduler(optimizer, total_steps: int, warmup_ratio: float):
    warm = max(int(total_steps * warmup_ratio), 0)

    def factor(step):
        if warm and step < warm:
            return (step + 1) / warm
        return max(0.0, (total_steps - step) / max(total_steps - warm, 1))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def fit(model, train_loader, val_loader, cfg, device, out_dir=None, log_every=1, stop_loss=None) -> list:
    """
    Laço de treino. Com val_loader, guarda o melhor ponto (menor perda de validação) em best.pt e para
    após `early_stopping_patience` épocas sem melhora. Sem val_loader, acompanha a perda de treino.
    stop_loss: para quando a perda de treino fica abaixo desse valor (usado no teste de sanidade).
    Devolve o histórico (uma entrada por época).
    """
    use_amp = bool(cfg.fp16 and device.type == "cuda")
    optimizer = torch.optim.AdamW(model.parameter_groups(), weight_decay=cfg.weight_decay)
    total = cfg.epochs * len(train_loader)
    scheduler = _make_scheduler(optimizer, total, cfg.warmup_ratio)
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)

    out_dir = Path(out_dir) if out_dir else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
        cfg.save_yaml(out_dir / "config.yaml")
        (out_dir / "history.jsonl").write_text("", encoding="utf-8")

    history, best, bad = [], float("inf"), 0
    for epoch in range(1, cfg.epochs + 1):
        t0 = time.time()
        train = train_one_epoch(model, train_loader, optimizer, scheduler, scaler, cfg, device, use_amp)
        val = evaluate(model, val_loader, cfg, device, use_amp) if val_loader is not None else None
        entry = {"epoch": epoch, "lr": optimizer.param_groups[0]["lr"], "train": train, "val": val,
                 "seconds": round(time.time() - t0, 1)}
        history.append(entry)
        if out_dir:
            with open(out_dir / "history.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(entry) + "\n")

        if epoch == 1 and device.type == "cuda":
            print(f"memória da GPU no pico (1ª época): {torch.cuda.max_memory_allocated() / 2**30:.2f} GB")
        if epoch % log_every == 0 or epoch == cfg.epochs:
            msg = (f"ép {epoch:03d}/{cfg.epochs} | treino {train['loss']:.3f} "
                   f"(tipo {train['loss_type']:.3f} pos {train['loss_span']:.3f} arestas {train['loss_edges']:.3f})")
            if val:
                msg += (f" | val {val['loss']:.3f} tipo {val['type_acc']:.2f} pos {val['span_exact']:.2f} "
                        f"arestas F1 {val['edge_f1']:.2f}")
            print(msg + f" | lr {entry['lr']:.1e} | {entry['seconds']}s")

        if val is not None:
            if val["loss"] < best:
                best, bad = val["loss"], 0
                if out_dir:
                    save_checkpoint(model, out_dir / "best.pt", {"epoch": epoch, "val_loss": best})
            else:
                bad += 1
                if bad >= cfg.early_stopping_patience:
                    print(f"parada antecipada: {bad} épocas sem melhora na validação")
                    break
        if stop_loss is not None and train["loss"] < stop_loss:
            print(f"perda de treino abaixo de {stop_loss}: parando")
            break

    if out_dir:
        save_checkpoint(model, out_dir / "last.pt", {"epoch": history[-1]["epoch"]})
    return history


# ================================================================ linha de comando


def _build_cfg(path, overrides: list[str], overfit: bool) -> Seq2MatrixConfig:
    base = Seq2MatrixConfig.from_yaml(path).to_dict() if path else Seq2MatrixConfig().to_dict()
    if overfit:
        base.update(OVERFIT_DEFAULTS)
    for item in overrides:
        key, _, value = item.partition("=")
        base[key.strip()] = yaml.safe_load(value)
    return Seq2MatrixConfig.from_dict(base)


def _pick_overfit_subset(ds: WindowDataset, n: int) -> Subset:
    """As n primeiras janelas com pelo menos 2 nós (janelas triviais não testam nada)."""
    idx = [i for i, ex in enumerate(ds.examples) if ex["node_types"].numel() >= 2][:n]
    if not idx:
        raise RuntimeError("nenhuma janela com 2 nós ou mais")
    return Subset(ds, idx)


def main() -> None:
    ap = argparse.ArgumentParser(description="Treino do seq2matrix")
    ap.add_argument("--config", default=str(config.CONFIGS_DIR / "seq2matrix_base.yaml"))
    ap.add_argument("--set", action="append", default=[], metavar="CHAVE=VALOR", help="troca uma chave da configuração")
    ap.add_argument("--overfit", type=int, default=0, metavar="N", help="teste de sanidade com N janelas")
    ap.add_argument("--name", default=None, help="nome da execução (pasta em models/seq2matrix/)")
    ap.add_argument("--device", default="auto", help="auto, cuda ou cpu")
    ap.add_argument("--data", default=str(config.MACCROBAT_GRAFO_DIR))
    ap.add_argument("--splits", default=str(config.SPLITS_JSON))
    args = ap.parse_args()

    overfit = args.overfit > 0
    cfg = _build_cfg(args.config, args.set, overfit)
    if overfit:
        cfg = Seq2MatrixConfig.from_dict({**cfg.to_dict(), "batch_size": min(cfg.batch_size, args.overfit)})
    set_seed(cfg.seed)
    device = pick_device(args.device)
    print(f"dispositivo: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    docs = dataset.load_docs(args.data)
    splits = dataset.load_splits(args.splits)
    tok = build_tokenizer(cfg.encoder_name)

    train_ds = WindowDataset(select_docs(docs, splits["train"]), cfg, tok)
    train_ds.print_report()
    val_ids = splits.get("val") or splits.get("validation")
    val_ds = WindowDataset(select_docs(docs, val_ids), cfg, tok) if val_ids and not overfit else None
    if not overfit and val_ds is None:
        print("AVISO: o splits.json não tem validação; acompanhando só a perda de treino.")

    if overfit:
        train_ds = _pick_overfit_subset(train_ds, args.overfit)
        print(f"teste de sanidade com {len(train_ds)} janelas")
    train_loader = make_loader(train_ds, cfg, shuffle=not overfit)
    val_loader = make_loader(val_ds, cfg) if val_ds is not None else None

    model = Seq2Matrix(cfg).to(device)
    trainable, total = model.count_parameters()
    print(f"parâmetros treináveis: {trainable / 1e6:.2f} M de {total / 1e6:.1f} M")

    name = args.name or ("overfit" if overfit else time.strftime("run_%Y%m%d_%H%M%S"))
    out_dir = config.MODELS_DIR / "seq2matrix" / name
    history = fit(model, train_loader, val_loader, cfg, device, out_dir,
                  log_every=10 if overfit else 1, stop_loss=0.02 if overfit else None)

    if overfit:
        use_amp = bool(cfg.fp16 and device.type == "cuda")
        res = evaluate(model, make_loader(train_ds, cfg), cfg, device, use_amp)
        print("\nresultado do teste de sanidade (nas mesmas janelas do treino):")
        for k in ("loss", "type_acc", "empty_acc", "span_exact", "edge_precision", "edge_recall", "edge_f1"):
            print(f"  {k:>15}: {res[k]:.3f}")
        ok = res["type_acc"] >= 0.95 and res["span_exact"] >= 0.95 and res["edge_f1"] >= 0.9
        print("\nSANIDADE OK: o modelo consegue memorizar." if ok else
              "\nNÃO memorizou: há algo a investigar (dados, pareamento, perdas ou taxa de aprendizado).")
    print(f"\nsaídas em {out_dir}")


if __name__ == "__main__":
    main()