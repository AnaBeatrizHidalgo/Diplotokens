"""
Roda as ablações do seq2matrix (um treino completo por configuração), algumas em paralelo na mesma GPU.

Uso (na raiz do projeto):
    python -m diplo_graph03.modeling.seq2matrix.run_ablations --list                 # só mostra o plano
    python -m diplo_graph03.modeling.seq2matrix.run_ablations --workers 2            # 1 semente
    python -m diplo_graph03.modeling.seq2matrix.run_ablations --workers 3 --seeds 0 1 2
    python -m diplo_graph03.modeling.seq2matrix.run_ablations --only decoder_layers_1 edge_loss_ce

Cada execução vira models/seq2matrix/<prefixo>_<ablação>[_s<semente>]/ (config.yaml, history.jsonl, best.pt...).
O log de cada uma vai para models/seq2matrix/_logs/<nome>.log (o compare_runs ignora essa pasta).
Execuções que já têm last.pt são puladas, então dá para interromper e rodar de novo.

Base nova = a do YAML + BASE_OVERRIDES (encoder descongelado, que ganhou nas ablações anteriores).
Para comparar com a base antiga congelada, use --prefix e troque BASE_OVERRIDES.
Chaves de decodificação (edge_none_threshold etc.) NÃO entram aqui: não exigem retreino.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from diplo_graph03 import config

BASE_YAML = config.CONFIGS_DIR / "seq2matrix_base.yaml"
RUNS_DIR = config.MODELS_DIR / "seq2matrix"
LOGS_DIR = RUNS_DIR / "_logs"

# aplicado a TODAS as execuções (a "base" nova)
BASE_OVERRIDES = {"freeze_encoder": False, "early_stopping_patience": 5}

# nome -> chaves trocadas em relação à base (uma por vez, exceto onde os alvos exigem)
ABLATIONS: dict[str, dict] = {
    "base": {},
    # encoder
    "lr_encoder_1e-5": {"lr_encoder": 1e-5},
    "lr_encoder_5e-5": {"lr_encoder": 5e-5},
    # decoder
    #"decoder_layers_1": {"decoder_layers": 1},
    #"decoder_layers_4": {"decoder_layers": 4},
    "decoder_dropout_0.3": {"decoder_dropout": 0.3},
    #"patient_slot_false": {"patient_slot": False},
    # cabeças
    #"edge_features_concat": {"edge_features": "concat"},
    "edge_features_concat_diff": {"edge_features": "concat_diff"},
    "edge_hidden_256": {"edge_hidden": 256},
    "edge_dropout_0.5": {"edge_dropout": 0.5},
    # pareamento e perdas
    #"matching_text_order": {"matching": "text_order"},
    "empty_weight_0.05": {"empty_weight": 0.05},
    "empty_weight_0.3": {"empty_weight": 0.3},
    "loss_w_edges_0.5": {"loss_w_edges": 0.5},
    "loss_w_edges_2": {"loss_w_edges": 2.0},
    "edge_loss_ce": {"edge_loss": "ce"},
    "focal_gamma_1": {"focal_gamma": 1.0},
    "focal_gamma_3": {"focal_gamma": 3.0},
    "edge_neg_ratio_5": {"edge_neg_ratio": 5},
    #"edge_neg_ratio_10": {"edge_neg_ratio": 10},
    # treino
    "lr_5e-5": {"lr": 5e-5},
    "lr_3e-4": {"lr": 3e-4},
    # dados (os alvos mudam: comparar pelo F1 do grafo). Janelas maiores precisam de max_nodes/max_len maiores;
    # AJUSTE com os percentis de `python -m diplo_graph03.preprocessing.windows`.
    "window_lines_2": {"window_lines": 2, "max_nodes": 32, "max_len": 320},
    #"window_lines_3": {"window_lines": 3, "max_nodes": 44, "max_len": 448},
    "mask_digits_true": {"mask_digits": True},
}


def fmt(v) -> str:
    return str(v).lower() if isinstance(v, bool) else str(v)


def build_jobs(prefix: str, seeds: list[int] | None, only: list[str] | None) -> list[tuple[str, list[str]]]:
    jobs = []
    for abl, over in ABLATIONS.items():
        if only and abl not in only:
            continue
        for seed in (seeds if seeds else [None]):
            name = f"{prefix}_{abl}" + (f"_s{seed}" if seed is not None else "")
            sets = {**BASE_OVERRIDES, **over, **({"seed": seed} if seed is not None else {})}
            args = [sys.executable, "-m", "diplo_graph03.modeling.seq2matrix.train",
                    "--config", str(BASE_YAML), "--name", name]
            for k, v in sets.items():
                args += ["--set", f"{k}={fmt(v)}"]
            jobs.append((name, args))
    return jobs


PRINT_LOCK = threading.Lock()
PROGRESS_PREFIXES = ("ép ", "memória", "parada", "perda de treino", "AVISO")   # linhas do train.py que vão para o terminal


def run_job(name: str, args: list[str]) -> tuple[str, int, float]:
    """Roda um treino, grava o log completo e mostra no terminal uma linha por época, com o nome da execução."""
    t0 = time.time()
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}   # sem buffer e com acentos no Windows
    with open(LOGS_DIR / f"{name}.log", "w", encoding="utf-8") as log:
        proc = subprocess.Popen(args, cwd=config.PROJ_ROOT, env=env, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
        for line in proc.stdout:
            log.write(line)
            log.flush()
            if line.startswith(PROGRESS_PREFIXES):
                with PRINT_LOCK:
                    print(f"  [{name}] {line.rstrip()}", flush=True)
        proc.wait()
    return name, proc.returncode, time.time() - t0


def main() -> None:
    ap = argparse.ArgumentParser(description="Roda as ablações do seq2matrix")
    ap.add_argument("--workers", type=int, default=2, help="treinos em paralelo na mesma GPU (2 ou 3)")
    ap.add_argument("--seeds", type=int, nargs="*", default=None, help="uma execução por semente (padrão: a do YAML)")
    ap.add_argument("--prefix", default="ft", help="prefixo do nome das execuções")
    ap.add_argument("--only", nargs="*", default=None, help="só estas ablações (nomes de ABLATIONS)")
    ap.add_argument("--list", action="store_true", help="só imprime o plano")
    args = ap.parse_args()

    unknown = set(args.only or []) - set(ABLATIONS)
    if unknown:
        sys.exit(f"ablações desconhecidas: {sorted(unknown)}")

    jobs = build_jobs(args.prefix, args.seeds, args.only)
    pending = [(n, a) for n, a in jobs if not (RUNS_DIR / n / "last.pt").exists()]
    print(f"{len(jobs)} execuções no plano, {len(pending)} a rodar ({len(jobs) - len(pending)} já prontas)")
    if args.list:
        for n, a in jobs:
            print(("  pular " if (n, a) not in pending else "  rodar ") + n)
        return

    failed = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(run_job, n, a): n for n, a in pending}
        for i, f in enumerate(as_completed(futs), 1):
            name, rc, secs = f.result()
            status = "ok" if rc == 0 else f"FALHOU (código {rc}, veja _logs/{name}.log)"
            print(f"[{i}/{len(pending)}] {name}: {status} em {secs / 60:.1f} min")
            if rc != 0:
                failed.append(name)

    print("\nfalhas:", failed or "nenhuma")
    print("compare com: compare(config.MODELS_DIR / 'seq2matrix', base='%s_base')" % args.prefix)


if __name__ == "__main__":
    main()