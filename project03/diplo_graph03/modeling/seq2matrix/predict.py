"""
Inferência do seq2matrix: texto -> grafo, usando o mesmo objeto Graph das outras abordagens.

  1. decode_batch      saídas do modelo (logits) -> um Graph por janela (posições LOCAIS à janela)
  2. predict_graphs    textos de casos -> janelas -> modelo -> decodificação -> grafo do CASO (posições globais)
  3. linha de comando  checkpoint + divisão -> JSON com um grafo por caso (para a avaliação compartilhada)

Decodificação de cada janela:
  * nó: a query vira nó se P(EMPTY) < node_empty_threshold; o tipo é o melhor entre os 7 tipos reais;
  * posição: o melhor par (início, fim) com fim >= início e comprimento <= max_span_len;
  * dedupe_spans: queries que apontam para o mesmo trecho ficam só com a de maior confiança (1 - P(EMPTY));
  * aresta: entre dois slots ativos (paciente + nós mantidos), vale se P(NO_EDGE) < edge_none_threshold;
    o tipo é o melhor entre os 10 tipos. Com schema_mask, tipos incompatíveis com os tipos dos dois nós
    são bloqueados ANTES de calcular as probabilidades (o paciente é o slot 0 e vira o nó PATIENT).

Uso:
    python -m diplo_graph03.modeling.seq2matrix.predict --checkpoint models/seq2matrix/ft_base/best.pt --split val
    # trocar limiares sem retreinar (ajuste na validação):
    python -m diplo_graph03.modeling.seq2matrix.predict --checkpoint ... --split val --edge-thr 0.6 --node-thr 0.4
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from diplo_graph03 import config, schema
from diplo_graph03.modeling.seq2matrix.config import Seq2MatrixConfig
from diplo_graph03.modeling.seq2matrix.data import PAD_ID, build_tokenizer, encode_text, select_docs
from diplo_graph03.modeling.seq2matrix.model import NEG
from diplo_graph03.modeling.seq2matrix.train import load_checkpoint, pick_device, to_device
from diplo_graph03.preprocessing import dataset
from diplo_graph03.preprocessing import windows as W
from diplo_graph03.schema import Graph, GraphEdge, GraphNode

# os ids dos 7 tipos de nó coincidem com os 7 primeiros ids da máscara de esquema
assert schema.MASK_TYPES[: schema.EMPTY_ID] == schema.NODE_TYPES


# ================================================================ 1. Decodificação


@torch.no_grad()
def decode_batch(out: dict, batch: dict, cfg: Seq2MatrixConfig) -> list[Graph]:
    """
    out: saída do modelo. batch: precisa de offsets [B, L, 2], texts e doc_ids (ver _inference_batch).
    Devolve um Graph por janela; as posições dos nós são relativas ao texto da janela.
    """
    dev = out["type_logits"].device
    B, C, _ = out["type_logits"].shape
    off, N = cfg.patient_offset, cfg.num_slots

    # ---- nós: existência, tipo e posição
    p_type = out["type_logits"].float().softmax(-1)                        # [B, C, 8]
    p_empty = p_type[..., schema.EMPTY_ID]
    type_id = p_type[..., :schema.EMPTY_ID].argmax(-1)                     # melhor tipo REAL
    log_s = out["start_logits"].float().log_softmax(-1)                    # [B, C, L]
    log_e = out["end_logits"].float().log_softmax(-1)
    L = log_s.size(-1)
    score = log_s.unsqueeze(-1) + log_e.unsqueeze(-2)                      # [B, C, L, L]: (início, fim)
    ar = torch.arange(L, device=dev)
    length = ar[None, :] - ar[:, None] + 1                                 # length[s, e] = e - s + 1
    score = score.masked_fill(~((length >= 1) & (length <= cfg.max_span_len)), float("-inf"))
    best = score.flatten(2).argmax(-1)                                     # [B, C]
    start_tok, end_tok = best // L, best % L

    keep = (p_empty < cfg.node_empty_threshold).cpu()                      # [B, C]
    conf = (1.0 - p_empty).cpu()
    st, en, tid = start_tok.cpu(), end_tok.cpu(), type_id.cpu()

    if cfg.dedupe_spans:                                                   # mesmo trecho: fica o mais confiante
        for b in range(B):
            best_of = {}
            for c in torch.nonzero(keep[b]).flatten().tolist():
                key = (int(st[b, c]), int(en[b, c]))
                other = best_of.get(key)
                if other is None:
                    best_of[key] = c
                elif conf[b, c] > conf[b, other]:
                    keep[b, other] = False
                    best_of[key] = c
                else:
                    keep[b, c] = False

    # ---- arestas: máscara de esquema, existência e tipo
    empty_mask_id = schema.MASK_TYPE_TO_ID[schema.EMPTY]
    slot_type = torch.full((B, N), empty_mask_id, dtype=torch.long, device=dev)
    if cfg.patient_slot:
        slot_type[:, 0] = schema.MASK_TYPE_TO_ID[schema.PATIENT]
    slot_type[:, off:] = torch.where(keep.to(dev), type_id, torch.full_like(type_id, empty_mask_id))

    logits = out["edge_logits"].float()                                    # [B, N, N, 11]
    if cfg.schema_mask:
        table = torch.tensor(schema.edge_mask_table(), dtype=torch.bool, device=dev)
        allowed = table[slot_type[:, :, None], slot_type[:, None, :]]      # [B, N, N, 11]
        logits = logits.masked_fill(~allowed, NEG)
    p_edge = logits.softmax(-1)
    p_none = p_edge[..., schema.NO_EDGE_ID].cpu()
    etype = p_edge[..., :schema.NO_EDGE_ID].argmax(-1).cpu()

    # ---- monta um Graph por janela
    offsets = batch["offsets"].cpu()
    graphs = []
    for b in range(B):
        nodes, slot_to_node = [], {}
        if cfg.patient_slot:
            nodes.append(GraphNode(schema.PATIENT, [], ""))
            slot_to_node[0] = 0
        kept = sorted(torch.nonzero(keep[b]).flatten().tolist(), key=lambda c: int(offsets[b, st[b, c], 0]))
        for c in kept:
            a, e = int(offsets[b, st[b, c], 0]), int(offsets[b, en[b, c], 1])
            nodes.append(GraphNode(schema.NODE_TYPES[int(tid[b, c])], [(a, e)], batch["texts"][b][a:e]))
            slot_to_node[c + off] = len(nodes) - 1
        edges = []
        for i, ni in slot_to_node.items():
            for j, nj in slot_to_node.items():
                if i != j and float(p_none[b, i, j]) < cfg.edge_none_threshold:
                    edges.append(GraphEdge(schema.EDGE_TYPES[int(etype[b, i, j])], ni, nj))
        graphs.append(Graph(nodes, edges, batch["doc_ids"][b]))
    return graphs


# ================================================================ 2. Do texto ao grafo do caso


def _inference_batch(chunk: list, encs: list) -> dict:
    """Lote de janelas SEM gabarito (padding e máscaras, como o collate de data.py)."""
    B, L = len(chunk), max(len(e["input_ids"]) for e in encs)
    input_ids = torch.full((B, L), PAD_ID, dtype=torch.long)
    attention_mask = torch.zeros(B, L, dtype=torch.long)
    offsets = torch.zeros(B, L, 2, dtype=torch.long)
    for b, e in enumerate(encs):
        n = len(e["input_ids"])
        input_ids[b, :n] = torch.tensor(e["input_ids"])
        attention_mask[b, :n] = torch.tensor(e["attention_mask"])
        offsets[b, :n] = torch.tensor(e["offsets"])
    return {"input_ids": input_ids, "attention_mask": attention_mask, "offsets": offsets,
            "token_mask": offsets[..., 1] > offsets[..., 0],
            "texts": [w.text for w in chunk], "doc_ids": [w.doc_id for w in chunk]}


@torch.no_grad()
def predict_graphs(model, tokenizer, cases: dict, device, cfg: Seq2MatrixConfig | None = None,
                   batch_size: int = 32) -> dict:
    """
    cases: {id do caso: texto}. Devolve {id: Graph do caso}, com posições no texto do caso.
    `cfg` serve para trocar só chaves de decodificação (limiares, schema_mask, dedupe_spans); o resto
    deve ser o da configuração com que o modelo foi treinado.
    """
    cfg = cfg or model.cfg
    model.eval()
    windows = []
    for doc_id, text in cases.items():
        windows += W.make_windows_from_text(doc_id, text, cfg.window_lines)

    local = {}                                                             # (caso, janela) -> Graph local
    for i in range(0, len(windows), batch_size):
        chunk = windows[i:i + batch_size]
        batch = _inference_batch(chunk, [encode_text(w.text, tokenizer, cfg) for w in chunk])
        batch = to_device(batch, device)
        out = model(batch["input_ids"], batch["attention_mask"], batch["token_mask"])
        for w, g in zip(chunk, decode_batch(out, batch, cfg)):
            local[(w.doc_id, w.index)] = g

    by_doc = {}
    for w in windows:
        by_doc.setdefault(w.doc_id, []).append(w)
    return {doc_id: W.merge_window_graphs(ws, [local[(doc_id, w.index)] for w in ws], doc_id)
            for doc_id, ws in by_doc.items()}


# ================================================================ 3. Linha de comando


def main() -> None:
    ap = argparse.ArgumentParser(description="Predição do seq2matrix (um grafo por caso, em JSON)")
    ap.add_argument("--checkpoint", required=True, help="best.pt ou last.pt de uma execução")
    ap.add_argument("--split", default="val", choices=["train", "val", "test", "all"])
    ap.add_argument("--out", default=None, help="JSON de saída (padrão: pred_<split>.json ao lado do checkpoint)")
    ap.add_argument("--data", default=str(config.MACCROBAT_GRAFO_DIR))
    ap.add_argument("--splits", default=str(config.SPLITS_JSON))
    ap.add_argument("--device", default="auto")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--node-thr", type=float, default=None, help="node_empty_threshold")
    ap.add_argument("--edge-thr", type=float, default=None, help="edge_none_threshold")
    ap.add_argument("--no-schema-mask", action="store_true", help="desliga a máscara de esquema")
    args = ap.parse_args()

    if args.split == "test":
        print("AVISO: o conjunto de teste só deve ser usado no final, uma vez, com a configuração já escolhida.")

    device = pick_device(args.device)
    model, ck = load_checkpoint(args.checkpoint, device)
    over = model.cfg.to_dict()
    if args.node_thr is not None:
        over["node_empty_threshold"] = args.node_thr
    if args.edge_thr is not None:
        over["edge_none_threshold"] = args.edge_thr
    if args.no_schema_mask:
        over["schema_mask"] = False
    cfg = Seq2MatrixConfig.from_dict(over)

    docs = dataset.load_docs(args.data)
    if args.split != "all":
        docs = select_docs(docs, dataset.load_splits(args.splits)[args.split])
    cases = {d.id: d.text for d in docs}
    print(f"{len(cases)} casos ({args.split}) | dispositivo: {device} | época do checkpoint: {ck.get('epoch', '?')}")

    graphs = predict_graphs(model, build_tokenizer(cfg.encoder_name), cases, device, cfg, args.batch_size)

    out = Path(args.out) if args.out else Path(args.checkpoint).parent / f"pred_{args.split}.json"
    meta = {"checkpoint": str(args.checkpoint), "split": args.split, "epoch": ck.get("epoch"),
            "node_empty_threshold": cfg.node_empty_threshold, "edge_none_threshold": cfg.edge_none_threshold,
            "schema_mask": cfg.schema_mask, "dedupe_spans": cfg.dedupe_spans}
    out.write_text(json.dumps({"meta": meta, "graphs": {k: g.to_dict() for k, g in graphs.items()}},
                              ensure_ascii=False), encoding="utf-8")
    n_nodes = sum(len(g.nodes) for g in graphs.values())
    n_edges = sum(len(g.edges) for g in graphs.values())
    valid, total = (sum(x) for x in zip(*(g.edge_validity() for g in graphs.values())))
    print(f"nós previstos: {n_nodes} | arestas previstas: {n_edges} | arestas válidas no esquema: {valid}/{total}")
    print(f"salvo em {out}")


if __name__ == "__main__":
    main()