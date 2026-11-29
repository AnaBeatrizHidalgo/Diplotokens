"""
Avaliação ponta a ponta do seq2matrix: texto -> grafo do caso -> F1 de nós e de arestas (graph_eval.py).

  1. Gabarito e teto     gold_graphs, example_to_graph, ceiling_graphs
  2. Cache e decodificação   collect_outputs, decode_cached  (o modelo roda UMA vez; os limiares variam depois)
  3. Varredura           sweep (limiares de nó e de aresta; SÓ na validação)
  4. Durante o treino    make_val_graph_fn (usado pelo train.py com --select-by graph_edge_f1)
  5. Linha de comando

Uso (na raiz do projeto):
    # F1 do grafo de uma execução (limiares do config, ou troque com --node-thr / --edge-thr)
    python -m diplo_graph03.modeling.seq2matrix.evaluate --checkpoint models/seq2matrix/v2_base/best.pt --split val

    # com intervalo de confiança por bootstrap sobre os casos, e o TETO da configuração
    python -m diplo_graph03.modeling.seq2matrix.evaluate --checkpoint ... --split val --bootstrap 1000 --ceiling

    # varredura de limiares (recusa rodar no teste)
    python -m diplo_graph03.modeling.seq2matrix.evaluate --checkpoint ... --split val --sweep

    # teste final, UMA vez, com a configuração já escolhida, salvando no formato da comparação entre modelos
    python -m diplo_graph03.modeling.seq2matrix.evaluate --checkpoint ... --split test \
        --node-thr 0.5 --edge-thr 0.5 --save results/seq2matrix_test_metrics.json

O "teto" é o que um modelo PERFEITO conseguiria nesta configuração (span arredondado para tokens,
max_nodes, max_span_len, arestas que cruzam janelas): o próprio gabarito passado pelo mesmo
processamento de dados do treino. Compare o F1 do modelo com ele, não com 1,0.
"""

from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

from diplo_graph03 import config, graph_eval, schema
from diplo_graph03.modeling.seq2matrix.config import Seq2MatrixConfig
from diplo_graph03.modeling.seq2matrix.data import WindowDataset, build_tokenizer, encode_text, select_docs
from diplo_graph03.modeling.seq2matrix.predict import _inference_batch, decode_batch, predict_graphs
from diplo_graph03.modeling.seq2matrix.train import load_checkpoint, pick_device, to_device
from diplo_graph03.preprocessing import dataset
from diplo_graph03.preprocessing import windows as W
from diplo_graph03.schema import Graph, GraphEdge, GraphNode

# ================================================================ 1. Gabarito e teto


def gold_graphs(docs) -> dict:
    """{id: Graph ouro do CASO INTEIRO} (posições em caracteres do texto do caso)."""
    return {d.id: Graph.from_brat(d.entities, d.relations, d.id) for d in docs}


def example_to_graph(ex: dict, cfg: Seq2MatrixConfig) -> Graph:
    """
    Grafo (posições LOCAIS à janela) que um modelo perfeito produziria para um exemplo do WindowDataset:
    só os nós e as arestas que couberam nos alvos (spans arredondados para tokens, max_nodes etc.).
    """
    nodes, slot_node = [], {}
    if cfg.patient_slot:
        nodes.append(GraphNode(schema.PATIENT, [], ""))
        slot_node[0] = 0
    off = ex["offsets"]
    for j in range(ex["node_types"].numel()):
        s, e = int(ex["node_starts"][j]), int(ex["node_ends"][j])
        a, b = int(off[s, 0]), int(off[e, 1])
        nodes.append(GraphNode(schema.NODE_TYPES[int(ex["node_types"][j])], [(a, b)], ex["text"][a:b]))
        slot_node[j + cfg.patient_offset] = len(nodes) - 1

    et = ex["edge_target"]
    edges = [GraphEdge(schema.EDGE_TYPES[int(et[i, j])], slot_node[i], slot_node[j])
             for i, j in (et != schema.NO_EDGE_ID).nonzero().tolist()
             if i in slot_node and j in slot_node]
    return Graph(nodes, edges, ex["doc_id"])


def ceiling_graphs(docs, cfg: Seq2MatrixConfig, tokenizer) -> tuple[dict, WindowDataset]:
    """
    {id: Graph do caso} do modelo perfeito para esta configuração (janelas fundidas como na inferência),
    mais o WindowDataset (o `report` dele diz quantos nós e arestas ficaram de fora e por quê).
    """
    ds = WindowDataset(docs, cfg, tokenizer)
    wins, locals_ = {}, {}
    for ex in ds.examples:
        wins.setdefault(ex["doc_id"], []).append(SimpleNamespace(start=ex["window_start"]))
        locals_.setdefault(ex["doc_id"], []).append(example_to_graph(ex, cfg))
    return {doc_id: W.merge_window_graphs(wins[doc_id], locals_[doc_id], doc_id) for doc_id in wins}, ds


# ================================================================ 2. Cache e decodificação


@torch.no_grad()
def collect_outputs(model, tokenizer, cases: dict, device, batch_size: int = 32) -> tuple[list, list]:
    """
    Roda o modelo UMA vez sobre as janelas dos casos e guarda os logits (na CPU).
    Devolve (janelas, lotes), com lotes = [(janelas do lote, saídas, lote de entrada)].
    """
    cfg = model.cfg
    model.eval()
    windows = []
    for doc_id, text in cases.items():
        windows += W.make_windows_from_text(doc_id, text, cfg.window_lines)

    chunks = []
    for i in range(0, len(windows), batch_size):
        chunk = windows[i:i + batch_size]
        batch = _inference_batch(chunk, [encode_text(w.text, tokenizer, cfg) for w in chunk])
        dev_batch = to_device(batch, device)
        out = model(dev_batch["input_ids"], dev_batch["attention_mask"], dev_batch["token_mask"])
        chunks.append((chunk, {k: v.detach().cpu() for k, v in out.items() if k != "slot_states"}, batch))
    return windows, chunks


@torch.no_grad()
def decode_cached(windows: list, chunks: list, cfg: Seq2MatrixConfig) -> dict:
    """Decodifica os logits guardados com os limiares/flags de `cfg` e devolve {id: Graph do caso}."""
    local = {}
    for chunk, out, batch in chunks:
        for w, g in zip(chunk, decode_batch(out, batch, cfg)):
            local[(w.doc_id, w.index)] = g
    by_doc = {}
    for w in windows:
        by_doc.setdefault(w.doc_id, []).append(w)
    return {doc_id: W.merge_window_graphs(ws, [local[(doc_id, w.index)] for w in ws], doc_id)
            for doc_id, ws in by_doc.items()}


def with_decoding(cfg: Seq2MatrixConfig, **kw) -> Seq2MatrixConfig:
    """Cópia da configuração trocando só chaves de decodificação (node_empty_threshold etc.)."""
    return Seq2MatrixConfig.from_dict({**cfg.to_dict(), **kw})


# ================================================================ 3. Varredura de limiares


def _headline(result: dict) -> dict:
    er, nr = result["edge_report"]["micro (só arestas positivas)"], result["node_report"]["micro"]
    return {"node_f1": nr["f1"], "node_p": nr["p"], "node_r": nr["r"],
            "edge_f1": er["f1"], "edge_p": er["p"], "edge_r": er["r"]}


def sweep(windows, chunks, gold: dict, cfg: Seq2MatrixConfig, node_thrs, edge_thrs) -> list[dict]:
    """
    Avalia todas as combinações (node_empty_threshold, edge_none_threshold) sobre os mesmos logits.
    Devolve as linhas ordenadas por F1 de arestas (desempate: F1 de nós, depois proximidade de 0,5).
    """
    rows = []
    for nt, et in itertools.product(node_thrs, edge_thrs):
        graphs = decode_cached(windows, chunks, with_decoding(cfg, node_empty_threshold=nt, edge_none_threshold=et))
        rows.append({"node_thr": nt, "edge_thr": et, **_headline(graph_eval.evaluate_graphs(gold, graphs))})
    rows.sort(key=lambda r: (-r["edge_f1"], -r["node_f1"], abs(r["node_thr"] - 0.5) + abs(r["edge_thr"] - 0.5)))
    return rows


def sweep_structure(windows, chunks, gold: dict, cfg: Seq2MatrixConfig) -> list[dict]:
    """Efeito de schema_mask e dedupe_spans nos limiares de `cfg` (ablações de decodificação, sem retreinar)."""
    rows = []
    for mask, dedupe in itertools.product((True, False), (True, False)):
        graphs = decode_cached(windows, chunks, with_decoding(cfg, schema_mask=mask, dedupe_spans=dedupe))
        valid, total = (sum(x) for x in zip(*(g.edge_validity() for g in graphs.values())))
        rows.append({"schema_mask": mask, "dedupe_spans": dedupe, "valid": f"{valid}/{total}",
                     **_headline(graph_eval.evaluate_graphs(gold, graphs))})
    return rows


def _print_rows(rows: list[dict], top: int | None = None) -> None:
    cols = list(rows[0])
    print("  ".join(f"{c:>12s}" for c in cols))
    for r in rows[:top]:
        print("  ".join(f"{r[c]:12.3f}" if isinstance(r[c], float) else f"{r[c]!s:>12s}" for c in cols))


# ================================================================ 4. Durante o treino


def make_val_graph_fn(docs_val, tokenizer, device, batch_size: int = 32):
    """
    Devolve fn(model) -> {"node_f1", "edge_f1", ...}: F1 de grafo (ponta a ponta) na validação, com os
    limiares do config do modelo. O train.py chama a cada época quando recebe --select-by graph_edge_f1.
    """
    gold = gold_graphs(docs_val)
    cases = {d.id: d.text for d in docs_val}

    def fn(model) -> dict:
        graphs = predict_graphs(model, tokenizer, cases, device, model.cfg, batch_size)
        return _headline(graph_eval.evaluate_graphs(gold, graphs))

    return fn


# ================================================================ 5. Linha de comando


def _frange(a: float, b: float, step: float) -> list[float]:
    n = int(round((b - a) / step))
    return [round(a + i * step, 4) for i in range(n + 1)]


def main() -> None:
    ap = argparse.ArgumentParser(description="F1 de grafo do seq2matrix (e teto, varredura, bootstrap)")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--split", default="val", choices=["train", "val", "test", "all"])
    ap.add_argument("--data", default=str(config.MACCROBAT_GRAFO_DIR))
    ap.add_argument("--splits", default=str(config.SPLITS_JSON))
    ap.add_argument("--device", default="auto")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--node-thr", type=float, default=None, help="node_empty_threshold")
    ap.add_argument("--edge-thr", type=float, default=None, help="edge_none_threshold")
    ap.add_argument("--no-schema-mask", action="store_true")
    ap.add_argument("--no-dedupe", action="store_true")
    ap.add_argument("--bootstrap", type=int, default=0, metavar="N", help="IC 95%% do F1 por bootstrap de N reamostras")
    ap.add_argument("--ceiling", action="store_true", help="mostra também o teto desta configuração")
    ap.add_argument("--sweep", action="store_true", help="varre os limiares (só na validação)")
    ap.add_argument("--sweep-nodes", type=float, nargs=3, default=(0.3, 0.7, 0.1), metavar=("MIN", "MAX", "PASSO"))
    ap.add_argument("--sweep-edges", type=float, nargs=3, default=(0.2, 0.8, 0.1), metavar=("MIN", "MAX", "PASSO"))
    ap.add_argument("--save", default=None, help="JSON de saída no formato do evaluation.save_metrics")
    args = ap.parse_args()

    if args.split == "test" and args.sweep:
        sys.exit("não varra limiares no teste: use --split val, escolha, e só então rode o teste uma vez.")
    if args.split == "test":
        print("AVISO: o conjunto de teste só deve ser usado no final, uma vez, com a configuração já escolhida.")

    device = pick_device(args.device)
    model, ck = load_checkpoint(args.checkpoint, device)
    over = {}
    if args.node_thr is not None:
        over["node_empty_threshold"] = args.node_thr
    if args.edge_thr is not None:
        over["edge_none_threshold"] = args.edge_thr
    if args.no_schema_mask:
        over["schema_mask"] = False
    if args.no_dedupe:
        over["dedupe_spans"] = False
    cfg = with_decoding(model.cfg, **over)

    docs = dataset.load_docs(args.data)
    if args.split != "all":
        ids = dataset.load_splits(args.splits)[args.split]
        docs = select_docs(docs, ids)
    gold = gold_graphs(docs)
    cases = {d.id: d.text for d in docs}
    tok = build_tokenizer(cfg.encoder_name)
    print(f"{len(cases)} casos ({args.split}) | época do checkpoint: {ck.get('epoch', '?')} "
          f"| limiares: nó {cfg.node_empty_threshold}, aresta {cfg.edge_none_threshold} "
          f"| schema_mask={cfg.schema_mask} dedupe={cfg.dedupe_spans}")
    g = graph_eval.aggregate(graph_eval.per_case_counts(gold, gold))
    print(f"gabarito: {sum(v[0] for v in g['nodes'].values())} menções de nós (sem o paciente), "
          f"{sum(v[0] for v in g['edges'].values())} arestas   <- compare com as contagens ouro dos outros modelos")

    windows, chunks = collect_outputs(model, tok, cases, device, args.batch_size)

    if args.sweep:
        rows = sweep(windows, chunks, gold, cfg, _frange(*args.sweep_nodes), _frange(*args.sweep_edges))
        print("\nvarredura de limiares (melhores primeiro; escolha na VALIDAÇÃO e fixe):")
        _print_rows(rows, top=12)
        print("\ndecodificação estrutural, nos limiares atuais:")
        _print_rows(sweep_structure(windows, chunks, gold, cfg))
        return

    pred = decode_cached(windows, chunks, cfg)
    result = graph_eval.evaluate_graphs(gold, pred)
    graph_eval.print_report(result)
    valid, total = (sum(x) for x in zip(*(g_.edge_validity() for g_ in pred.values())))
    print(f"arestas válidas no esquema: {valid}/{total}")

    if args.bootstrap:
        pc = graph_eval.per_case_counts(gold, pred)
        for kind, name in (("nodes", "nós"), ("edges", "arestas")):
            b = graph_eval.bootstrap_f1(pc, kind, args.bootstrap)
            print(f"F1 de {name}: {b['f1']:.3f}  IC 95% [{b['lo']:.3f}, {b['hi']:.3f}]  (bootstrap sobre {len(pc)} casos)")

    if args.ceiling:
        oracle, ds = ceiling_graphs(docs, cfg, tok)
        print("\n--- TETO desta configuração (o gabarito passado pelo processamento de dados) ---")
        ds.print_report()
        head = _headline(graph_eval.evaluate_graphs(gold, oracle))
        mine = _headline(result)
        print(f"teto  nós F1 {head['node_f1']:.3f} (R {head['node_r']:.3f}) | arestas F1 {head['edge_f1']:.3f} (R {head['edge_r']:.3f})")
        print(f"modelo nós F1 {mine['node_f1']:.3f} (R {mine['node_r']:.3f}) | arestas F1 {mine['edge_f1']:.3f} (R {mine['edge_r']:.3f})")
        print(f"fração do teto: nós {mine['node_f1'] / max(head['node_f1'], 1e-9):.1%} | "
              f"arestas {mine['edge_f1'] / max(head['edge_f1'], 1e-9):.1%}")

    if args.save:
        from diplo_graph03 import evaluation                      # do grupo (save_metrics)
        meta = {"model": "seq2matrix", "checkpoint": str(args.checkpoint), "split": args.split,
                "epoch": ck.get("epoch"), "node_empty_threshold": cfg.node_empty_threshold,
                "edge_none_threshold": cfg.edge_none_threshold, "schema_mask": cfg.schema_mask,
                "dedupe_spans": cfg.dedupe_spans, "n_cases": len(cases)}
        Path(args.save).parent.mkdir(parents=True, exist_ok=True)
        evaluation.save_metrics(args.save, **result, meta=meta)
        print(f"\nsalvo em {args.save}")


if __name__ == "__main__":
    main()