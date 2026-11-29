"""
Avaliação de GRAFOS, ponta a ponta: o mesmo critério para as 3 abordagens (seq2tags, seq2seq, seq2matrix).

Entrada: o grafo ouro do caso (Graph.from_brat) e o grafo previsto (Graph) de cada caso, ambos com
posições em CARACTERES do texto do caso. Saída: as 4 chaves que o evaluation.save_metrics e as funções
de comparação (compare_metric, plot_*) já esperam: node_counts, node_report, edge_counts, edge_report.

Critério (decisões a combinar com o grupo; estão todas aqui, num lugar só):

  * NÓ: acerto se (tipo, início, fim) forem exatamente os do gabarito, no nível de MENÇÃO. Um nó ouro
    com várias menções (fusão por IDENTICAL ou texto igual) conta uma menção por span. O PATIENT fica
    FORA das métricas de nós (no seq2matrix ele não tem span; no seq2tags tem).
  * ARESTA: no nível de NÓ OURO. Cada menção prevista é ligada ao nó ouro que tem aquele (tipo, span);
    a aresta prevista (tipo, origem, destino) acerta se a aresta existe no gabarito. Várias menções
    previstas do mesmo nó ouro geram a mesma aresta, que conta uma vez. Menção que não bate com nenhum
    nó ouro gera aresta que nunca acerta (falso positivo). O paciente prevê-se como "o PATIENT do caso".
  * O gabarito é o do CASO INTEIRO, não o das janelas: as arestas que cruzam janelas contam como
    perdidas, como devem (use o "teto" do seq2matrix para saber quantas são).
  * Micro P/R/F1 sobre todas as contagens somadas. As arestas do paciente e as semânticas também
    saem separadas (schema.PATIENT_EDGE_TYPES / SEMANTIC_EDGE_TYPES).

Só depende da biblioteca padrão, do numpy e do schema.py (sem torch).
"""

from __future__ import annotations

import numpy as np

from diplo_graph03 import schema
from diplo_graph03.schema import Graph

# ================================================================ 1. Contagens de um caso


def _mentions(g: Graph) -> dict:
    """{(tipo, início, fim): índice do nó} das menções dos nós que não são PATIENT."""
    out = {}
    for i, n in enumerate(g.nodes):
        if n.type == schema.PATIENT:
            continue
        for s, e in n.spans:
            out.setdefault((n.type, int(s), int(e)), i)
    return out


def _valid_edges(g: Graph):
    n = len(g.nodes)
    return [e for e in g.edges if 0 <= e.src < n and 0 <= e.dst < n]


def case_counts(gold: Graph, pred: Graph) -> dict:
    """
    Contagens [ouro, previsto, correto] de um caso, por tipo de nó e por tipo de aresta:
        {"nodes": {tipo: [g, p, tp]}, "edges": {tipo: [g, p, tp]}}
    """
    nodes = {t: [0, 0, 0] for t in schema.NODE_TYPES}
    edges = {t: [0, 0, 0] for t in schema.EDGE_TYPES}

    # ---- nós (menções, sem o PATIENT)
    gm, pm = _mentions(gold), _mentions(pred)
    for key in gm:
        nodes.setdefault(key[0], [0, 0, 0])[0] += 1
    for key in pm:
        nodes.setdefault(key[0], [0, 0, 0])[1] += 1
    for key in gm.keys() & pm.keys():
        nodes[key[0]][2] += 1

    # ---- arestas (no nível de nó ouro)
    gold_pat = gold.patient_index()

    def link(i: int) -> int:
        """Índice do nó ouro que o nó previsto i representa (negativo = não existe no gabarito)."""
        node = pred.nodes[i]
        if node.type == schema.PATIENT:
            return gold_pat if gold_pat is not None else -(i + 1)
        for s, e in node.spans:
            j = gm.get((node.type, int(s), int(e)))
            if j is not None:
                return j
        return -(i + 1)

    gold_edges = {(e.type, e.src, e.dst) for e in _valid_edges(gold)}
    pred_edges = {(e.type, link(e.src), link(e.dst)) for e in _valid_edges(pred)}
    for t, _, _ in gold_edges:
        edges.setdefault(t, [0, 0, 0])[0] += 1
    for t, _, _ in pred_edges:
        edges.setdefault(t, [0, 0, 0])[1] += 1
    for t, _, _ in gold_edges & pred_edges:
        edges[t][2] += 1
    return {"nodes": nodes, "edges": edges}


def per_case_counts(gold: dict, pred: dict) -> dict:
    """
    gold, pred: {id do caso: Graph}. Um caso sem previsão conta como grafo vazio (tudo perdido).
    Devolve {id: case_counts}; é a base do bootstrap por caso.
    """
    return {doc_id: case_counts(g, pred.get(doc_id, Graph([], [], doc_id))) for doc_id, g in gold.items()}


# ================================================================ 2. Relatórios


def aggregate(per_case: dict) -> dict:
    """Soma as contagens de todos os casos: {"nodes": {tipo: [g, p, tp]}, "edges": {...}}."""
    total = {"nodes": {t: [0, 0, 0] for t in schema.NODE_TYPES},
             "edges": {t: [0, 0, 0] for t in schema.EDGE_TYPES}}
    for c in per_case.values():
        for kind in ("nodes", "edges"):
            for t, v in c[kind].items():
                acc = total[kind].setdefault(t, [0, 0, 0])
                for i in range(3):
                    acc[i] += v[i]
    return total


def _prf(tp: int, pred: int, gold: int) -> dict:
    p = tp / pred if pred else 0.0
    r = tp / gold if gold else 0.0
    return {"p": p, "r": r, "f1": 2 * p * r / (p + r) if p + r else 0.0, "support": gold}


def _sum(rows) -> list:
    rows = list(rows)
    return [sum(r[i] for r in rows) for i in range(3)]


def _counts(g, p, tp) -> dict:
    return {"gold": g, "pred": p, "tp": tp}


def build_reports(agg: dict) -> dict:
    """
    Das contagens somadas aos 4 relatórios, no formato do evaluation.py / EdgeClassifier.evaluate:
      node_counts / edge_counts: {tipo: {gold, pred, tp}, "total": {...}}
      node_report / edge_report: {tipo: {p, r, f1, support}, "micro..."}
    A ordem das chaves importa: compare_metric(scope="micro") pega a primeira chave que começa com "micro".
    """
    nodes, edges = agg["nodes"], agg["edges"]

    node_counts = {t: _counts(*nodes[t]) for t in sorted(nodes)}
    node_counts["total"] = _counts(*_sum(nodes.values()))
    node_report = {t: _prf(nodes[t][2], nodes[t][1], nodes[t][0]) for t in sorted(nodes)}
    g, p, tp = _sum(nodes.values())
    node_report["micro"] = _prf(tp, p, g)

    pat = [v for t, v in edges.items() if t in schema.PATIENT_EDGE_TYPES]
    sem = [v for t, v in edges.items() if t not in schema.PATIENT_EDGE_TYPES]
    edge_counts = {t: _counts(*edges[t]) for t in sorted(edges)}
    edge_counts["total"] = _counts(*_sum(edges.values()))
    edge_counts["total_paciente"] = _counts(*_sum(pat))
    edge_counts["total_semantica"] = _counts(*_sum(sem))

    edge_report = {t: _prf(edges[t][2], edges[t][1], edges[t][0]) for t in sorted(edges)}
    for name, rows in (("micro (só arestas positivas)", edges.values()),
                       ("micro paciente", pat), ("micro semântica", sem)):
        g, p, tp = _sum(rows)
        edge_report[name] = _prf(tp, p, g)

    return {"node_counts": node_counts, "node_report": node_report,
            "edge_counts": edge_counts, "edge_report": edge_report}


def evaluate_graphs(gold: dict, pred: dict) -> dict:
    """gold, pred: {id do caso: Graph}. Devolve as 4 chaves (node_counts, node_report, edge_counts, edge_report)."""
    return build_reports(aggregate(per_case_counts(gold, pred)))


def bootstrap_f1(per_case: dict, kind: str = "edges", n_boot: int = 1000, seed: int = 0) -> dict:
    """
    Intervalo de confiança (95%) do micro F1 por bootstrap SOBRE OS CASOS (kind: "nodes" ou "edges").
    Com ~30 casos de validação, a diferença entre duas configurações só vale se passar disso.
    Devolve {"p", "r", "f1", "lo", "hi"}.
    """
    ids = sorted(per_case)
    arr = np.array([_sum(per_case[i][kind].values()) for i in ids], dtype=float)   # [casos, (g, p, tp)]

    def micro(tot):
        g, p, tp = tot
        pr, rc = (tp / p if p else 0.0), (tp / g if g else 0.0)
        return pr, rc, (2 * pr * rc / (pr + rc) if pr + rc else 0.0)

    pr, rc, f1 = micro(arr.sum(0))
    rng = np.random.default_rng(seed)
    boots = [micro(arr[rng.integers(0, len(ids), len(ids))].sum(0))[2] for _ in range(n_boot)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"p": pr, "r": rc, "f1": f1, "lo": float(lo), "hi": float(hi)}


def print_report(result: dict) -> None:
    """Imprime os relatórios de nós e de arestas (mesmo formato do evaluation.print_report)."""
    for title, key in (("NÓS (menções, sem o PATIENT)", "node_report"), ("ARESTAS", "edge_report")):
        print(f"\n{title}")
        print(f"{'tipo':28s} {'P':>6s} {'R':>6s} {'F1':>6s} {'n':>6s}")
        for typ, m in result[key].items():
            print(f"{typ:28s} {m['p']:6.3f} {m['r']:6.3f} {m['f1']:6.3f} {m['support']:6d}")
    nt, et = result["node_counts"]["total"], result["edge_counts"]["total"]
    print(f"\nnós:     ouro {nt['gold']} | previstos {nt['pred']} | corretos {nt['tp']}")
    print(f"arestas: ouro {et['gold']} | previstas {et['pred']} | corretas {et['tp']}")