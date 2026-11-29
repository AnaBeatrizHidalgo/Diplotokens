"""Testes do graph_eval.py (sem torch). Rodar na raiz do projeto: pytest tests/test_graph_eval.py -v"""

import pytest

from diplo_graph03 import graph_eval as G
from diplo_graph03.schema import Graph, GraphEdge, GraphNode


def _gold() -> Graph:
    """paciente; pain (SYMPTOM, 2 menções, fundido); elbow (ANATOMY); test (EXAM); normal (RESULT)."""
    nodes = [GraphNode("PATIENT", [(0, 2)], "He"),
             GraphNode("SYMPTOM", [(10, 14), (50, 54)], "pain"),
             GraphNode("ANATOMY", [(20, 25)], "elbow"),
             GraphNode("EXAM", [(30, 34)], "test"),
             GraphNode("RESULT", [(40, 46)], "normal")]
    edges = [GraphEdge("HAS_SYMPTOM", 0, 1), GraphEdge("OCCURS_IN", 1, 2),
             GraphEdge("UNDERGOES", 0, 3), GraphEdge("REVEALS", 3, 4)]
    return Graph(nodes, edges, "d1")


def _pred_igual() -> Graph:
    """Previsão que reproduz o gabarito (1 menção por nó; PATIENT sem span, como no seq2matrix)."""
    nodes = [GraphNode("PATIENT", [], ""),
             GraphNode("SYMPTOM", [(10, 14)], "pain"),
             GraphNode("ANATOMY", [(20, 25)], "elbow"),
             GraphNode("EXAM", [(30, 34)], "test"),
             GraphNode("RESULT", [(40, 46)], "normal")]
    edges = [GraphEdge("HAS_SYMPTOM", 0, 1), GraphEdge("OCCURS_IN", 1, 2),
             GraphEdge("UNDERGOES", 0, 3), GraphEdge("REVEALS", 3, 4)]
    return Graph(nodes, edges, "d1")


def _eval(pred):
    return G.evaluate_graphs({"d1": _gold()}, {"d1": pred})


def test_gabarito_contra_ele_mesmo_da_f1_um():
    r = G.evaluate_graphs({"d1": _gold()}, {"d1": _gold()})
    assert r["node_report"]["micro"]["f1"] == 1.0
    assert r["edge_report"]["micro (só arestas positivas)"]["f1"] == 1.0
    assert r["node_counts"]["total"] == {"gold": 5, "pred": 5, "tp": 5}   # 4 nós sem o paciente, 5 menções (pain tem 2)


def test_menções_e_paciente_nas_contagens_de_nos():
    r = _eval(_pred_igual())
    nc = r["node_counts"]
    assert "PATIENT" not in nc                                       # fora das métricas de nós
    assert nc["SYMPTOM"] == {"gold": 2, "pred": 1, "tp": 1}          # só a 1ª menção foi prevista
    assert nc["total"] == {"gold": 5, "pred": 4, "tp": 4}
    assert r["node_report"]["SYMPTOM"]["r"] == 0.5 and r["node_report"]["SYMPTOM"]["p"] == 1.0
    assert r["node_report"]["EFFECT"]["support"] == 0                # tipo sem exemplo: 0, sem erro


def test_arestas_perfeitas_com_uma_mencao_por_no():
    r = _eval(_pred_igual())
    ec = r["edge_counts"]
    assert ec["total"] == {"gold": 4, "pred": 4, "tp": 4}
    assert ec["total_paciente"] == {"gold": 2, "pred": 2, "tp": 2}
    assert ec["total_semantica"] == {"gold": 2, "pred": 2, "tp": 2}


def test_segunda_mencao_do_no_fundido_tambem_acerta_a_aresta():
    p = _pred_igual()
    p.nodes[1] = GraphNode("SYMPTOM", [(50, 54)], "pain")            # a 2ª menção do nó ouro
    r = _eval(p)
    assert r["node_counts"]["SYMPTOM"]["tp"] == 1
    assert r["edge_counts"]["total"]["tp"] == 4                      # a aresta é do nó ouro, não da menção


def test_duas_mencoes_do_mesmo_no_geram_uma_aresta_so():
    p = _pred_igual()
    p.nodes.append(GraphNode("SYMPTOM", [(50, 54)], "pain"))         # nó 5: outra menção do mesmo nó ouro
    p.edges.append(GraphEdge("HAS_SYMPTOM", 0, 5))
    r = _eval(p)
    assert r["node_counts"]["SYMPTOM"] == {"gold": 2, "pred": 2, "tp": 2}
    assert r["edge_counts"]["HAS_SYMPTOM"] == {"gold": 1, "pred": 1, "tp": 1}   # sem falso positivo


def test_no_com_tipo_ou_span_errado_vira_falso_positivo_e_perde_as_arestas():
    p = _pred_igual()
    p.nodes[2] = GraphNode("DISEASE", [(20, 25)], "elbow")           # tipo errado
    p.edges[1] = GraphEdge("AFFECTS", 1, 2)                          # liga a um nó que não existe no gabarito
    r = _eval(p)
    assert r["node_counts"]["ANATOMY"] == {"gold": 1, "pred": 0, "tp": 0}
    assert r["node_counts"]["DISEASE"] == {"gold": 0, "pred": 1, "tp": 0}
    assert r["edge_counts"]["OCCURS_IN"]["tp"] == 0
    assert r["edge_counts"]["total"]["tp"] == 3


def test_aresta_com_tipo_errado_nao_acerta():
    p = _pred_igual()
    p.edges[0] = GraphEdge("DIAGNOSED_WITH", 0, 1)                   # o gabarito é HAS_SYMPTOM
    r = _eval(p)
    assert r["edge_counts"]["HAS_SYMPTOM"] == {"gold": 1, "pred": 0, "tp": 0}
    assert r["edge_counts"]["DIAGNOSED_WITH"] == {"gold": 0, "pred": 1, "tp": 0}


def test_caso_sem_previsao_perde_tudo():
    r = G.evaluate_graphs({"d1": _gold()}, {})
    assert r["node_counts"]["total"] == {"gold": 5, "pred": 0, "tp": 0}
    assert r["edge_counts"]["total"] == {"gold": 4, "pred": 0, "tp": 0}
    assert r["edge_report"]["micro (só arestas positivas)"]["f1"] == 0.0


def test_indice_de_aresta_fora_do_intervalo_e_ignorado():
    p = _pred_igual()
    p.edges.append(GraphEdge("TAKES", 0, 99))
    assert _eval(p)["edge_counts"]["total"] == {"gold": 4, "pred": 4, "tp": 4}


def test_ordem_das_chaves_para_compare_metric():
    r = _eval(_pred_igual())
    keys = list(r["edge_report"])
    first_micro = next(k for k in keys if k.startswith("micro"))
    assert first_micro == "micro (só arestas positivas)"            # o que compare_metric(scope="micro") pega
    assert list(r["node_report"])[-1] == "micro"
    assert set(r) == {"node_counts", "node_report", "edge_counts", "edge_report"}


def test_soma_sobre_casos():
    gold = {"a": _gold(), "b": _gold()}
    pred = {"a": _pred_igual(), "b": Graph([], [], "b")}
    r = G.evaluate_graphs(gold, pred)
    assert r["edge_counts"]["total"] == {"gold": 8, "pred": 4, "tp": 4}
    assert r["edge_report"]["micro (só arestas positivas)"]["p"] == 1.0
    assert r["edge_report"]["micro (só arestas positivas)"]["r"] == 0.5


def test_bootstrap():
    gold = {str(i): _gold() for i in range(6)}
    perfect = G.bootstrap_f1(G.per_case_counts(gold, gold), "edges", n_boot=50)
    assert perfect["f1"] == perfect["lo"] == perfect["hi"] == 1.0
    mixed = {str(i): (_pred_igual() if i % 2 else Graph([], [], str(i))) for i in range(6)}
    b = G.bootstrap_f1(G.per_case_counts(gold, mixed), "edges", n_boot=200, seed=1)
    assert b["lo"] <= b["f1"] <= b["hi"] and 0.0 <= b["lo"] and b["hi"] <= 1.0
    assert b["lo"] < b["hi"]
    with pytest.raises(KeyError):
        G.bootstrap_f1(G.per_case_counts(gold, gold), "outra")