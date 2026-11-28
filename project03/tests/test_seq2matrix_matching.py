"""Testes do matching.py com saídas sintéticas (sem modelo). pytest tests/test_seq2matrix_matching.py -v"""

import torch

from diplo_graph03 import schema
from diplo_graph03.modeling.seq2matrix.config import Seq2MatrixConfig
from diplo_graph03.modeling.seq2matrix.data import IGNORE
from diplo_graph03.modeling.seq2matrix.matching import match

SYMPTOM, ANATOMY = schema.NODE_TO_ID["SYMPTOM"], schema.NODE_TO_ID["ANATOMY"]
HAS, OCC, NONE, EMPTY = (schema.EDGE_TO_ID["HAS_SYMPTOM"], schema.EDGE_TO_ID["OCCURS_IN"],
                         schema.NO_EDGE_ID, schema.EMPTY_ID)
B, C, L = 2, 4, 6


def _outputs():
    """Amostra 0: a query 2 acha o 1º nó (SYMPTOM, token 1) e a query 0 acha o 2º (ANATOMY, tokens 3-4)."""
    t = torch.zeros(B, C, schema.N_NODE_CLASSES)
    s, e = torch.zeros(B, C, L), torch.zeros(B, C, L)
    t[0, 2, SYMPTOM] = t[0, 0, ANATOMY] = 10
    s[0, 2, 1] = s[0, 0, 3] = 10
    e[0, 2, 1] = e[0, 0, 4] = 10
    return {"type_logits": t, "start_logits": s, "end_logits": e}


def _batch(patient_slot=True):
    S = C + (1 if patient_slot else 0)
    ign = lambda *v: torch.tensor(v, dtype=torch.long)
    node_types = torch.full((B, 2), IGNORE); node_starts = node_types.clone(); node_ends = node_types.clone()
    node_types[0] = ign(SYMPTOM, ANATOMY); node_starts[0] = ign(1, 3); node_ends[0] = ign(1, 4)
    edge = torch.full((B, S, S), NONE, dtype=torch.long)
    if patient_slot:
        edge[0, 0, 1] = HAS                              # paciente -> nó 0 (slot 1 do gabarito)
        edge[0, 1, 2] = OCC                              # nó 0 -> nó 1
    else:
        edge[0, 0, 1] = OCC                              # nó 0 (slot 0) -> nó 1 (slot 1)
    return {"node_types": node_types, "node_starts": node_starts, "node_ends": node_ends,
            "num_nodes": torch.tensor([2, 0]), "edge_target": edge}


def _cfg(**kw):
    return Seq2MatrixConfig(max_nodes=C, **kw)


def test_hungarian_acha_a_permutacao():
    r = match(_outputs(), _batch(), _cfg())
    q, g = r.pairs[0]
    assert dict(zip(q.tolist(), g.tolist())) == {2: 0, 0: 1}
    assert r.matched[0].tolist() == [True, False, True, False]
    assert r.type_target[0].tolist() == [ANATOMY, EMPTY, SYMPTOM, EMPTY]
    assert r.start_target[0].tolist() == [3, IGNORE, 1, IGNORE]
    assert r.end_target[0].tolist() == [4, IGNORE, 1, IGNORE]


def test_arestas_reordenadas_para_a_ordem_das_queries():
    r = match(_outputs(), _batch(), _cfg())
    assert r.slot_to_gold[0].tolist() == [0, 2, -1, 1, -1]          # paciente fixo; query 0 -> gold 2; query 2 -> gold 1
    et = r.edge_target[0]
    assert et[0, 3] == HAS and et[3, 1] == OCC                       # paciente -> query 2 -> query 0
    assert (et != NONE).sum() == 2


def test_amostra_sem_nos_fica_toda_vazia():
    r = match(_outputs(), _batch(), _cfg())
    assert not r.matched[1].any()
    assert (r.type_target[1] == EMPTY).all()
    assert (r.edge_target[1] == NONE).all()


def test_text_order_ignora_as_probabilidades():
    r = match(_outputs(), _batch(), _cfg(matching="text_order"))
    assert r.type_target[0].tolist() == [SYMPTOM, ANATOMY, EMPTY, EMPTY]
    assert r.slot_to_gold[0].tolist() == [0, 1, 2, -1, -1]
    et = r.edge_target[0]
    assert et[0, 1] == HAS and et[1, 2] == OCC and (et != NONE).sum() == 2


def test_sem_slot_do_paciente():
    r = match(_outputs(), _batch(patient_slot=False), _cfg(patient_slot=False))
    assert r.slot_to_gold[0].tolist() == [1, -1, 0, -1]
    assert r.edge_target[0, 2, 0] == OCC                             # query 2 (nó 0) -> query 0 (nó 1)
    assert (r.edge_target[0] != NONE).sum() == 1