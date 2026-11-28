"""Testes do losses.py com saídas sintéticas (sem modelo). pytest tests/test_seq2matrix_losses.py -v"""

import math

import torch
import torch.nn.functional as F

from diplo_graph03 import schema
from diplo_graph03.modeling.seq2matrix.config import Seq2MatrixConfig
from diplo_graph03.modeling.seq2matrix.data import IGNORE
from diplo_graph03.modeling.seq2matrix.losses import compute_loss
from diplo_graph03.modeling.seq2matrix.matching import match

SYMPTOM, ANATOMY = schema.NODE_TO_ID["SYMPTOM"], schema.NODE_TO_ID["ANATOMY"]
HAS, OCC, NONE = schema.EDGE_TO_ID["HAS_SYMPTOM"], schema.EDGE_TO_ID["OCCURS_IN"], schema.NO_EDGE_ID
B, C, L, N = 2, 4, 6, 5


def _outputs():
    t = torch.zeros(B, C, schema.N_NODE_CLASSES)
    s, e = torch.zeros(B, C, L), torch.zeros(B, C, L)
    t[0, 2, SYMPTOM] = t[0, 0, ANATOMY] = 10
    s[0, 2, 1] = s[0, 0, 3] = 10
    e[0, 2, 1] = e[0, 0, 4] = 10
    return {"type_logits": t, "start_logits": s, "end_logits": e,
            "edge_logits": torch.zeros(B, N, N, schema.N_EDGE_CLASSES)}


def _batch():
    node_types = torch.full((B, 2), IGNORE)
    node_starts, node_ends = node_types.clone(), node_types.clone()
    node_types[0] = torch.tensor([SYMPTOM, ANATOMY])
    node_starts[0] = torch.tensor([1, 3])
    node_ends[0] = torch.tensor([1, 4])
    edge = torch.full((B, N, N), NONE, dtype=torch.long)
    edge[0, 0, 1], edge[0, 1, 2] = HAS, OCC
    return {"node_types": node_types, "node_starts": node_starts, "node_ends": node_ends,
            "num_nodes": torch.tensor([2, 0]), "edge_target": edge}


def _cfg(**kw):
    return Seq2MatrixConfig(max_nodes=C, **kw)


def _perfect(r):
    """Logits que acertam exatamente os alvos já reordenados."""
    start, end = torch.zeros(B, C, L), torch.zeros(B, C, L)
    start[r.matched] = F.one_hot(r.start_target[r.matched], L).float() * 20
    end[r.matched] = F.one_hot(r.end_target[r.matched], L).float() * 20
    return {"type_logits": F.one_hot(r.type_target, schema.N_NODE_CLASSES).float() * 20,
            "start_logits": start, "end_logits": end,
            "edge_logits": F.one_hot(r.edge_target, schema.N_EDGE_CLASSES).float() * 20}


def test_previsao_perfeita_tem_perda_quase_zero():
    cfg = _cfg()
    r = match(_outputs(), _batch(), cfg)
    assert compute_loss(_perfect(r), r, cfg)["loss"] < 1e-3


def test_previsao_ruim_tem_perda_maior():
    cfg = _cfg()
    out = _outputs()
    r = match(out, _batch(), cfg)
    assert compute_loss(out, r, cfg)["loss"] > compute_loss(_perfect(r), r, cfg)["loss"] + 1.0


def test_peso_da_classe_vazia():
    out = _outputs()
    out["type_logits"][0, 1, SYMPTOM] = 20                    # a query 1 não tem nó, mas "acha" um SYMPTOM
    r = match(out, _batch(), _cfg())
    baixo = compute_loss(out, r, _cfg(empty_weight=0.1))["loss_type"]
    alto = compute_loss(out, r, _cfg(empty_weight=1.0))["loss_type"]
    assert alto > baixo


def test_focal_nunca_passa_da_ce():
    out = _outputs()
    out["edge_logits"][..., NONE] = 3.0                        # negativos fáceis (p ≈ 0,67)
    r = match(out, _batch(), _cfg())
    ce = compute_loss(out, r, _cfg(edge_loss="ce"))["loss_edges"]
    focal = compute_loss(out, r, _cfg(edge_loss="focal"))["loss_edges"]
    assert 0 < focal < ce


def test_normalizacao_e_arestas_esparsas():
    out = _outputs()                                           # logits de aresta todos zero: CE = log(11) por par
    r = match(out, _batch(), _cfg())
    assert r.edge_target.ne(NONE).sum() == 2                   # 2 arestas reais
    todas = compute_loss(out, r, _cfg(edge_loss="ce"))["loss_edges"]
    esparsa = compute_loss(out, r, _cfg(edge_loss="ce", edge_neg_ratio=1))["loss_edges"]
    # 2 amostras x 20 pares fora da diagonal = 40 pares, divididos por 2 arestas reais
    assert abs(todas.item() - 20 * math.log(11)) < 1e-3
    assert abs(esparsa.item() - 2 * math.log(11)) < 1e-3       # 2 positivas + 2 negativas sorteadas


def test_lote_sem_nenhum_no():
    cfg = _cfg()
    batch = _batch()
    batch["num_nodes"] = torch.zeros(B, dtype=torch.long)
    out = _outputs()
    r = match(out, batch, cfg)
    res = compute_loss(out, r, cfg)
    assert torch.isfinite(res["loss"]) and res["loss_span"].item() == 0.0 and res["n_pos_edges"] == 0


def test_gradiente_chega_nos_logits():
    cfg = _cfg()
    out = _outputs()
    r = match(out, _batch(), cfg)
    for v in out.values():
        v.requires_grad_()
    compute_loss(out, r, cfg)["loss"].backward()
    for k in ("type_logits", "start_logits", "end_logits", "edge_logits"):
        assert out[k].grad is not None and torch.isfinite(out[k].grad).all()