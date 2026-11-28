"""
Perdas do seq2matrix, calculadas depois do pareamento (matching.py).

  perda total = loss_w_nodes * perda_de_nós + loss_w_edges * perda_de_arestas

  perda de nós    = CE do tipo (todas as queries; a classe EMPTY pesa `empty_weight`, porque a maioria
                    das queries é vazia)
                  + loss_w_span * CE de início e fim (só nas queries pareadas com um nó real)
  perda de arestas = CE (ou focal loss) sobre a matriz N x N já reordenada, sem a diagonal,
                    somada e dividida pelo número de arestas REAIS (como na RetinaNet/GraphVAE):
                    nós e arestas são normalizados separadamente, para as arestas, que são
                    muito mais numerosas, não dominarem a perda.

Com edge_neg_ratio = k, só entram k pares NO_EDGE sorteados por aresta real (arestas esparsas do
Grapher); com None, entram todos os pares (a focal loss reduz o peso dos fáceis).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from diplo_graph03 import schema
from diplo_graph03.modeling.seq2matrix.config import Seq2MatrixConfig
from diplo_graph03.modeling.seq2matrix.data import IGNORE
from diplo_graph03.modeling.seq2matrix.matching import MatchResult


def type_loss(type_logits: torch.Tensor, type_target: torch.Tensor, cfg: Seq2MatrixConfig) -> torch.Tensor:
    """CE do tipo do nó em todas as queries, com peso menor na classe EMPTY."""
    weight = torch.ones(schema.N_NODE_CLASSES, device=type_logits.device)
    weight[schema.EMPTY_ID] = cfg.empty_weight
    return F.cross_entropy(type_logits.reshape(-1, schema.N_NODE_CLASSES).float(),
                           type_target.reshape(-1), weight=weight)


def span_loss(outputs: dict, m: MatchResult) -> torch.Tensor:
    """CE do token inicial e do final, só nas queries que têm um nó real do gabarito."""
    mask = m.matched
    if not mask.any():
        return outputs["start_logits"].sum() * 0.0               # zero, mas ligado ao grafo de gradientes
    ls = F.cross_entropy(outputs["start_logits"][mask].float(), m.start_target[mask])
    le = F.cross_entropy(outputs["end_logits"][mask].float(), m.end_target[mask])
    return (ls + le) / 2


def edge_loss(edge_logits: torch.Tensor, edge_target: torch.Tensor, cfg: Seq2MatrixConfig) -> torch.Tensor:
    """CE ou focal loss das arestas, sem a diagonal, dividida pelo número de arestas reais."""
    B, N, _, K = edge_logits.shape
    target = edge_target.clone()
    target[:, torch.eye(N, dtype=torch.bool, device=target.device)] = IGNORE      # sem laços i -> i

    logits, t = edge_logits.reshape(-1, K), target.reshape(-1)
    valid = t != IGNORE
    pos = valid & (t != schema.NO_EDGE_ID)
    neg = valid & (t == schema.NO_EDGE_ID)
    n_pos = int(pos.sum())

    keep = pos.clone()
    if cfg.edge_neg_ratio is None:
        keep |= neg
    else:                                                                          # arestas esparsas
        neg_idx = neg.nonzero(as_tuple=True)[0]
        k = max(int(cfg.edge_neg_ratio * n_pos), 1)
        if neg_idx.numel() > k:
            neg_idx = neg_idx[torch.randperm(neg_idx.numel(), device=neg_idx.device)[:k]]
        keep[neg_idx] = True

    ce = F.cross_entropy(logits[keep].float(), t[keep], reduction="none")
    if cfg.edge_loss == "focal":
        ce = ((1.0 - torch.exp(-ce)) ** cfg.focal_gamma) * ce                      # reduz o peso dos fáceis
    return ce.sum() / max(n_pos, 1)


def compute_loss(outputs: dict, m: MatchResult, cfg: Seq2MatrixConfig) -> dict:
    """
    outputs: saída do modelo; m: resultado do matching para o mesmo lote.
    Devolve {"loss" (o que se deriva), "loss_nodes", "loss_type", "loss_span", "loss_edges", "n_pos_edges"}.
    """
    l_type = type_loss(outputs["type_logits"], m.type_target, cfg)
    l_span = span_loss(outputs, m)
    l_nodes = l_type + cfg.loss_w_span * l_span
    l_edges = edge_loss(outputs["edge_logits"], m.edge_target, cfg)
    return {
        "loss": cfg.loss_w_nodes * l_nodes + cfg.loss_w_edges * l_edges,
        "loss_nodes": l_nodes.detach(),
        "loss_type": l_type.detach(),
        "loss_span": l_span.detach(),
        "loss_edges": l_edges.detach(),
        "n_pos_edges": int((m.edge_target != schema.NO_EDGE_ID).sum()),
    }