"""
Pareamento: alinha as previsões do modelo (na ordem das queries) com o gabarito (na ordem do texto).

Os candidatos a nó não têm ordem: a query 3 pode ter achado o 1º nó do gabarito, e a query 0 o 2º.
Antes de calcular a perda é preciso saber quem corresponde a quem. Isso é feito por janela:

  * matching = "hungarian": algoritmo húngaro sobre o custo
        custo[c, j] = - cost_type * P(tipo certo do nó j | query c)
                      - cost_span * ( P(início certo) + P(fim certo) )
    (probabilidades do próprio modelo, sem gradiente: o pareamento só decide quem é quem);
  * matching = "text_order": a query c é pareada com o c-ésimo nó do gabarito (ordem do texto),
    sem húngaro (ablação).

O que sai (MatchResult) são os ALVOS JÁ REORDENADOS para a ordem das queries; as queries sem par
ficam com alvo EMPTY, sem posição e sem arestas. O slot do paciente, se existe, já está pareado
por construção (slot 0 do modelo = slot 0 do gabarito).
Convenção de índices: o candidato c do modelo é o slot c + patient_offset; o nó j do gabarito é o
slot j + patient_offset do gabarito (ver data.py).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from diplo_graph03 import schema
from diplo_graph03.modeling.seq2matrix.config import Seq2MatrixConfig
from diplo_graph03.modeling.seq2matrix.data import IGNORE


@dataclass
class MatchResult:
    pairs: list                  # por amostra: (queries, nós do gabarito), dois arrays numpy alinhados
    matched: torch.Tensor        # [B, C] bool: a query tem um nó do gabarito
    type_target: torch.Tensor    # [B, C] classe de nó (EMPTY_ID nas queries sem par)
    start_target: torch.Tensor   # [B, C] token inicial (IGNORE nas queries sem par)
    end_target: torch.Tensor     # [B, C] token final (IGNORE nas queries sem par)
    slot_to_gold: torch.Tensor   # [B, N] slot do gabarito de cada slot do modelo (-1 = nenhum)
    edge_target: torch.Tensor    # [B, N, N] classes de aresta na ordem das queries


def _cost_matrix(outputs: dict, batch: dict, cfg: Seq2MatrixConfig) -> torch.Tensor:
    """Custo [B, C, M] de parear cada query com cada nó do gabarito (colunas de padding são lixo)."""
    p_type = outputs["type_logits"].float().softmax(-1)
    p_start = outputs["start_logits"].float().softmax(-1)
    p_end = outputs["end_logits"].float().softmax(-1)
    C, dev = p_type.size(1), p_type.device

    def pick(p, idx):                                    # p [B, C, X], idx [B, M] -> [B, C, M]
        idx = idx.to(dev).clamp(min=0)                   # o padding (IGNORE) vira 0; é descartado depois
        return torch.gather(p, 2, idx[:, None, :].expand(-1, C, -1))

    pt = pick(p_type, batch["node_types"])
    ps = pick(p_start, batch["node_starts"])
    pe = pick(p_end, batch["node_ends"])
    return -(cfg.cost_type * pt + cfg.cost_span * (ps + pe))


@torch.no_grad()
def match(outputs: dict, batch: dict, cfg: Seq2MatrixConfig) -> MatchResult:
    """
    outputs: saída do modelo (type_logits, start_logits, end_logits).
    batch:   lote do collate (node_types, node_starts, node_ends, num_nodes, edge_target).
    """
    B, C, _ = outputs["type_logits"].shape
    dev = outputs["type_logits"].device
    off, N = cfg.patient_offset, cfg.num_slots
    assert batch["edge_target"].size(1) == N, "edge_target não tem num_slots linhas: config diferente da usada em data.py?"
    num_nodes = batch["num_nodes"].tolist()

    cost = _cost_matrix(outputs, batch, cfg).cpu().numpy() if cfg.matching == "hungarian" else None

    # ---- 1) quem é quem
    pairs = []
    for b, m in enumerate(num_nodes):
        if m == 0:
            q = g = np.zeros(0, dtype=np.int64)
        elif cfg.matching == "text_order":
            q = g = np.arange(min(m, C))
        else:
            q, g = linear_sum_assignment(cost[b, :, :m])
        pairs.append((np.asarray(q, dtype=np.int64), np.asarray(g, dtype=np.int64)))

    # ---- 2) alvos de nó na ordem das queries
    node_types, node_starts, node_ends = (batch[k].cpu() for k in ("node_types", "node_starts", "node_ends"))
    matched = torch.zeros(B, C, dtype=torch.bool)
    type_t = torch.full((B, C), schema.EMPTY_ID, dtype=torch.long)
    start_t = torch.full((B, C), IGNORE, dtype=torch.long)
    end_t = torch.full((B, C), IGNORE, dtype=torch.long)
    slot_to_gold = torch.full((B, N), -1, dtype=torch.long)
    if cfg.patient_slot:
        slot_to_gold[:, 0] = 0                           # o paciente já está pareado
    for b, (q, g) in enumerate(pairs):
        if len(q) == 0:
            continue
        q, g = torch.as_tensor(q), torch.as_tensor(g)
        matched[b, q] = True
        type_t[b, q] = node_types[b, g]
        start_t[b, q] = node_starts[b, g]
        end_t[b, q] = node_ends[b, g]
        slot_to_gold[b, q + off] = g + off

    # ---- 3) matriz de arestas reordenada: E'[i, k] = E[gold(i), gold(k)]; sem par = NO_EDGE
    E = batch["edge_target"].cpu()
    ext = torch.full((B, N + 1, N + 1), schema.NO_EDGE_ID, dtype=torch.long)
    ext[:, :N, :N] = E
    g_idx = slot_to_gold.clone()
    g_idx[g_idx < 0] = N                                 # linha/coluna extra, toda NO_EDGE
    bi = torch.arange(B)[:, None, None]
    edge_t = ext[bi, g_idx[:, :, None], g_idx[:, None, :]]

    return MatchResult(pairs, matched.to(dev), type_t.to(dev), start_t.to(dev), end_t.to(dev),
                       slot_to_gold.to(dev), edge_t.to(dev))