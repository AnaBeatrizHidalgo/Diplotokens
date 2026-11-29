"""
Teste de fumaça do treino (dados -> modelo -> pareamento -> perda -> otimizador -> checkpoint),
com um BERT minúsculo na CPU. Usa o tokenizer real do PubMedBERT (se não estiver no cache, o teste é pulado).
pytest tests/test_seq2matrix_train.py -v
"""

from types import SimpleNamespace

import pytest
import torch
from transformers import BertConfig, BertModel

from diplo_graph03.modeling.seq2matrix.config import Seq2MatrixConfig
from diplo_graph03.modeling.seq2matrix.data import WindowDataset, build_tokenizer, make_loader
from diplo_graph03.modeling.seq2matrix.model import Seq2Matrix
from diplo_graph03.modeling.seq2matrix.train import (
    batch_counts,
    finalize,
    fit,
    load_checkpoint,
    save_checkpoint,
    to_device,
)
from diplo_graph03.modeling.seq2matrix.matching import match

TEXT = "He has pain in elbow.\nA test was done.\nResult was normal.\n"


def _ent(eid, label, word):
    s = TEXT.index(word)
    return SimpleNamespace(id=eid, label=label, spans=[(s, s + len(word))], text=word)


def _doc():
    ents = [_ent("T1", "PATIENT", "He"), _ent("T2", "SYMPTOM", "pain"), _ent("T3", "ANATOMY", "elbow"),
            _ent("T4", "EXAM", "test"), _ent("T5", "RESULT", "normal")]
    rels = [SimpleNamespace(label="HAS_SYMPTOM", arg1="T1", arg2="T2"),
            SimpleNamespace(label="OCCURS_IN", arg1="T2", arg2="T3"),
            SimpleNamespace(label="UNDERGOES", arg1="T1", arg2="T4"),
            SimpleNamespace(label="REVEALS", arg1="T4", arg2="T5")]
    return SimpleNamespace(id="d1", text=TEXT, entities={e.id: e for e in ents}, relations=rels)


def _tiny_encoder():
    return BertModel(BertConfig(vocab_size=30522, hidden_size=48, num_hidden_layers=1,
                                num_attention_heads=4, intermediate_size=64))


@pytest.fixture(scope="module")
def tok():
    try:
        return build_tokenizer(Seq2MatrixConfig().encoder_name)
    except OSError:
        pytest.skip("tokenizer do PubMedBERT indisponível (sem cache nem rede)")


def _cfg(**kw):
    base = dict(max_nodes=4, max_len=32, decoder_heads=4, decoder_ffn_dim=64, edge_hidden=32,
                decoder_layers=1, freeze_encoder=False, lr=3e-3, lr_encoder=3e-3, epochs=120,
                batch_size=3, decoder_dropout=0.0, edge_dropout=0.0, warmup_ratio=0.0, fp16=False,
                early_stopping_patience=1000)
    base.update(kw)
    return Seq2MatrixConfig(**base)


def test_treino_reduz_a_perda_e_o_checkpoint_recarrega(tok, tmp_path):
    cfg = _cfg()
    ds = WindowDataset([_doc()], cfg, tok)
    loader = make_loader(ds, cfg)
    model = Seq2Matrix(cfg, encoder=_tiny_encoder())

    hist = fit(model, loader, None, cfg, torch.device("cpu"), out_dir=tmp_path, log_every=10_000)

    assert len(hist) == cfg.epochs
    assert hist[-1]["train"]["loss"] < 0.3 * hist[0]["train"]["loss"]      # o modelo aprende
    assert (tmp_path / "last.pt").exists() and (tmp_path / "config.yaml").exists()
    assert len((tmp_path / "history.jsonl").read_text().splitlines()) == cfg.epochs

    # ida e volta do checkpoint: as mesmas saídas em modo de avaliação
    model2, _ = load_checkpoint(tmp_path / "last.pt", encoder=_tiny_encoder())
    # o encoder minúsculo novo é aleatório; com encoder descongelado o checkpoint trouxe o dele
    batch = to_device(next(iter(loader)), torch.device("cpu"))
    model.eval(), model2.eval()
    a = model(batch["input_ids"], batch["attention_mask"], batch["token_mask"])
    b = model2(batch["input_ids"], batch["attention_mask"], batch["token_mask"])
    assert torch.allclose(a["edge_logits"], b["edge_logits"], atol=1e-5)


def test_checkpoint_com_encoder_congelado_nao_guarda_o_encoder(tok, tmp_path):
    cfg = _cfg(freeze_encoder=True)
    model = Seq2Matrix(cfg, encoder=_tiny_encoder())
    save_checkpoint(model, tmp_path / "m.pt")
    state = torch.load(tmp_path / "m.pt")["state_dict"]
    assert state and not any(k.startswith("encoder.") for k in state)


def test_diagnosticos_com_previsao_perfeita_e_com_previsao_vazia(tok):
    import torch.nn.functional as F

    from diplo_graph03 import schema

    cfg = _cfg()
    ds = WindowDataset([_doc()], cfg, tok)
    batch = next(iter(make_loader(ds, cfg)))
    B, C = batch["node_types"].size(0), cfg.max_nodes
    L, N = batch["input_ids"].size(1), cfg.num_slots
    zeros = {"type_logits": torch.zeros(B, C, schema.N_NODE_CLASSES),
             "start_logits": torch.zeros(B, C, L), "end_logits": torch.zeros(B, C, L),
             "edge_logits": torch.zeros(B, N, N, schema.N_EDGE_CLASSES)}
    m = match(zeros, batch, cfg)
    perfect = {
        "type_logits": F.one_hot(m.type_target, schema.N_NODE_CLASSES).float() * 20,
        "start_logits": F.one_hot(m.start_target.clamp(min=0), L).float() * 20,
        "end_logits": F.one_hot(m.end_target.clamp(min=0), L).float() * 20,
        "edge_logits": F.one_hot(m.edge_target, schema.N_EDGE_CLASSES).float() * 20,
    }
    d = finalize(batch_counts(perfect, m))
    assert d["type_acc"] == d["empty_acc"] == d["span_exact"] == d["edge_f1"] == 1.0

    nada = {**perfect, "edge_logits": F.one_hot(torch.full_like(m.edge_target, schema.NO_EDGE_ID),
                                                 schema.N_EDGE_CLASSES).float() * 20}
    d0 = finalize(batch_counts(nada, m))
    assert d0["edge_recall"] == 0.0 and d0["edge_f1"] == 0.0               # previu "nenhuma aresta"