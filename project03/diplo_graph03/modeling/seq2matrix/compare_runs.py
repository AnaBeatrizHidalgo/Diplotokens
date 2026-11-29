"""
Compara execuções do seq2matrix a partir de models/seq2matrix/<nome>/{history.jsonl, config.yaml}.

    from diplo_graph03 import config
    from diplo_graph03.modeling.seq2matrix.compare_runs import compare, plot_curves

    df = compare(config.MODELS_DIR / "seq2matrix", base="base")
    print(df.round(3).to_string())
    plot_curves(config.MODELS_DIR / "seq2matrix", ["base", "decoder_layers_1"], "edge_f1")

O que a tabela traz por execução: o que mudou em relação à base, quantas épocas rodou, a época em
que a perda de validação foi mínima (a mesma regra do best.pt) e as métricas de diagnóstico NESSA
época, mais o pico de F1 de arestas e de posição exata (para ver o quanto a escolha da época importa).

AVISO: são diagnósticos sobre os alvos pareados, não o F1 do grafo final. A coluna `nota` avisa quando
a comparação com a base não vale (alvos ou perda diferentes). Nesses casos, compare só com o F1 do
grafo (predict.py + evaluation.py).
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import yaml

METRICS = ("type_acc", "empty_acc", "span_exact", "edge_precision", "edge_recall", "edge_f1")

# Mudam os ALVOS (ou o pareamento): os diagnósticos deixam de medir a mesma coisa que na base.
TARGET_KEYS = {"window_lines", "max_nodes", "max_len", "max_span_len", "patient_slot", "mask_digits", "matching"}
# Mudam a definição da PERDA: a perda de validação deixa de ser comparável com a da base.
LOSS_KEYS = {"empty_weight", "loss_w_span", "loss_w_nodes", "loss_w_edges", "edge_loss",
             "focal_gamma", "edge_neg_ratio", "cost_type", "cost_span"}


def load_run(path) -> dict:
    path = Path(path)
    lines = (path / "history.jsonl").read_text(encoding="utf-8").splitlines()
    return {
        "name": path.name,
        "cfg": yaml.safe_load((path / "config.yaml").read_text(encoding="utf-8")),
        "history": [json.loads(line) for line in lines if line.strip()],
    }


def load_runs(runs_dir) -> dict:
    return {p.name: load_run(p) for p in sorted(Path(runs_dir).iterdir())
            if (p / "history.jsonl").exists() and (p / "config.yaml").exists()}


def summarize(run: dict) -> dict | None:
    """Resumo de uma execução com validação (None se não tem, como no teste de sanidade)."""
    vals = [(e["epoch"], e["val"]) for e in run["history"] if e.get("val")]
    if not vals:
        return None
    best_ep, best = min(vals, key=lambda x: x[1]["loss"])
    return {
        "run": run["name"],
        "epocas": len(run["history"]),
        "melhor_ep": best_ep,
        "val_loss": best["loss"],
        **{m: best[m] for m in METRICS},
        "edge_f1_pico": max(v["edge_f1"] for _, v in vals),
        "span_pico": max(v["span_exact"] for _, v in vals),
    }


def compare(runs_dir, base: str = "base") -> pd.DataFrame:
    runs = load_runs(runs_dir)
    base_cfg = runs[base]["cfg"] if base in runs else {}
    rows = []
    for name, run in runs.items():
        row = summarize(run)
        if row is None:
            continue
        changed = {k: v for k, v in run["cfg"].items() if base_cfg.get(k) != v}
        row["mudou"] = ", ".join(f"{k}={v}" for k, v in changed.items()) or "(igual à base)"
        notes = []
        if set(changed) & TARGET_KEYS:
            notes.append("alvos diferentes: compare pelo F1 do grafo")
        if set(changed) & LOSS_KEYS:
            notes.append("perda diferente: ignore val_loss")
        row["nota"] = "; ".join(notes)
        rows.append(row)
    df = pd.DataFrame(rows).set_index("run")
    if base in df.index:
        for m in METRICS:
            df["d_" + m] = df[m] - df.loc[base, m]
    return df


def plot_curves(runs_dir, names: list[str], metric: str = "edge_f1", ax=None):
    """Curvas da métrica de validação por época, uma linha por execução."""
    import matplotlib.pyplot as plt

    runs = load_runs(runs_dir)
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4))
    for name in names:
        pts = [(e["epoch"], e["val"][metric]) for e in runs[name]["history"] if e.get("val")]
        ax.plot(*zip(*pts), marker="o", ms=3, label=name)
    ax.set_xlabel("época")
    ax.set_ylabel(f"validação: {metric}")
    ax.legend()
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    return ax