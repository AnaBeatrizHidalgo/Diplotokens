"""
Avaliação por ENTIDADE (não por subtoken): uma entidade só conta como acerto se tipo e
limites (início e fim) forem exatamente os mesmos da referência.
"""

import numpy as np


def bio_spans(tags) -> list[tuple]:
    """Converte uma sequência BIO em entidades (tipo, início, fim exclusivo)."""
    spans, typ, start = [], None, 0
    for i, t in enumerate(list(tags) + ["O"]):
        if t == "O" or t.startswith("B-") or (t.startswith("I-") and t[2:] != typ):
            if typ is not None:
                spans.append((typ, start, i))
                typ = None
            if t != "O":
                typ, start = t[2:], i
    return spans


def entity_f1(y_true, y_pred, doc) -> dict:
    """
    y_true, y_pred: tags BIO por subtoken; doc: id do caso de cada subtoken (mesma ordem).
    Retorna {tipo: {p, r, f1, support}, "micro": {...}}.
    """
    y_true, y_pred, doc = map(np.asarray, (y_true, y_pred, doc))
    counts = {}   # tipo -> [tp, fp, fn]

    bounds = np.flatnonzero(doc[1:] != doc[:-1]) + 1
    for s, e in zip(np.r_[0, bounds], np.r_[bounds, len(doc)]):
        gold = set(bio_spans(y_true[s:e]))
        pred = set(bio_spans(y_pred[s:e]))
        for typ, *_ in gold | pred:
            counts.setdefault(typ, [0, 0, 0])
        for sp in gold & pred:
            counts[sp[0]][0] += 1
        for sp in pred - gold:
            counts[sp[0]][1] += 1
        for sp in gold - pred:
            counts[sp[0]][2] += 1

    def prf(tp, fp, fn):
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        return {"p": p, "r": r, "f1": 2 * p * r / (p + r) if p + r else 0.0, "support": tp + fn}

    report = {t: prf(*c) for t, c in sorted(counts.items())}
    report["micro"] = prf(*(sum(c[i] for c in counts.values()) for i in range(3)))
    return report


def print_report(report: dict) -> None:
    print(f"{'tipo':28s} {'P':>6s} {'R':>6s} {'F1':>6s} {'n':>6s}")
    for typ, m in report.items():
        print(f"{typ:28s} {m['p']:6.3f} {m['r']:6.3f} {m['f1']:6.3f} {m['support']:6d}")


# ================================================================ contagens brutas (nós/arestas)
#
# entity_f1/EdgeClassifier.evaluate já davam P/R/F1, mas "support" é só o tamanho do gabarito
# (tp+fn) -- não respondem "quantas entidades/arestas o modelo PREVIU" (tp+fp). As duas funções
# abaixo devolvem as 3 contagens cruas (gold/pred/tp) por tipo, pra responder isso direto, sem
# reduzir a uma métrica. Usadas nos notebooks de avaliação de cada abordagem (seq2tags/seq2seq/
# seq2matrix) antes de comparar os modelos entre si (ver compare_metric/plot_* mais abaixo).

def entity_counts(y_true, y_pred, doc) -> dict:
    """
    Quantas entidades de cada tipo existem no gabarito (`gold`), quantas o modelo previu
    (`pred`) e quantas bateram exatamente tipo+limites (`tp`) -- mesma extração de spans do
    entity_f1, só que devolvendo as contagens em vez de P/R/F1.

    y_true, y_pred: tags BIO por subtoken; doc: id do caso de cada subtoken (mesma ordem).
    Retorna {tipo: {"gold", "pred", "tp"}, "total": {...}} (total soma todos os tipos).
    """
    y_true, y_pred, doc = map(np.asarray, (y_true, y_pred, doc))
    counts = {}   # tipo -> [gold, pred, tp]

    bounds = np.flatnonzero(doc[1:] != doc[:-1]) + 1
    for s, e in zip(np.r_[0, bounds], np.r_[bounds, len(doc)]):
        gold = set(bio_spans(y_true[s:e]))
        pred = set(bio_spans(y_pred[s:e]))
        for typ, *_ in gold | pred:
            counts.setdefault(typ, [0, 0, 0])
        for sp in gold:
            counts[sp[0]][0] += 1
        for sp in pred:
            counts[sp[0]][1] += 1
        for sp in gold & pred:
            counts[sp[0]][2] += 1

    report = {t: {"gold": g, "pred": p, "tp": tp} for t, (g, p, tp) in sorted(counts.items())}
    report["total"] = {k: sum(v[k] for v in report.values()) for k in ("gold", "pred", "tp")}
    return report


def edge_counts(y_true, y_pred, no_edge_label: str = "NO_EDGE") -> dict:
    """
    Contrapartida de entity_counts para arestas: quantas arestas de cada tipo existem no
    gabarito, quantas o modelo previu e quantas bateram exatamente (tipo E par de nós iguais).

    y_true, y_pred: rótulo por par candidato (inclui `no_edge_label`), já alinhados (mesma
    ordem) -- ex.: saída de EdgeClassifier.predict/predict_masked e o "y" de
    features.build_edge_dataset. `no_edge_label` é o rótulo de "sem aresta" (schema.NO_EDGE
    nos 3 modelos do time); não entra em "total" (só soma os tipos de aresta reais).
    Retorna {tipo: {"gold", "pred", "tp"}, "total": {...}}.
    """
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    types = sorted(set(y_true) | set(y_pred))

    report = {}
    for t in types:
        report[t] = {
            "gold": int((y_true == t).sum()),
            "pred": int((y_pred == t).sum()),
            "tp":   int(((y_true == t) & (y_pred == t)).sum()),
        }
    pos_types = [t for t in types if t != no_edge_label]
    report["total"] = {k: sum(report[t][k] for t in pos_types) for k in ("gold", "pred", "tp")}
    return report


# ================================================================ comparação entre modelos
#
# Para comparar as 3 abordagens do time (seq2tags/seq2seq/seq2matrix): cada notebook de
# avaliação salva seus resultados com save_metrics, e um notebook de comparação (ou a própria
# célula final de qualquer um deles) carrega os 3 com load_metrics e chama compare_metric/
# plot_* -- nenhuma dessas funções conhece o nome de um modelo específico, só recebe um dict
# {nome_do_modelo: ...}.

def save_metrics(path, **named_reports) -> None:
    """
    Salva em `path` (JSON) os reports/contagens passados por nome, ex.:
        save_metrics(path, node_counts=.., node_report=.., edge_counts=.., edge_report=..)
    Formato comum entre os 3 modelos do time -- cada um salva o seu (ex.: "seq2tags_test_
    metrics.json", "seq2seq_test_metrics.json", ...), e um notebook de comparação carrega
    todos com load_metrics.
    """
    import json
    from pathlib import Path

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(named_reports, indent=2, ensure_ascii=False), encoding="utf-8")


def load_metrics(path) -> dict:
    """Carrega o que foi salvo com save_metrics (dict com as chaves usadas na hora de salvar)."""
    import json
    from pathlib import Path

    return json.loads(Path(path).read_text(encoding="utf-8"))


def compare_metric(results: dict, scope: str = "micro", metric: str = "f1") -> dict:
    """
    Extrai 1 número por modelo de um conjunto de reports, pronto para plot_bar_comparison.

    results : {nome_do_modelo: report}, onde `report` está no formato de entity_f1 ou
               EdgeClassifier.evaluate (1 dict por tipo + uma chave agregada).
    scope   : qual chave agregada usar -- "micro" (nós) ou o começo de
              "micro (só arestas positivas)" (arestas: basta passar "micro" mesmo, o
              prefixo é casado automaticamente) -- ou o nome de um tipo específico
              (ex. "DISEASE") para comparar modelos num tipo só.
    metric  : "p", "r", "f1" ou "support"/"gold"/"pred"/"tp" (depende do que `report` tiver).

    Retorna {nome_do_modelo: valor}.
    """
    out = {}
    for name, report in results.items():
        scope_key = scope if scope in report else next(
            (k for k in report if k.startswith(scope)), None)
        if scope_key is None:
            raise KeyError(f"'{scope}' não encontrado no report de '{name}' (chaves: {list(report)})")
        out[name] = report[scope_key][metric]
    return out


def plot_bar_comparison(values: dict, ylabel: str = "", title: str = "", ax=None):
    """
    Gráfico de barras simples, 1 barra por modelo.

    values : {nome_do_modelo: número} -- ex.: saída de compare_metric.
    Retorna o Axes (dá pra passar `ax` de um subplot e montar um painel com vários no mesmo
    notebook, ex.: 1 painel pra nós e 1 pra arestas lado a lado).
    """
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=(1.6 * max(len(values), 2), 4))
    names, vals = list(values.keys()), list(values.values())
    bars = ax.bar(names, vals, color="#4C72B0")
    fmt = "%.3f" if all(0 <= v <= 1.0001 for v in vals) else "%d"
    ax.bar_label(bars, fmt=fmt)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    return ax


def plot_counts_comparison(results: dict, title: str = "", ax=None):
    """
    Gráfico de barras agrupadas (ouro / previsto / correto) comparando modelos -- responde
    visualmente "quantos nós/arestas cada modelo identificou" frente ao gabarito.

    results : {nome_do_modelo: counts}, onde `counts` é a saída de entity_counts/edge_counts
               (usa a chave "total" de cada um).
    """
    import matplotlib.pyplot as plt

    names = list(results.keys())
    gold = [results[n]["total"]["gold"] for n in names]
    pred = [results[n]["total"]["pred"] for n in names]
    tp = [results[n]["total"]["tp"] for n in names]

    x = np.arange(len(names))
    w = 0.25
    if ax is None:
        _, ax = plt.subplots(figsize=(1.8 * max(len(names), 2), 4))
    ax.bar(x - w, gold, width=w, label="ouro", color="#8c8c8c")
    ax.bar(x, pred, width=w, label="previsto", color="#4C72B0")
    ax.bar(x + w, tp, width=w, label="correto (tp)", color="#55A868")
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_title(title)
    ax.legend()
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    return ax
