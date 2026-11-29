from diplo_graph03 import config
from diplo_graph03.modeling.seq2matrix.compare_runs import compare, plot_curves

df = compare(config.MODELS_DIR / "seq2matrix", base="base")
print(df.round(3).to_string())
plot_curves(config.MODELS_DIR / "seq2matrix", ["base", "decoder_layers_1"], "edge_f1")
