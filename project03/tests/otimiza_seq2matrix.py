import time, torch
from diplo_graph03 import config
from diplo_graph03.preprocessing import dataset
from diplo_graph03.modeling.seq2matrix.config import Seq2MatrixConfig
from diplo_graph03.modeling.seq2matrix.data import WindowDataset, build_tokenizer, make_loader, select_docs
from diplo_graph03.modeling.seq2matrix.model import Seq2Matrix
from diplo_graph03.modeling.seq2matrix.train import to_device

cfg = Seq2MatrixConfig.from_yaml("configs/seq2matrix_base.yaml")
docs = dataset.load_docs(config.MACCROBAT_GRAFO_DIR)
splits = dataset.load_splits(config.SPLITS_JSON)
ds = WindowDataset(select_docs(docs, splits["train"])[:30], cfg, build_tokenizer(cfg.encoder_name))
dev = torch.device("cuda")
model = Seq2Matrix(cfg).to(dev).eval()
batches = [to_device(b, dev) for b in list(make_loader(ds, cfg))[:10]]

def bench(f):
    with torch.no_grad():
        for b in batches: f(b)                       # aquecimento
        torch.cuda.synchronize(); t = time.time()
        for _ in range(3):
            for b in batches: f(b)
        torch.cuda.synchronize()
    return (time.time() - t) / (3 * len(batches)) * 1000

print(f"só o encoder: {bench(lambda b: model.encode(b['input_ids'], b['attention_mask'])):.0f} ms por lote")
print(f"modelo completo (forward): {bench(lambda b: model(b['input_ids'], b['attention_mask'], b['token_mask'])):.0f} ms por lote")