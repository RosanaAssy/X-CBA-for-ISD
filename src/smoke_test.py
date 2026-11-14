"""Environment check ("environment runs" evidence for the checkpoint).

1. prints library versions;
2. builds a tiny random flow graph and checks that chunked `embed_edges` equals the
   encoder's own forward pass;
3. runs one DGI training step (loss must be finite);
4. optionally loads the authors' checkpoint with strict=True:  python src/smoke_test.py <best_dgi.pkl>
"""
import sys

import numpy as np
import torch

import catboost, category_encoders, dgl, lightgbm, pandas, sklearn, xgboost  # noqa: E401
from xcba import data as D
from xcba import model as M

for m in (torch, dgl, catboost, lightgbm, xgboost, sklearn, pandas, category_encoders):
    print(f"{m.__name__:18s} {m.__version__}")

torch.manual_seed(0); rng = np.random.default_rng(0)
n, f = 500, 39
part = {"src": np.array([f"10.0.0.{i}" for i in rng.integers(0, 40, n)]),
        "dst": np.array([f"10.0.1.{i}" for i in rng.integers(0, 40, n)]),
        "h": rng.random((n, f), dtype=np.float32), "label": rng.integers(0, 2, n),
        "attack": rng.integers(0, 3, n)}
g = D.build_graph(part)
print("graph", g.num_nodes(), "nodes", g.num_edges(), "edges (2 x", n, "flows)")
assert g.num_edges() == 2 * n

dgi = M.DGI(f, f)
loss = dgi(g, g.ndata["h"], g.edata["h"]); loss.backward()
assert torch.isfinite(loss), loss
print("DGI loss", float(loss))

dgi.eval()
with torch.no_grad():
    ref = dgi.encoder(g, g.ndata["h"], g.edata["h"])[1].numpy()
assert np.allclose(ref, M.embed_edges(dgi.encoder, g, chunk=97), atol=1e-5)
print("chunked embed_edges == encoder forward: OK")

if len(sys.argv) > 1:
    sd = torch.load(sys.argv[1], map_location="cpu", weights_only=True)
    print({k: tuple(v.shape) for k, v in sd.items()})
    f_ck = sd["encoder.layers.0.W_apply.weight"].shape[1] // 2
    M.DGI(f_ck, f_ck).load_state_dict(sd, strict=True)
    print(f"authors' checkpoint loads with strict=True (feature dim F={f_ck}): OK")
print("SMOKE TEST PASSED")
