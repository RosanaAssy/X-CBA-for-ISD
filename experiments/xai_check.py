"""Sanity check of the paper's explainers (Figs. 2 and 3), on a small run.

The authors explain the DGI model with dgl.nn.GNNExplainer and PGExplainer through a patched
DGI.forward (notebook 3_xai_boosted_anomal-e.ipynb, cell 9), reproduced in AuthorsDGI below.
Reading that code and DGL 2.1's explainers suggests the explanations cannot depend on the
model:

* GNNExplainer passes its masks as `feat` and `eweight`; the patched forward ignores both and
  returns `torch.tensor([[l1 + l2, 0]], requires_grad=True)`, a new tensor with no autograd
  link to the model, so only the mask regularisers drive the masks.
* PGExplainer is called once with `training=True` and never trained (`train_step` is never
  called); with `embed=True` the patched forward returns the raw edge features, which DGL
  indexes by node id.

Test (a model-randomisation sanity check, Adebayo et al., NeurIPS 2018): compute both
explanations with (1) the authors' trained checkpoint and (2) the same architecture with
random weights, each from the same random seed. If the masks are identical, the explanation
carries no information about the trained model. We also record the gradient that the model
term sends to the edge mask.

Usage (inside the container): python experiments/xai_check.py --run eq_f02_s13
Writes results/xai/xai_check_<run>.json and the mask arrays to outputs/<run>/xai_masks.npz.
"""
import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import torch
import torch.nn as nn
from dgl.nn import GNNExplainer, PGExplainer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from xcba import data as D  # noqa: E402
from xcba import model as M  # noqa: E402


class AuthorsDGI(nn.Module):
    """The authors' patched forward (notebook 3, cell 9), on our DGI module (same layers)."""

    def __init__(self, dgi, train_g):
        super().__init__()
        self.dgi = dgi
        self.node_h = train_g.ndata["h"]  # the authors read the global train_g, not `feat`
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, graph, feat, e_features, edge_weight=None, eweight=None, embed=False):
        feat = self.node_h
        positive = self.dgi.encoder(graph, feat, e_features, corrupt=False)
        negative = self.dgi.encoder(graph, feat, e_features, corrupt=True)
        if embed:
            return e_features
        positive, negative = positive[1], negative[1]
        summary = torch.sigmoid(positive.mean(dim=0))
        positive = self.dgi.discriminator(positive, summary)
        negative = self.dgi.discriminator(negative, summary)
        l1 = self.bce(positive, torch.ones_like(positive))
        l2 = self.bce(negative, torch.zeros_like(negative))
        return torch.tensor([[l1 + l2, 0]], requires_grad=True)


def explain(dgi, g, seed, epochs):
    model = AuthorsDGI(dgi, g)
    kw = {"e_features": g.edata["h"]}
    # as in notebook 3 (cells 33, 46): node features reshaped to 2-D (N, F) for the
    # explainers, edge features kept 3-D (E, 1, F); the patched forward ignores `feat`
    f2d = g.ndata["h"].reshape(g.num_nodes(), -1)
    torch.manual_seed(seed)
    gnn = GNNExplainer(model, num_hops=2, num_epochs=epochs, log=False)
    feat_mask, edge_mask = gnn.explain_graph(g, f2d, **kw)
    torch.manual_seed(seed)
    pg = PGExplainer(model, num_features=g.edata["h"].shape[-1], num_hops=2)
    _, pg_weight = pg.explain_graph(g, f2d, **kw, training=True)
    return feat_mask.numpy(), edge_mask.numpy(), pg_weight.detach().numpy()


def mask_grad(dgi, g):
    """Gradient of the model output (the term GNNExplainer maximises) w.r.t. an edge mask."""
    model = AuthorsDGI(dgi, g)
    eweight = torch.full((g.num_edges(),), 0.5, requires_grad=True)
    out = model(g, g.ndata["h"], g.edata["h"], eweight=eweight)
    out.log_softmax(dim=-1)[0, 0].backward()
    return None if eweight.grad is None else float(eweight.grad.abs().max())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True, help="run under outputs/ with prep.joblib")
    p.add_argument("--ckpt", default="outputs/best_dgi.pkl")
    p.add_argument("--epochs", type=int, default=100, help="GNNExplainer epochs (authors: 100)")
    p.add_argument("--seed", type=int, default=13)
    a = p.parse_args()

    out = Path("outputs") / a.run
    g = D.build_graph(joblib.load(out / "prep.joblib")["train"], bidirectional=True)
    f = g.edata["h"].shape[-1]
    print(f"train graph: {g.num_nodes():,} nodes, {g.num_edges():,} edges", flush=True)

    trained = M.DGI(f, f)
    trained.load_state_dict(torch.load(a.ckpt, map_location="cpu", weights_only=True))
    torch.manual_seed(a.seed + 1000)
    random_w = M.DGI(f, f)  # same architecture, random weights
    for m in (trained, random_w):
        m.eval()

    res = {"run": a.run, "edges": g.num_edges(), "epochs": a.epochs, "seed": a.seed,
           "grad_to_edge_mask_trained": mask_grad(trained, g),
           "grad_to_edge_mask_random": mask_grad(random_w, g)}
    masks = {}
    for name, m in (("trained", trained), ("random", random_w)):
        fm, em, pw = explain(m, g, a.seed, a.epochs)
        masks |= {f"{name}_feat": fm, f"{name}_edge": em, f"{name}_pg": pw}
        res[f"gnn_edge_mask_{name}"] = {"min": float(em.min()), "max": float(em.max()),
                                        "std": float(em.std())}
        print(name, "done", flush=True)
    for k in ("feat", "edge", "pg"):
        x, y = masks[f"trained_{k}"], masks[f"random_{k}"]
        res[f"{k}_identical_trained_vs_random"] = bool(np.array_equal(x, y))
        res[f"{k}_max_abs_diff"] = float(np.abs(x - y).max())
    # does the GNNExplainer ranking say anything about attacks? (rank correlation with label)
    y = g.edata["Label"].numpy()
    for k in ("edge", "pg"):
        s = masks[f"trained_{k}"]
        res[f"{k}_mean_score_attack"] = float(s[y == 1].mean())
        res[f"{k}_mean_score_benign"] = float(s[y == 0].mean())

    np.savez_compressed(out / "xai_masks.npz", **masks)
    Path("results/xai").mkdir(parents=True, exist_ok=True)
    Path(f"results/xai/xai_check_{a.run}.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
