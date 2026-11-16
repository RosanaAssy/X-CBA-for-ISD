"""Check that the DGL-free DGI training used on Colab matches the DGL pipeline.

Compares, for the same weights and the same random corruption:
  A  DGL graph      + DGI.forward          (what run.py --stages train uses)
  B  EdgeList       + DGI.forward          (pure-PyTorch aggregation)
  C  EdgeList       + dgi_loss_pairs       (pure PyTorch, loss over unique endpoint pairs)
on loss value, gradients, and 3 Adam steps from the same initialisation.

Usage (inside the container): python src/check_torch_train.py --run eq_f02_s13
"""
import argparse
import copy
import time
from pathlib import Path

import joblib
import torch

from xcba import data as D
from xcba import model as M


def loss_and_grads(dgi, fn, seed):
    dgi.zero_grad()
    torch.manual_seed(seed)
    t0 = time.time()
    loss = fn(dgi)
    loss.backward()
    grads = torch.cat([p.grad.flatten() for p in dgi.parameters()])
    return loss.item(), grads, time.time() - t0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--ckpt", default="outputs/best_dgi.pkl")
    p.add_argument("--double", action="store_true",
                   help="float64, to separate rounding from real differences")
    a = p.parse_args()
    dt = torch.float64 if a.double else torch.float32
    tol = 1e-9 if a.double else 1e-3  # float32: summation order alone moves grads ~1e-4

    g = D.build_graph(joblib.load(Path("outputs") / a.run / "prep.joblib")["train"], True)
    nf, ef = g.ndata["h"].to(dt), g.edata["h"].to(dt)
    u, v = g.edges()
    el = M.EdgeList(u, v, g.num_nodes())
    pu, pv, cnt = M.unique_pairs(el)
    f = ef.shape[-1]
    print(f"{g.num_edges():,} edges, {g.num_nodes():,} nodes, {len(pu):,} unique pairs "
          f"({len(pu) / g.num_edges():.1%})", flush=True)

    variants = {"A_dgl": lambda m: m(g, nf, ef),
                "B_torch": lambda m: m(el, nf, ef),
                "C_pairs": lambda m: M.dgi_loss_pairs(m, el, nf, ef, pu, pv, cnt)}
    ok = True
    for label, init in (("authors' checkpoint", a.ckpt), ("random init", None)):
        base = M.DGI(f, f)
        if init:
            base.load_state_dict(torch.load(init, map_location="cpu", weights_only=True))
        base = base.to(dt)
        res = {k: loss_and_grads(copy.deepcopy(base), fn, 7) for k, fn in variants.items()}
        la, ga, _ = res["A_dgl"]
        print(f"-- {label}")
        for k, (l, gr, t) in res.items():
            rel = ((gr - ga).norm() / ga.norm()).item()
            print(f"  {k:8s} loss {l:.6f}  |dloss| {abs(l - la):.2e}  rel grad diff {rel:.2e}  {t:.1f}s")
            ok &= abs(l - la) < tol and rel < tol

        # three Adam steps from the same initialisation
        traj = {}
        for k, fn in variants.items():
            m = copy.deepcopy(base)
            opt = torch.optim.Adam(m.parameters(), lr=1e-3)
            torch.manual_seed(11)
            ls = []
            for _ in range(3):
                opt.zero_grad()
                loss = fn(m)
                loss.backward()
                opt.step()
                ls.append(loss.item())
            traj[k] = ls
        print("  3-step losses:", {k: [f"{x:.9f}" for x in t] for k, t in traj.items()})
        ok &= all(max(abs(x - y) for x, y in zip(traj["A_dgl"], t)) < max(tol, 1e-6) * 1e3
                  for t in traj.values())
    print("EQUIVALENT" if ok else "MISMATCH")


if __name__ == "__main__":
    main()
