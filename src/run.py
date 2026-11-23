"""Pipeline driver: prep -> train -> embed -> classify. Everything lands in outputs/<name>/.

Example (UNSW-NB15-v2 pipeline test, 1% sample, 100 DGI epochs):
    python src/run.py --name unsw_test --csv data/NF-UNSW-NB15-v2.csv --frac 0.01 \
        --epochs 100 --stages prep,train,embed,classify

Use --ckpt to embed with an existing DGI checkpoint (e.g. the authors' best_dgi.pkl) and skip
`train`. Seeds are fixed from --seed; random permutations in DGI use torch's seed.
"""
import argparse
import json
import random
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from xcba import baselines as B
from xcba import classify as C
from xcba import data as D
from xcba import model as M


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def stage_prep(a, out):
    df, counts = D.load_stratified_sample(a.csv, a.frac, a.seed)
    print(f"sampled {len(df):,} flows"); print(pd.DataFrame(counts).T.to_string())
    prep = D.preprocess(df, a.seed, a.test_size, a.split)
    prep["class_counts"] = counts
    joblib.dump(prep, out / "prep.joblib")
    print("train/test flows:", len(prep["train"]["src"]), len(prep["test"]["src"]),
          "| feature dim:", len(prep["feat_cols"]))


def stage_train(a, out):
    prep = joblib.load(out / "prep.joblib")
    g = D.build_graph(prep["train"], a.bidirectional)
    f = g.edata["h"].shape[-1]
    print(f"train graph: {g.num_nodes():,} nodes, {g.num_edges():,} edges, F={f}", flush=True)
    dgi = M.DGI(f, f)
    opt = torch.optim.Adam(dgi.parameters(), lr=a.lr, weight_decay=0.0)
    best, log = 1e9, []
    for epoch in range(a.epochs):
        t0 = time.time()
        dgi.train(); opt.zero_grad()
        loss = dgi(g, g.ndata["h"], g.edata["h"])
        loss.backward(); opt.step()
        log.append({"epoch": epoch, "loss": loss.item(), "seconds": time.time() - t0})
        if loss.item() < best:  # best-by-training-loss, as in the authors' loop
            best = loss.item()
            torch.save(dgi.state_dict(), out / "dgi.pt")
        if epoch % 10 == 0:
            print(f"epoch {epoch:5d} loss {loss.item():.4f} {log[-1]['seconds']:.1f}s/epoch",
                  flush=True)
    pd.DataFrame(log).to_csv(out / "train_log.csv", index=False)


def stage_embed(a, out):
    """Edge embeddings -> <split>_emb.npy (float32, E x 256) + <split>_labels.npz."""
    prep = joblib.load(out / "prep.joblib")
    ckpt = Path(a.ckpt) if a.ckpt else out / "dgi.pt"
    for split in ("train", "test"):
        g = D.build_graph(prep[split], a.bidirectional)
        f = g.edata["h"].shape[-1]
        dgi = M.DGI(f, f)
        dgi.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
        dgi.eval()
        emb = M.embed_edges(dgi.encoder, g)
        np.save(out / f"{split}_emb.npy", emb)
        np.savez(out / f"{split}_labels.npz", label=g.edata["Label"].numpy(),
                 attack=g.edata["Attack"].numpy())
        print(split, "embeddings", emb.shape, flush=True)
        del g, emb


def stage_classify(a, out):
    """Supervised classifiers (X-CBA rows of Table II) and unsupervised detectors (Anomal-E
    rows and the AutoEncoder). Writes metrics.csv, per_class.csv and unsup_grid.csv."""
    X_tr = np.load(out / "train_emb.npy", mmap_mode="r")
    X_te = np.load(out / "test_emb.npy", mmap_mode="r")  # read from disk in chunks
    l_tr, l_te = np.load(out / "train_labels.npz"), np.load(out / "test_labels.npz")
    y_tr, y_te = l_tr["label"], l_te["label"]
    att_te = joblib.load(out / "prep.joblib")["lab_enc"].inverse_transform(l_te["attack"])
    names = a.models.split(",")
    sup = [n for n in names if n in C.MODELS]
    uns = [n for n in names if n in B.UNSUPERVISED]
    unknown = set(names) - set(sup) - set(uns)
    if unknown:
        raise SystemExit(f"unknown models: {sorted(unknown)}")

    rows, per, grid, all_preds = [], [], [], {}
    for name in uns:  # on unscaled embeddings, as in the Anomal-E code
        print(f"--- {name} (select on {a.select})", flush=True)
        best, cands = B.run_unsupervised(name, X_tr, y_tr, X_te, y_te, a.seed, select=a.select)
        pred = best.pop("pred")
        rows.append({"model": f"anomale-{name}" if name != "ae" else "ae", "seed": a.seed,
                     **C.metrics(y_te, pred), "train_seconds": best["fit_seconds"],
                     "params": json.dumps({k: v for k, v in best.items()
                                           if k not in ("model", "fit_seconds")})})
        print(rows[-1], flush=True)
        per += C.per_class(att_te, pred, rows[-1]["model"], a.seed)
        all_preds[rows[-1]["model"]] = pred
        grid += [{k: v for k, v in c.items() if k != "pred"} | {"seed": a.seed} for c in cands]
    if sup:
        if a.train_dedup:  # see C.dedup_weighted and docs/DEVIATIONS.md
            X_fit, y_fit, w_fit, n0 = C.dedup_weighted(X_tr, y_tr)
            print(f"train rows {n0:,} -> {len(X_fit):,} unique (embedding, label) rows", flush=True)
        else:
            X_fit, y_fit, w_fit = np.array(X_tr), y_tr, None
        scaler = C.ChunkedScaler().fit(X_fit, sample_weight=w_fit)
        scaler.transform_inplace(X_fit)
        sup_rows, preds = C.run_models(X_fit, y_fit, X_te, y_te, sup, a.seed, scaler=scaler,
                                       sample_weight=w_fit)
        del X_fit
        rows += sup_rows
        all_preds.update(preds)
        for name, pred in preds.items():
            per += C.per_class(att_te, pred, name, a.seed)
    # per-flow test predictions (int8), in test_labels.npz order: Part B (base rate, P8)
    np.savez_compressed(out / f"preds{a.tag}.npz", **all_preds)
    pd.DataFrame(rows).to_csv(out / f"metrics{a.tag}.csv", index=False)
    pd.DataFrame(per).to_csv(out / f"per_class{a.tag}.csv", index=False)
    if grid:
        pd.DataFrame(grid).to_csv(out / f"unsup_grid{a.tag}.csv", index=False)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--csv", help="path to the NF-*-v2 CSV (needed for prep)")
    p.add_argument("--frac", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=13)
    p.add_argument("--test-size", type=float, default=0.3)
    p.add_argument("--epochs", type=int, default=4000)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--ckpt", help="DGI checkpoint to embed with (default outputs/<name>/dgi.pt)")
    p.add_argument("--models", default="catboost",
                   help="comma list; supervised: " + ",".join(C.MODELS) +
                        "; unsupervised: " + ",".join(sorted(B.UNSUPERVISED)))
    p.add_argument("--select", choices=["test", "val"], default="test",
                   help="how unsupervised detectors pick parameters: 'test' = Anomal-E code "
                        "(best F1 on the test set), 'val' = 20%% validation split of train")
    p.add_argument("--tag", default="", help="suffix for result files, e.g. _val")
    p.add_argument("--stages", default="prep,train,embed,classify")
    p.add_argument("--split", choices=["random", "pair"], default="random",
                   help="train/test split: the authors' stratified random split, or "
                        "pair-disjoint (Part B, H3)")
    p.add_argument("--train-dedup", action="store_true",
                   help="train supervised models on unique (embedding, label) rows weighted by "
                        "count (needed for 10%% runs in 5 GB of RAM)")
    p.add_argument("--no-bidirectional", dest="bidirectional", action="store_false")
    a = p.parse_args()

    out = Path("outputs") / a.name
    out.mkdir(parents=True, exist_ok=True)
    (out / f"config{a.tag}.json").write_text(json.dumps(vars(a), indent=2))
    set_seed(a.seed)
    for stage in a.stages.split(","):
        print(f"\n===== {stage} =====", flush=True)
        globals()[f"stage_{stage}"](a, out)


if __name__ == "__main__":
    main()
