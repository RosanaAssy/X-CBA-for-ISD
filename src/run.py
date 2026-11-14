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
    prep = D.preprocess(df, a.seed, a.test_size)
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
    prep = joblib.load(out / "prep.joblib")
    ckpt = Path(a.ckpt) if a.ckpt else out / "dgi.pt"
    for split in ("train", "test"):
        g = D.build_graph(prep[split], a.bidirectional)
        f = g.edata["h"].shape[-1]
        dgi = M.DGI(f, f)
        dgi.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
        dgi.eval()
        emb = M.embed_edges(dgi.encoder, g)
        df = pd.DataFrame(emb, columns=[str(i) for i in range(emb.shape[1])])
        df["Attack"] = prep["lab_enc"].inverse_transform(g.edata["Attack"].numpy())
        df["Label"] = g.edata["Label"].numpy()
        df.to_parquet(out / f"{split}_embedded.parquet")
        print(split, "embeddings", df.shape, flush=True)


def stage_classify(a, out):
    tr = pd.read_parquet(out / "train_embedded.parquet")
    te = pd.read_parquet(out / "test_embedded.parquet")
    drop = ["Attack", "Label"]
    rows = C.run_models(tr.drop(columns=drop), tr["Label"], te.drop(columns=drop), te["Label"],
                        a.models.split(","), a.seed)
    pd.DataFrame(rows).to_csv(out / "metrics.csv", index=False)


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
    p.add_argument("--models", default="catboost")
    p.add_argument("--stages", default="prep,train,embed,classify")
    p.add_argument("--no-bidirectional", dest="bidirectional", action="store_false")
    a = p.parse_args()

    out = Path("outputs") / a.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(a), indent=2))
    set_seed(a.seed)
    for stage in a.stages.split(","):
        print(f"\n===== {stage} =====", flush=True)
        globals()[f"stage_{stage}"](a, out)


if __name__ == "__main__":
    main()
