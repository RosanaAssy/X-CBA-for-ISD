"""Export one run's training graph as plain arrays for DGI training on Colab (no DGL, no pickle).

Writes outputs/<run>/train_graph.npz with the per-flow arrays; the Colab notebook doubles
them into both directions exactly as data.build_graph does. The script checks that this
reconstruction gives the same edges, in the same order, as build_graph.

Usage (inside the container): python src/export_graph.py --run table2_ckpt_f0.10_s13
"""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from xcba import data as D


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    a = p.parse_args()
    out = Path("outputs") / a.run
    part = joblib.load(out / "prep.joblib")["train"]

    n = len(part["src"])
    ids, uniques = pd.factorize(np.concatenate([part["src"], part["dst"]]))  # as build_graph
    src, dst = ids[:n].astype(np.int64), ids[n:].astype(np.int64)
    h = np.asarray(part["h"], dtype=np.float32)

    g = D.build_graph(part, bidirectional=True)  # reference
    u, v = g.edges()
    assert np.array_equal(u.numpy(), np.concatenate([src, dst]))
    assert np.array_equal(v.numpy(), np.concatenate([dst, src]))
    assert np.array_equal(g.edata["h"].numpy().reshape(len(u), -1), np.concatenate([h, h]))
    assert g.num_nodes() == len(uniques)

    f = out / "train_graph.npz"
    np.savez_compressed(f, src=src, dst=dst, h=h, num_nodes=np.int64(len(uniques)))
    print(f"{f}: {n:,} flows -> {2 * n:,} edges, {len(uniques):,} nodes, F={h.shape[1]}; "
          f"matches build_graph")


if __name__ == "__main__":
    main()
