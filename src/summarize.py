"""Aggregate metrics over seeds and compare with the paper's Table II.

Usage (inside the container):
    python src/summarize.py --runs "table2_f0.1_s*" --out results/table2
Writes <out>.csv (mean and std per model and metric, plus the paper's values) and <out>.md.
"""
import argparse
import glob
from pathlib import Path

import pandas as pd

# Table II of the paper (NF-CSE-CIC-IDS2018-v2): F1-macro, accuracy, DR, in %.
PAPER_TABLE2 = {
    "anomale-if": (81.11, 89.79, 91.84),
    "anomale-hbos": (91.89, 96.86, 77.79),
    "anomale-pca": (92.57, 97.11, 79.16),
    "anomale-cblof": (94.38, 97.80, 82.67),
    "rfc": (96.53, 98.61, 88.50),
    "ae": (97.76, 99.13, 94.92),
    "xgboost": (98.45, 99.36, 94.85),
    "lightgbm": (98.56, 99.40, 95.19),
    "catboost": (98.73, 99.47, 95.74),
}
METRICS = ["f1_macro", "acc", "dr", "precision", "mcc"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", required=True, help="glob of run names under outputs/")
    p.add_argument("--file", default="metrics.csv", help="metrics file name in each run")
    p.add_argument("--out", required=True)
    a = p.parse_args()

    paths = sorted(glob.glob(f"outputs/{a.runs}/{a.file}"))
    if not paths:
        raise SystemExit(f"no outputs/{a.runs}/{a.file}")
    df = pd.concat([pd.read_csv(f).assign(run=Path(f).parent.name) for f in paths])
    df[METRICS] = df[METRICS] * 100
    g = df.groupby("model")[METRICS].agg(["mean", "std"])
    g.columns = [f"{m}_{s}" for m, s in g.columns]
    g["n_seeds"] = df.groupby("model").size()
    for i, m in enumerate(["f1_macro", "acc", "dr"]):
        g[f"{m}_paper"] = [PAPER_TABLE2.get(x, (None,) * 3)[i] for x in g.index]
        g[f"{m}_gap"] = g[f"{m}_mean"] - g[f"{m}_paper"]
    order = list(PAPER_TABLE2) + sorted(set(g.index) - set(PAPER_TABLE2))
    g = g.reindex([m for m in order if m in g.index])

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    g.round(3).to_csv(out.with_suffix(".csv"))
    lines = ["| Model | F1-macro paper | F1-macro ours | Acc paper | Acc ours | DR paper | DR ours "
             "| Precision ours | MCC ours | seeds |", "|" + "---|" * 10]
    fmt = lambda r, m: f"{r[m + '_mean']:.2f} ± {r[m + '_std']:.2f}"
    paper = lambda v: "–" if pd.isna(v) else f"{v:.2f}"
    for model, r in g.iterrows():
        lines.append(f"| {model} | {paper(r['f1_macro_paper'])} | {fmt(r, 'f1_macro')} | "
                     f"{paper(r['acc_paper'])} | {fmt(r, 'acc')} | {paper(r['dr_paper'])} | "
                     f"{fmt(r, 'dr')} | {fmt(r, 'precision')} | {fmt(r, 'mcc')} | "
                     f"{int(r['n_seeds'])} |")
    lines.append(f"\nRuns: {', '.join(sorted(df.run.unique()))}. Values in %, mean ± std over seeds.")
    out.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
