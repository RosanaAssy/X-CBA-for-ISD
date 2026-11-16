"""Reproduce Fig. 3 of the paper ("Fidelity+" vs "Sparsity") and test what it measures.

The authors' notebook 4 (4_xai_performance*.ipynb, cells 5-22):
  * ranks training edges by an explainer score, sorted ASCENDING (keeps the lowest scores),
  * for keep ratios 10, 15, ..., 95 % retrains CatBoost(iterations=250, learning_rate=0.1,
    depth=3) with a StandardScaler on the kept edges only,
  * evaluates on the full test set, and plots (reference - metric) / reference as
    "Fidelity+" for F1-macro, accuracy and DR, where the reference is the same CatBoost
    trained on all training edges.

Orders compared here (same ratios, same CatBoost, same test set):
  GNNExplainer, PGExplainer          ascending, exactly as the authors
  GNNExplainer-desc, PGExplainer-desc  descending (keep the highest scores)
  Random-s<k>                         random permutations, seeds 13, 14, 15 (control)

If an explainer's curve is indistinguishable from the random control, Fig. 3 says nothing
about the explainer. Masks come from experiments/xai_check.py (outputs/<run>/xai_masks.npz);
they are bit-identical for the trained and a random-weight DGI, which is recorded here too.

Usage (inside the container):
    python experiments/fig3.py --run eq_f02_s13          # compute (resumable)
    python experiments/fig3.py --run eq_f02_s13 --plot   # figures + summary only
Outputs: results/fig3/fig3_<run>.csv, fig3_<run>_{f1,acc,dr}.png, fig3_<run>_summary.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.preprocessing import StandardScaler

RATIOS = list(range(10, 96, 5))
OUT = Path("results/fig3")


def fit_eval(X_tr, y_tr, X_te, y_te):
    sc = StandardScaler()
    Xa = sc.fit_transform(X_tr)
    Xb = sc.transform(X_te)
    # authors' settings; random_seed left at CatBoost's default as in notebook 4
    m = CatBoostClassifier(iterations=250, learning_rate=0.1, depth=3, verbose=0,
                           thread_count=4, allow_writing_files=False)
    m.fit(Xa, y_tr)
    p = m.predict(Xb).astype(int).ravel()
    return {"acc": accuracy_score(y_te, p), "f1_macro": f1_score(y_te, p, average="macro"),
            "precision": precision_score(y_te, p), "recall": recall_score(y_te, p)}


def orders(masks, n):
    o = {}
    for name, key in (("GNNExplainer", "trained_edge"), ("PGExplainer", "trained_pg")):
        s = masks[key].ravel()
        assert len(s) == n, f"{key}: {len(s)} scores for {n} training edges"
        asc = np.argsort(s, kind="stable")  # pandas sort_values default is also ascending
        o[name], o[name + "-desc"] = asc, asc[::-1]
    for k in (13, 14, 15):
        o[f"Random-s{k}"] = np.random.default_rng(k).permutation(n)
    return o


def compute(run):
    d = Path("outputs") / run
    X_tr = np.load(d / "train_emb.npy", mmap_mode="r")
    X_te = np.asarray(np.load(d / "test_emb.npy"))
    y_tr = np.load(d / "train_labels.npz")["label"]
    y_te = np.load(d / "test_labels.npz")["label"]
    masks = np.load(d / "xai_masks.npz")
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / f"fig3_{run}.csv"
    done = pd.read_csv(f) if f.exists() else pd.DataFrame(columns=["order", "ratio"])
    have = set(zip(done["order"], done["ratio"]))

    def record(order, ratio, idx):
        if (order, ratio) in have:
            return
        idx = np.sort(idx)  # row order does not matter to CatBoost; sorted reads are faster
        r = {"order": order, "ratio": ratio, "n_train": len(idx),
             "attack_share_kept": float(y_tr[idx].mean()),
             **fit_eval(np.asarray(X_tr[idx]), y_tr[idx], X_te, y_te)}
        print(r, flush=True)
        pd.DataFrame([r]).to_csv(f, mode="a", header=not f.exists(), index=False)
        have.add((order, ratio))

    n = len(y_tr)
    record("Reference", 100, np.arange(n))
    for name, o in orders(masks, n).items():
        for ratio in RATIOS:
            record(name, ratio, o[: n * ratio // 100])


def plot(run):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    df = pd.read_csv(OUT / f"fig3_{run}.csv")
    ref = df[df.order == "Reference"].iloc[0]
    for m in ("acc", "f1_macro", "recall"):
        df[m + "_drop"] = (ref[m] - df[m]) / ref[m]  # the authors' "Fidelity+"
    df = df[df.order != "Reference"].copy()
    rnd = df[df.order.str.startswith("Random")]
    band = rnd.groupby("ratio")[[c for c in df if c.endswith("_drop")]].agg(["min", "max", "mean"])

    titles = {"f1_macro": ("F1-Macro", "f1"), "acc": ("Accuracy", "acc"), "recall": ("DR", "dr")}
    for m, (title, short) in titles.items():
        c = m + "_drop"
        fig, ax = plt.subplots(figsize=(6.5, 4))
        ax.fill_between(band.index, band[(c, "min")], band[(c, "max")], color="0.8",
                        label="random order (3 seeds, min-max)")
        style = {"GNNExplainer": ("C0", "-"), "PGExplainer": ("C1", "-"),
                 "GNNExplainer-desc": ("C0", ":"), "PGExplainer-desc": ("C1", ":")}
        for name, (col, ls) in style.items():
            s = df[df.order == name].sort_values("ratio")
            ax.plot(s.ratio, s[c], color=col, ls=ls, marker="o", ms=3,
                    label=name + (" (authors' order)" if ls == "-" else ""))
        ax.axhline(0, color="k", lw=0.6)
        ax.set(xlabel="Sparsity (% of training edges kept)", ylabel="Fidelity+",
               title=f"{title} ({run})")
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(OUT / f"fig3_{run}_{short}.png", dpi=150)
        plt.close(fig)

    # does any explainer order leave the random band?
    summ = {"reference": {k: float(ref[k]) for k in ("acc", "f1_macro", "precision", "recall")}}
    for name in ("GNNExplainer", "PGExplainer", "GNNExplainer-desc", "PGExplainer-desc"):
        s = df[df.order == name].set_index("ratio")
        out = {}
        for m in ("f1_macro", "recall"):
            c = m + "_drop"
            lo, hi = band[(c, "min")], band[(c, "max")]
            outside = ((s[c] < lo) | (s[c] > hi))
            out[m] = {"max_abs_fidelity": float(s[c].abs().max()),
                      "ratios_outside_random_band": [int(r) for r in s.index[outside]],
                      "mean_fidelity": float(s[c].mean())}
        out["attack_share_kept_range"] = [float(s.attack_share_kept.min()),
                                          float(s.attack_share_kept.max())]
        summ[name] = out
    rb = {m: float(band[(m + "_drop", "max")].abs().max()) for m in ("f1_macro", "recall")}
    summ["random_band_max_abs"] = rb
    masks = np.load(Path("outputs") / run / "xai_masks.npz")
    summ["masks_identical_trained_vs_random_weights"] = {
        k: bool(np.array_equal(masks[f"trained_{k}"], masks[f"random_{k}"]))
        for k in ("edge", "pg")}
    (OUT / f"fig3_{run}_summary.json").write_text(json.dumps(summ, indent=2))
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--plot", action="store_true", help="only make figures and the summary")
    a = p.parse_args()
    if not a.plot:
        compute(a.run)
    plot(a.run)
