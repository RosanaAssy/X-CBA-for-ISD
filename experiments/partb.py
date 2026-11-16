"""Part B pitfall experiments that reuse a Table II run (see experiments/HYPOTHESES.md).

Each test reads outputs/<run>/ written by src/run.py and changes one thing only:

  raw       H1 (P6)  CatBoost on the 39 preprocessed flow features, no GNN
  lookup    H2 (P4)  majority label of the same ordered IP pair in training, no model
  perclass  H5 (P7)  per-attack-type detection rate of X-CBA-CatBoost
  baserate  H6 (P8)  precision and false alarms at 1% and 0.1% attack prevalence
  splits    H3 (P4)  pair-disjoint split; H4 (P5) baselines chosen on validation, not test

Usage (inside the container, project root):
    python experiments/partb.py raw --runs "table2_ckpt_f0.10_s*"
    python experiments/partb.py all --runs "table2_ckpt_f0.10_s*"
Results: results/partb/<test>.csv (one row per seed, or per seed x setting).

Rows follow the X-CBA convention: every flow appears twice (u->v and v->u), as edges of the
bidirectional graph. Per-flow features and labels are the same for both copies.
"""
import argparse
import glob
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from xcba import classify as C  # noqa: E402

OUT = Path("results/partb")


def runs(pattern):
    dirs = sorted(Path(p) for p in glob.glob(f"outputs/{pattern}"))
    if not dirs:
        raise SystemExit(f"no runs match outputs/{pattern}")
    return dirs


def seed_of(d):
    return json.loads((d / "config.json").read_text())["seed"]


def doubled(part):
    """Edge-level arrays in build_graph(bidirectional=True) order."""
    s, t = part["src"], part["dst"]
    return (np.concatenate([s, t]), np.concatenate([t, s]),
            np.concatenate([part["label"], part["label"]]),
            np.concatenate([part["attack"], part["attack"]]))


def xcba_row(d, model="catboost"):
    m = pd.read_csv(d / "metrics.csv")
    return m[m.model == model].iloc[0]


def test_raw(d):
    """H1: identical rows, split, seed and CatBoost settings; input = flow features."""
    prep = joblib.load(d / "prep.joblib")
    seed = seed_of(d)
    tr, te = prep["train"], prep["test"]
    model = C.MODELS["catboost"](seed).fit(tr["h"], tr["label"])
    pred = np.asarray(model.predict(te["h"])).ravel().astype(np.int8)
    # each flow is two rows in X-CBA's evaluation; duplicating both sides leaves the metrics
    # unchanged, so we score once per flow
    m = C.metrics(te["label"], pred)
    ref = xcba_row(d)
    return {"seed": seed, "n_features": tr["h"].shape[1], **{f"raw_{k}": v for k, v in m.items()},
            **{f"xcba_{k}": ref[k] for k in m}}


def test_lookup(d):
    """H2: predict the majority training label of the same ordered (src, dst) pair."""
    prep = joblib.load(d / "prep.joblib")
    seed = seed_of(d)
    s_tr, d_tr, y_tr, _ = doubled(prep["train"])
    s_te, d_te, y_te, _ = doubled(prep["test"])
    tr = pd.DataFrame({"k": pd.Series(s_tr) + ">" + pd.Series(d_tr), "y": y_tr})
    rate = tr.groupby("k")["y"].mean()
    k_te = pd.Series(s_te) + ">" + pd.Series(d_te)
    r = k_te.map(rate)
    seen = r.notna().to_numpy()
    pred = (r.fillna(0.0).to_numpy() > 0.5).astype(np.int8)  # unseen pair -> benign
    m = C.metrics(y_te, pred)
    ref = xcba_row(d)
    att = y_te == 1
    return {"seed": seed, "test_rows": len(y_te), "share_pair_seen": seen.mean(),
            "share_attack_pair_seen": seen[att].mean(),
            "share_benign_pair_seen": seen[~att].mean(),
            "train_pairs": len(rate),
            **{f"lookup_{k}": v for k, v in m.items()},
            **{f"xcba_{k}": ref[k] for k in m}}


def test_perclass(d, model="catboost", min_n=100):
    """H5: detection rate per attack type (flagged share of its test rows)."""
    pc = pd.read_csv(d / "per_class.csv")
    pc = pc[pc.model == model].copy()
    pc["seed"] = seed_of(d)
    pc["eligible"] = (pc.attack != "Benign") & (pc.n_test >= min_n)
    return pc


def test_baserate(d, model="catboost", prevalences=(0.01, 0.001), draws=10):
    """H6: keep every benign test row, subsample attack rows to the target prevalence."""
    seed = seed_of(d)
    y = np.load(d / "test_labels.npz")["label"]
    f = d / "preds.npz" if (d / "preds.npz").exists() else d / "preds_cb.npz"
    pred = np.load(f)[model]
    ben, att = np.flatnonzero(y == 0), np.flatnonzero(y == 1)
    fp = int(pred[ben].sum())
    rng = np.random.default_rng(seed)
    rows = [{"seed": seed, "prevalence": float(len(att) / len(y)), "draw": -1,
             "n_attack": len(att), "precision": C.metrics(y, pred)["precision"],
             "dr": pred[att].mean(), "false_alarms_per_1M_benign": fp / len(ben) * 1e6}]
    for p in prevalences:
        n_att = int(round(p * len(ben) / (1 - p)))
        for k in range(draws):
            a = rng.choice(att, size=n_att, replace=False)
            tp = int(pred[a].sum())
            rows.append({"seed": seed, "prevalence": p, "draw": k, "n_attack": n_att,
                         "precision": tp / (tp + fp) if tp + fp else float("nan"),
                         "dr": tp / n_att,
                         "false_alarms_per_1M_benign": fp / len(ben) * 1e6})
    return pd.DataFrame(rows)


def test_splits(d):
    """H3 (P4) pair-disjoint split and H4 (P5) validation-based baseline selection.

    H3: CatBoost F1-macro of outputs/partb_pair_<frac>_s<seed> vs the Table II run.
    H4: for each Anomal-E detector, test F1-macro when parameters are chosen on a validation
    split (metrics_val.csv) vs on the test set (metrics.csv, as in the Anomal-E code). Within
    the validation run the same fitted candidates are also ranked by test F1 ('oracle'), so
    the selection rule is the only difference."""
    seed = seed_of(d)
    rows = []
    pair = Path(str(d).replace("table2_ckpt", "partb_pair")) / "metrics.csv"
    if pair.exists():
        m = pd.read_csv(pair).set_index("model").loc["catboost"]
        ref = xcba_row(d)
        rows.append({"seed": seed, "test": "H3", "model": "catboost",
                     "before_f1_macro": ref.f1_macro, "after_f1_macro": m.f1_macro,
                     "before_dr": ref.dr, "after_dr": m.dr})
    if (d / "metrics_val.csv").exists():
        val = pd.read_csv(d / "metrics_val.csv").set_index("model")
        tst = pd.read_csv(d / "metrics.csv").set_index("model")
        grid = pd.read_csv(d / "unsup_grid_val.csv")
        for name in val.index:
            g = grid[grid.model == name.replace("anomale-", "")]
            rows.append({"seed": seed, "test": "H4", "model": name,
                         "before_f1_macro": tst.loc[name, "f1_macro"],
                         "after_f1_macro": val.loc[name, "f1_macro"],
                         "oracle_same_fits_f1_macro": g.test_f1.max(),
                         "before_dr": tst.loc[name, "dr"], "after_dr": val.loc[name, "dr"]})
    return pd.DataFrame(rows)


TESTS = {"raw": test_raw, "lookup": test_lookup, "perclass": test_perclass,
         "baserate": test_baserate, "splits": test_splits}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("test", choices=[*TESTS, "all"])  # "all" = raw lookup perclass baserate
    p.add_argument("--runs", default="table2_ckpt_f0.10_s*")
    p.add_argument("--suffix", default="", help="appended to output names, e.g. _pair")
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    todo = ["raw", "lookup", "perclass", "baserate"] if a.test == "all" else [a.test]
    for name in todo:
        parts = []
        for d in runs(a.runs):
            print(f"{name}: {d.name}", flush=True)
            r = TESTS[name](d)
            parts.append(r if isinstance(r, pd.DataFrame) else pd.DataFrame([r]))
        df = pd.concat(parts, ignore_index=True)
        df.to_csv(OUT / f"{name}{a.suffix}.csv", index=False)
        print(df.to_string(max_cols=12), flush=True)


if __name__ == "__main__":
    main()
