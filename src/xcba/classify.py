"""Supervised classifiers on the edge embeddings (port of the authors' notebook 2).

Hyper-parameters are those hard-coded in the authors' notebook. NOTE: the paper text says
the CatBoost model was tuned with 5-fold GridSearchCV, but the released notebook uses fixed
values (iterations=300, learning_rate=0.1, depth=3). We use the notebook values by default
and record this discrepancy for the reproducibility analysis.
"""
import hashlib
import time

import numpy as np
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.ensemble import (ExtraTreesClassifier, HistGradientBoostingClassifier,
                              RandomForestClassifier)
from sklearn.metrics import (accuracy_score, f1_score, matthews_corrcoef, precision_score,
                             recall_score)
from xgboost import XGBClassifier

MODELS = {
    "catboost": lambda s: CatBoostClassifier(iterations=300, learning_rate=0.1, depth=3,
                                             verbose=0, random_seed=s, thread_count=4,
                                             allow_writing_files=False),
    "lightgbm": lambda s: LGBMClassifier(objective="binary", num_leaves=10, learning_rate=0.1,
                                         boosting_type="dart", random_state=s,
                                         num_iteration=50, verbose=-1, n_jobs=4),
    "xgboost": lambda s: XGBClassifier(n_estimators=50, learning_rate=0.1, max_depth=3,
                                       objective="binary:logistic", random_state=s,
                                       n_jobs=4),
    "hgb": lambda s: HistGradientBoostingClassifier(max_iter=50, learning_rate=0.1,
                                                    max_depth=3, random_state=s),
    "rfc": lambda s: RandomForestClassifier(max_depth=3, min_samples_split=200,
                                            min_samples_leaf=10, n_jobs=4, random_state=s),
    "etc": lambda s: ExtraTreesClassifier(min_samples_split=800, min_samples_leaf=20,
                                          max_depth=3, n_jobs=4, random_state=s),
}


def metrics(y_true, y_pred):
    return {"acc": accuracy_score(y_true, y_pred),
            "f1_macro": f1_score(y_true, y_pred, average="macro"),
            "precision": precision_score(y_true, y_pred),
            "dr": recall_score(y_true, y_pred),  # detection rate = recall of the attack class
            "mcc": matthews_corrcoef(y_true, y_pred)}


def per_class(attack_names, pred, model, seed):
    """Share of test rows flagged as attack, per attack type: the detection rate for attack
    types and the false-positive rate for 'Benign'."""
    out = []
    for name in np.unique(attack_names):
        m = attack_names == name
        out.append({"model": model, "seed": seed, "attack": name, "n_test": int(m.sum()),
                    "flagged_share": float(pred[m].mean())})
    return out


class ChunkedScaler:
    """Same result as sklearn's StandardScaler (mean, population std, zero std -> 1), fitted
    on train only as in the authors' notebook 2, cell 6. It works in row chunks with float64
    accumulators, so the 2.4M x 256 float32 matrix of a 10% run is never copied to float64
    (that copy alone exceeds the container's 5 GB)."""

    def fit(self, X, chunk=200_000, sample_weight=None):
        """With sample_weight (row counts after dedup_weighted) the result equals fitting on
        the original, un-deduplicated rows."""
        n, s, ss = 0.0, np.zeros(X.shape[1]), np.zeros(X.shape[1])
        for i in range(0, len(X), chunk):
            b = np.asarray(X[i:i + chunk], dtype=np.float64)
            w = (np.ones(len(b)) if sample_weight is None
                 else np.asarray(sample_weight[i:i + chunk], dtype=np.float64))
            n, s, ss = n + w.sum(), s + w @ b, ss + w @ (b * b)
        self.mean_ = s / n
        std = np.sqrt(np.maximum(ss / n - self.mean_ ** 2, 0.0))
        self.scale_ = np.where(std == 0, 1.0, std)
        return self

    def transform_inplace(self, X, chunk=200_000):
        m, sc = self.mean_.astype(X.dtype), self.scale_.astype(X.dtype)
        for i in range(0, len(X), chunk):
            X[i:i + chunk] -= m
            X[i:i + chunk] /= sc
        return X

    def transform(self, X):
        return ((np.asarray(X) - self.mean_) / self.scale_).astype(np.float32)


def dedup_weighted(X, y, chunk=200_000):
    """Collapse identical (embedding, label) rows into one row weighted by its count.

    E-GraphSAGE edge embeddings depend only on the two endpoint node embeddings, so many
    flows share an identical embedding (10% run, seed 13: 2.40M train rows, 0.55M unique).
    For the gradient-boosting models a weighted unique row gives the same training loss as
    its copies; we use it because CatBoost's internal copy of the full 2.4M x 256 matrix does
    not fit in the 5 GB container. Rows are keyed by a 128-bit BLAKE2 hash of their bytes.
    Returns (X_unique float32, y_unique, weights, n_original_rows)."""
    keys = np.empty(len(X), dtype="V17")
    for i in range(0, len(X), chunk):
        blk = np.ascontiguousarray(X[i:i + chunk])
        lab = np.asarray(y[i:i + chunk], dtype=np.uint8)
        keys[i:i + len(blk)] = [hashlib.blake2b(r.tobytes(), digest_size=16).digest()
                                + bytes([l]) for r, l in zip(blk, lab)]
    _, first, counts = np.unique(keys, return_index=True, return_counts=True)
    del keys
    Xu = np.empty((len(first), X.shape[1]), dtype=np.float32)
    order = np.argsort(first)
    first, counts = first[order], counts[order]
    for i in range(0, len(first), chunk):  # gather in index order: sequential reads of a mmap
        Xu[i:i + chunk] = X[first[i:i + chunk]]
    return Xu, np.asarray(y)[first], counts.astype(np.float64), len(X)


def run_models(X_train, y_train, X_test, y_test, names, seed, scaler=None, chunk=200_000,
               sample_weight=None):
    """Fit each supervised model; return (metric rows, {name: test predictions}).
    X_test may be a read-only memory map: it is scaled and predicted chunk by chunk."""
    rows, preds = [], {}
    prep = scaler.transform if scaler is not None else np.asarray
    for name in names:
        model = MODELS[name](seed)
        t0 = time.time()
        model.fit(X_train, y_train, sample_weight=sample_weight)
        fit_s = time.time() - t0
        pred = np.concatenate([np.asarray(model.predict(prep(X_test[i:i + chunk]))).ravel()
                               for i in range(0, len(X_test), chunk)]).astype(np.int8)
        preds[name] = pred
        rows.append({"model": name, "seed": seed, **metrics(y_test, pred),
                     "train_seconds": round(fit_s, 1)})
        print(rows[-1], flush=True)
        del model
    return rows, preds
