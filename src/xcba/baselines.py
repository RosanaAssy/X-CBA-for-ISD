"""Unsupervised detectors on the edge embeddings: the Anomal-E baselines of Table II
(IF, HBOS, PCA, CBLOF) and the X-CBA AutoEncoder.

Protocol of the original Anomal-E code (github.com/waimorris/Anomal-E, notebook cells 33-68):
  * fit each detector on the benign training rows and, separately, on all training rows;
  * grid over one model parameter x contamination {0.001, 0.01, 0.04, 0.05, 0.1, 0.2};
  * keep the combination with the best F1-macro **on the test set**.
That last step tunes on the test set (pitfall P5). `select="test"` reproduces it;
`select="val"` instead holds out 20% of the training rows, picks the combination there and
reports the test score once (used for the P5 experiment).

Implementation notes (documented deviations):
  * pyod/sklearn set the decision threshold to the (1 - contamination) quantile of the
    training outlier scores. We compute scores once per fitted model and apply that same
    rule for every contamination value, instead of refitting six times: identical decisions,
    six times less compute.
  * To fit in 7 GB of RAM, each detector is fitted on at most `max_fit` randomly drawn rows of
    its fit set (IsolationForest only ever uses 256 rows per tree anyway). Test rows are
    scored in chunks.
  * The paper describes the AutoEncoder as Linear layers {F, 16, 8, 16, F} with ReLU. We put
    ReLU between layers but not on the output (a ReLU output could not reconstruct negative
    inputs); training settings are not given in the paper, ours are listed below. Its anomaly
    score is the per-row reconstruction MSE on standardised inputs.
"""
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import IsolationForest
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler

CONTAMINATION = [0.001, 0.01, 0.04, 0.05, 0.1, 0.2]
GRIDS = {  # parameter grids copied from the Anomal-E notebook
    "if": ("n_estimators", [20, 50, 100, 150]),
    "hbos": ("n_bins", [5, 10, 15, 20, 25, 30]),
    "pca": ("n_components", [5, 10, 15, 20, 25, 30]),
    "cblof": ("n_clusters", [2, 3, 5, 7, 9, 10]),
    "ae": ("epochs", [10]),
}
UNSUPERVISED = set(GRIDS)


class _AE:
    """{F,16,8,16,F} autoencoder; decision_function = reconstruction MSE (higher = outlier)."""

    def __init__(self, epochs, seed):
        self.epochs, self.seed = epochs, seed

    def fit(self, X):
        torch.manual_seed(self.seed)
        self.scaler = StandardScaler().fit(X)
        f = X.shape[1]
        self.net = nn.Sequential(nn.Linear(f, 16), nn.ReLU(), nn.Linear(16, 8), nn.ReLU(),
                                 nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, f))
        opt = torch.optim.Adam(self.net.parameters(), lr=1e-3)
        Xt = torch.from_numpy(self.scaler.transform(X).astype(np.float32))
        g = torch.Generator().manual_seed(self.seed)
        for _ in range(self.epochs):
            for idx in torch.randperm(len(Xt), generator=g).split(1024):
                opt.zero_grad()
                loss = ((self.net(Xt[idx]) - Xt[idx]) ** 2).mean()
                loss.backward()
                opt.step()
        return self

    @torch.no_grad()
    def decision_function(self, X):
        Xt = torch.from_numpy(self.scaler.transform(X).astype(np.float32))
        return ((self.net(Xt) - Xt) ** 2).mean(1).numpy()


def _make(name, value, seed):
    if name == "if":
        return IsolationForest(n_estimators=value, random_state=seed, n_jobs=4)
    if name == "hbos":
        from pyod.models.hbos import HBOS
        return HBOS(n_bins=value)
    if name == "pca":
        from pyod.models.pca import PCA
        return PCA(n_components=value, random_state=seed)
    if name == "cblof":
        from pyod.models.cblof import CBLOF
        return CBLOF(n_clusters=value, random_state=seed)
    if name == "ae":
        return _AE(value, seed)
    raise KeyError(name)


def _scores(model, X, chunk=200_000):
    """Outlier scores, higher = more anomalous, computed in chunks."""
    if isinstance(model, IsolationForest):
        fn = lambda a: -model.score_samples(a)
    else:
        fn = model.decision_function
    return np.concatenate([fn(X[i:i + chunk]) for i in range(0, len(X), chunk)])


def run_unsupervised(name, X_tr, y_tr, X_te, y_te, seed, select="test", max_fit=500_000):
    """Return (best_row, all_rows). Rows hold params, fit set, contamination, test preds."""
    rng = np.random.default_rng(seed)
    param, values = GRIDS[name]
    y_tr = np.asarray(y_tr)
    if select == "val":  # hold out 20% of training rows for model selection
        perm = rng.permutation(len(y_tr))
        val_idx, fit_pool = perm[: len(perm) // 5], perm[len(perm) // 5:]
    else:
        val_idx, fit_pool = None, np.arange(len(y_tr))

    candidates = []
    for fit_set in ("benign", "all"):
        pool = fit_pool[y_tr[fit_pool] == 0] if fit_set == "benign" else fit_pool
        idx = np.sort(rng.choice(pool, size=min(max_fit, len(pool)), replace=False))
        X_fit = np.ascontiguousarray(X_tr[idx])
        for value in values:
            t0 = time.time()
            try:
                model = _make(name, value, seed).fit(X_fit)
            except ValueError as e:  # CBLOF cannot always separate clusters; the Anomal-E
                print(f"  {name} {fit_set} {param}={value} skipped: {e}", flush=True)  # code
                continue                                                              # skips too

            s_fit = _scores(model, X_fit)
            s_te = _scores(model, X_te)
            s_val = _scores(model, X_tr[val_idx]) if val_idx is not None else None
            for con in CONTAMINATION:
                thr = np.quantile(s_fit, 1 - con)
                pred_te = (s_te > thr).astype(np.int8)
                test_f1 = f1_score(y_te, pred_te, average="macro")
                score = (f1_score(y_tr[val_idx], (s_val > thr).astype(int), average="macro")
                         if val_idx is not None else test_f1)
                candidates.append({"model": name, param: value, "fit_set": fit_set,
                                   "contamination": con, "select_f1": score,
                                   "test_f1": test_f1,
                                   "fit_seconds": round(time.time() - t0, 1),
                                   "pred": pred_te})
            del model
            print(f"  {name} {fit_set} {param}={value} done ({time.time() - t0:.0f}s)", flush=True)
    best = max(candidates, key=lambda r: r["select_f1"])
    return best, candidates
