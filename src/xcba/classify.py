"""Supervised classifiers on the edge embeddings (port of the authors' notebook 2).

Hyper-parameters are those hard-coded in the authors' notebook. NOTE: the paper text says
the CatBoost model was tuned with 5-fold GridSearchCV, but the released notebook uses fixed
values (iterations=300, learning_rate=0.1, depth=3). We use the notebook values by default
and record this discrepancy for the reproducibility analysis.
"""
import time

import numpy as np
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.ensemble import (ExtraTreesClassifier, HistGradientBoostingClassifier,
                              RandomForestClassifier)
from sklearn.metrics import (accuracy_score, f1_score, matthews_corrcoef, precision_score,
                             recall_score)
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

MODELS = {
    "catboost": lambda s: CatBoostClassifier(iterations=300, learning_rate=0.1, depth=3,
                                             verbose=0, random_seed=s, thread_count=4),
    "lightgbm": lambda s: LGBMClassifier(objective="binary", num_leaves=10, learning_rate=0.1,
                                         boosting_type="dart", random_state=s,
                                         num_iteration=50, verbose=-1),
    "xgboost": lambda s: XGBClassifier(n_estimators=50, learning_rate=0.1, max_depth=3,
                                       objective="binary:logistic", random_state=s),
    "hgb": lambda s: HistGradientBoostingClassifier(max_iter=50, learning_rate=0.1,
                                                    max_depth=3, random_state=s),
    "rfc": lambda s: RandomForestClassifier(max_depth=3, min_samples_split=200,
                                            min_samples_leaf=10, n_jobs=-1, random_state=s),
    "etc": lambda s: ExtraTreesClassifier(min_samples_split=800, min_samples_leaf=20,
                                          max_depth=3, n_jobs=-1, random_state=s),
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


def scale_inplace(X_train, X_test):
    """StandardScaler fitted on train only (authors' notebook 2, cell 6), applied in place
    so float32 arrays are not copied (memory)."""
    scaler = StandardScaler().fit(X_train)
    scaler.transform(X_train, copy=False)
    scaler.transform(X_test, copy=False)


def run_models(X_train, y_train, X_test, y_test, names, seed):
    """Fit each supervised model; return (metric rows, {name: test predictions})."""
    rows, preds = [], {}
    for name in names:
        model = MODELS[name](seed)
        t0 = time.time()
        model.fit(X_train, y_train)
        fit_s = time.time() - t0
        pred = np.asarray(model.predict(X_test)).ravel().astype(int)
        preds[name] = pred
        rows.append({"model": name, "seed": seed, **metrics(y_test, pred),
                     "train_seconds": round(fit_s, 1)})
        print(rows[-1], flush=True)
    return rows, preds
