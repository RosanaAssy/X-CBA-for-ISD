"""Data loading, preprocessing and graph construction (port of authors' notebook 1).

Deviations from the authors' code, all deliberate and documented:
  * The stratified sample is drawn in two passes (class counts first, then chunked
    reading), so the full CSV never sits in RAM. Class sizes equal round(frac * n_class),
    exactly as pandas `groupby('Attack').sample(frac=...)`, but the selected rows differ.
  * The graph is built directly with DGL instead of via networkx (same edges, much faster).
"""
import numpy as np
import pandas as pd
import torch
import dgl
import category_encoders as ce
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, Normalizer

IP_COLS = ["IPV4_SRC_ADDR", "IPV4_DST_ADDR"]
PORT_COLS = ["L4_SRC_PORT", "L4_DST_PORT"]
# Columns target-encoded in the authors' notebook 1 (cell 12).
CAT_COLS = ["TCP_FLAGS", "L7_PROTO", "PROTOCOL", "CLIENT_TCP_FLAGS", "SERVER_TCP_FLAGS",
            "ICMP_TYPE", "ICMP_IPV4_TYPE", "DNS_QUERY_ID", "DNS_QUERY_TYPE",
            "FTP_COMMAND_RET_CODE"]


def load_stratified_sample(csv_path, frac=0.1, seed=13, chunksize=500_000):
    """Return (sample_df, per_class_counts). Exact per-class sizes, low peak memory."""
    # Category dtype keeps this pass at ~tens of MB even for 18.9M rows. A truncated last row
    # (as in our copy of CSE-CIC) has no Attack value -> NaN -> code -1 -> never sampled.
    attack = pd.read_csv(csv_path, usecols=lambda c: c.strip() == "Attack", dtype="category")
    attack = attack.iloc[:, 0]
    codes = attack.cat.codes.to_numpy()
    rng = np.random.default_rng(seed)
    keep = np.zeros(len(codes), dtype=bool)
    counts = {}
    for code, name in enumerate(attack.cat.categories):
        idx = np.flatnonzero(codes == code)
        n = int(round(len(idx) * frac))
        keep[rng.choice(idx, size=n, replace=False)] = True
        counts[name] = {"full": len(idx), "sampled": n}
    parts, start = [], 0
    for chunk in pd.read_csv(csv_path, chunksize=chunksize):
        chunk.columns = chunk.columns.str.strip()
        parts.append(chunk[keep[start:start + len(chunk)]])
        start += len(chunk)
    return pd.concat(parts, ignore_index=True), counts


def pair_disjoint_split(X, y, test_size, seed):
    """Part B, H3 (P4): no unordered IP pair occurs in both train and test.

    Unordered pairs are shuffled with the seed and assigned to the test set until it holds
    `test_size` of the flows, so the split is 70/30 by flows, not by pairs."""
    a, b = X["IPV4_SRC_ADDR"].to_numpy(), X["IPV4_DST_ADDR"].to_numpy()
    key = pd.Series(np.where(a < b, a + "|" + b, b + "|" + a), index=X.index)
    sizes = key.value_counts()
    order = np.random.default_rng(seed).permutation(len(sizes))
    cum = sizes.iloc[order].cumsum().to_numpy()
    test_pairs = set(sizes.index[order[: int(np.searchsorted(cum, test_size * len(X))) + 1]])
    te = key.isin(test_pairs).to_numpy()
    return X[~te], X[te], y[~te], y[te]


def preprocess(df, seed=13, test_size=0.3, split="random"):
    """Split, target-encode, clean and L2-normalise (authors' cells 6-17).

    Order is the authors': drop ports -> split -> target-encoder fitted on train only ->
    inf/NaN to 0 -> per-row Normalizer on all non-IP columns.
    Returns dict with train/test edge arrays, the label encoder and feature names.
    """
    df = df.copy()
    for c in IP_COLS:
        df[c] = df[c].astype(str)
    df = df.drop(columns=[c for c in PORT_COLS if c in df.columns])
    X = df.drop(columns=["Attack", "Label"])
    y = df[["Attack", "Label"]]
    if split == "random":  # the authors' stratified random split
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=test_size, random_state=seed, stratify=y)
    elif split == "pair":
        X_tr, X_te, y_tr, y_te = pair_disjoint_split(X, y, test_size, seed)
    else:
        raise ValueError(split)

    cat_cols = [c for c in CAT_COLS if c in X.columns]
    enc = ce.TargetEncoder(cols=cat_cols).fit(X_tr, y_tr.Label)
    X_tr, X_te = enc.transform(X_tr), enc.transform(X_te)
    for part in (X_tr, X_te):
        part.replace([np.inf, -np.inf], np.nan, inplace=True)
        part.fillna(0, inplace=True)

    feat_cols = list(X_tr.columns[2:])  # first two columns are the IP addresses
    norm = Normalizer().fit(X_tr[feat_cols])
    lab_enc = LabelEncoder().fit(df["Attack"])

    def pack(X_, y_):
        return {
            "src": X_["IPV4_SRC_ADDR"].to_numpy(),
            "dst": X_["IPV4_DST_ADDR"].to_numpy(),
            "h": norm.transform(X_[feat_cols]).astype(np.float32),
            "label": y_["Label"].to_numpy(),
            "attack": lab_enc.transform(y_["Attack"]),
        }

    return {"train": pack(X_tr, y_tr), "test": pack(X_te, y_te),
            "lab_enc": lab_enc, "feat_cols": feat_cols, "cat_cols": cat_cols}


def build_graph(part, bidirectional=True):
    """Flows -> DGL graph (IPs are nodes, flows are edges).

    The authors call networkx `to_directed()` on an undirected MultiGraph, which gives every
    flow two edges (u->v and v->u). `bidirectional=True` reproduces that (so downstream
    row counts are 2x the number of flows).
    Edge features/labels live in edata['h'] (E,1,F), ['Label'], ['Attack']; node features
    are all-ones (N,1,F), as in the paper (nodes carry no features of their own).
    """
    n = len(part["src"])
    ids, uniques = pd.factorize(np.concatenate([part["src"], part["dst"]]))
    s, d = ids[:n], ids[n:]
    h, label, attack = part["h"], part["label"], part["attack"]
    if bidirectional:
        s, d = np.concatenate([s, d]), np.concatenate([d, s])
        h, label, attack = (np.concatenate([a, a]) for a in (h, label, attack))
    g = dgl.graph((torch.from_numpy(s.astype(np.int64)), torch.from_numpy(d.astype(np.int64))),
                  num_nodes=len(uniques))
    f = h.shape[1]
    g.edata["h"] = torch.from_numpy(h).reshape(-1, 1, f)
    g.edata["Label"] = torch.from_numpy(np.asarray(label, dtype=np.int64))
    g.edata["Attack"] = torch.from_numpy(np.asarray(attack, dtype=np.int64))
    g.ndata["h"] = torch.ones(g.num_nodes(), 1, f)
    return g
