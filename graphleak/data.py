"""Loading graph datasets into one plain structure (numpy + scipy only)."""
from dataclasses import dataclass, field
from typing import Optional, List
import os
import numpy as np
import scipy.sparse as sp


@dataclass
class GraphData:
    X: np.ndarray                      # node features, (n, d)
    y: np.ndarray                      # labels: 1 fraud/anomaly, 0 normal, -1 unlabelled
    src: np.ndarray                    # edge sources (any relation, homogeneous view)
    dst: np.ndarray                    # edge targets
    time: Optional[np.ndarray] = None  # per-node time step (optional)
    group: Optional[np.ndarray] = None # per-node entity id, e.g. sender or user (optional)
    feature_names: Optional[List[str]] = None
    name: str = "dataset"
    info: dict = field(default_factory=dict)

    def __post_init__(self):
        self.X = np.asarray(self.X, dtype=np.float32)
        self.y = np.asarray(self.y).astype(int).ravel()
        n = self.X.shape[0]
        if self.y.shape[0] != n:
            raise ValueError(f"X has {n} rows but y has {self.y.shape[0]}")
        self.src = np.asarray(self.src, dtype=np.int64).ravel()
        self.dst = np.asarray(self.dst, dtype=np.int64).ravel()
        if len(self.src) and max(self.src.max(), self.dst.max()) >= n:
            raise ValueError("edge index out of range")
        for k in ("time", "group"):
            v = getattr(self, k)
            if v is not None:
                v = np.asarray(v).ravel()
                if v.shape[0] != n:
                    raise ValueError(f"{k} has {v.shape[0]} entries, expected {n}")
                setattr(self, k, v)
        if self.feature_names is None:
            self.feature_names = [f"f{j}" for j in range(self.X.shape[1])]

    @property
    def labelled(self):
        return np.where(self.y >= 0)[0]

    def adjacency(self):
        n = self.X.shape[0]
        A = sp.coo_matrix((np.ones(len(self.src), dtype=np.float32), (self.dst, self.src)), shape=(n, n)).tocsr()
        A = ((A + A.T) > 0).astype(np.float32)
        A.setdiag(0); A.eliminate_zeros()
        return A

    def neighbour_mean(self):
        A = self.adjacency()
        deg = np.asarray(A.sum(1)).ravel()
        deg[deg == 0] = 1
        return (np.asarray(A @ self.X) / deg[:, None]).astype(np.float32)

    def drop_features(self, cols):
        keep = [j for j in range(self.X.shape[1]) if j not in set(cols)]
        return GraphData(self.X[:, keep], self.y, self.src, self.dst, self.time, self.group,
                         [self.feature_names[j] for j in keep], self.name + f" (dropped {list(cols)})", dict(self.info))


def _from_mat(path, relation="homo"):
    import scipy.io as sio
    m = sio.loadmat(path)
    X = m["features"]; X = X.toarray() if sp.issparse(X) else np.asarray(X)
    y = np.asarray(m["label"]).ravel().astype(int)
    A = sp.coo_matrix(m[relation])
    info = {"source": path, "format": "CARE-GNN .mat", "relation": relation}
    # CARE-GNN's Amazon release stores 3,305 unlabelled users (rows 0-3304) with label 0.
    # CARE-GNN, DGL, BWGNN and GADBench all exclude them; so do we.
    if X.shape[0] == 11944 and "amazon" in os.path.basename(path).lower():
        y[:3305] = -1
        info["note"] = "rows 0-3304 are unlabelled users (stored as 0); treated as unlabelled, as in CARE-GNN, DGL, BWGNN, GADBench"
    return GraphData(X, y, A.row, A.col, name=os.path.basename(path), info=info)


def _from_npz(path):
    d = np.load(path, allow_pickle=False)
    get = lambda k: d[k] if k in d.files else None
    names = [str(s) for s in d["feature_names"]] if "feature_names" in d.files else None
    return GraphData(d["X"], d["y"], d["src"], d["dst"], get("time"), get("group"), names,
                     name=os.path.basename(path), info={"source": path, "format": "npz"})


def _from_csv(nodes_path, edges_path, label="label", time=None, group=None, id_col=None):
    import pandas as pd
    nd = pd.read_csv(nodes_path)
    ed = pd.read_csv(edges_path)
    if id_col:
        idx = {v: i for i, v in enumerate(nd[id_col].tolist())}
        s = ed.iloc[:, 0].map(idx); t = ed.iloc[:, 1].map(idx)
        ok = s.notna() & t.notna()
        src, dst = s[ok].astype(int).values, t[ok].astype(int).values
    else:
        src, dst = ed.iloc[:, 0].astype(int).values, ed.iloc[:, 1].astype(int).values
    meta = {label, time, group, id_col} - {None}
    feats = [c for c in nd.columns if c not in meta]
    return GraphData(nd[feats].values, nd[label].values, src, dst,
                     nd[time].values if time else None, nd[group].values if group else None,
                     feats, name=os.path.basename(nodes_path), info={"source": nodes_path, "format": "csv"})


def _from_elliptic(folder, extra=False):
    """Elliptic (elliptic_txs_*.csv) or Elliptic++ (txs_*.csv) folder. time = time step (1-49).
    Uses the original 165 features unless extra=True. Labels: illicit 1, licit 0, unknown -1."""
    import pandas as pd
    def find(names):
        for n in names:
            q = os.path.join(folder, n)
            if os.path.exists(q):
                with open(q, "rb") as fh:
                    if fh.read(40).startswith(b"version https://git-lfs"):
                        raise ValueError(f"{q} is a Git LFS pointer, not data")
                return q
        raise FileNotFoundError(f"none of {names} in {folder}")
    sub = "Transactions Dataset/"
    ff = find(["txs_features.csv", "elliptic_txs_features.csv", sub + "txs_features.csv"])
    fc = find(["txs_classes.csv", "elliptic_txs_classes.csv", sub + "txs_classes.csv"])
    fe = find(["txs_edgelist.csv", "elliptic_txs_edgelist.csv", sub + "txs_edgelist.csv"])
    first = open(ff).readline().split(",")[0].strip()
    try:
        float(first); has_header = False
    except ValueError:
        has_header = True
    feat = pd.read_csv(ff, header=0 if has_header else None)
    cols = list(feat.columns)
    fcols = cols[2:] if extra else cols[2:167]
    X = feat[fcols].apply(pd.to_numeric, errors="coerce").fillna(0.0).values
    tx = feat[cols[0]].values
    step = pd.to_numeric(feat[cols[1]]).values.astype(int)
    cls = pd.read_csv(fc); cls.columns = ["txId", "class"]
    cmap = dict(zip(cls["txId"].values, cls["class"].astype(str).str.strip().values))
    raw = np.array([cmap.get(t, "unknown") for t in tx])
    y = np.where(raw == "1", 1, np.where(raw == "2", 0, -1))
    ix = {t: i for i, t in enumerate(tx)}
    e = pd.read_csv(fe)
    a = np.array([ix.get(v, -1) for v in e.iloc[:, 0].values]); b = np.array([ix.get(v, -1) for v in e.iloc[:, 1].values])
    ok = (a >= 0) & (b >= 0)
    names = [str(c) for c in fcols] if has_header else [f"f{j}" for j in range(len(fcols))]
    return GraphData(X, y, a[ok], b[ok], time=step, feature_names=names, name=os.path.basename(folder.rstrip("/")),
                     info={"source": folder, "format": "Elliptic CSVs", "extra_features": extra})


def load(path, edges=None, relation="homo", label="label", time=None, group=None, id_col=None, extra=False):
    """Load a dataset. path: .mat (CARE-GNN release), .npz (keys X, y, src, dst, optional time,
    group, feature_names), a node .csv (then edges= is an edge .csv with source, target columns),
    or an Elliptic / Elliptic++ folder (time steps become the time attribute)."""
    p = os.path.expanduser(path)
    if os.path.isdir(p):
        return _from_elliptic(p, extra)
    if p.endswith(".mat"):
        return _from_mat(p, relation)
    if p.endswith(".npz"):
        return _from_npz(p)
    if p.endswith(".csv"):
        if edges is None:
            raise ValueError("a node .csv needs edges=<edge .csv>")
        return _from_csv(p, os.path.expanduser(edges), label, time, group, id_col)
    raise ValueError(f"unknown file type: {path}")
