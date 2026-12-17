"""Convert the official DGraph-Fin release (DGraphFin.zip / dgraphfin.npz) into a graphleak .npz.

Usage:
    python3 scripts/prepare_dgraphfin.py path/to/DGraphFin.zip   (or the extracted dgraphfin.npz)

Writes dgraphfin_graphleak.npz next to the input, with:
    X      node features (17)
    y      1 = fraud (overdue), 0 = normal, -1 = background nodes (classes 2 and 3) and anything else
    src, dst  edges
    time   per node: the earliest timestamp of any edge touching the node (nodes with no edges get the
           median), used by graphleak's temporal check. Edge timestamps are relative days in the release.

Then run:
    python3 -m graphleak audit path/to/dgraphfin_graphleak.npz --out runs/dgraphfin
(the .npz already contains 'time', so the temporal check runs automatically.)
"""
import os, sys, zipfile, io
import numpy as np


def load_raw(path):
    if path.endswith(".zip"):
        with zipfile.ZipFile(path) as z:
            name = next(n for n in z.namelist() if n.lower().endswith(".npz"))
            return np.load(io.BytesIO(z.read(name)))
    return np.load(path)


def main(path):
    d = load_raw(os.path.expanduser(path))
    print("keys in release:", list(d.keys()))
    X = d["x"].astype(np.float32)
    y_raw = d["y"].astype(int).ravel()
    ei = d["edge_index"]
    if ei.shape[0] != 2:
        ei = ei.T
    src, dst = ei[0].astype(np.int64), ei[1].astype(np.int64)
    ts = d["edge_timestamp"].astype(np.float64).ravel() if "edge_timestamp" in d else None

    y = np.where(y_raw == 1, 1, np.where(y_raw == 0, 0, -1))
    n = X.shape[0]
    out = dict(X=X, y=y, src=src, dst=dst, feature_names=np.array([f"f{j}" for j in range(X.shape[1])]))
    if ts is not None:
        first = np.full(n, np.inf)
        np.minimum.at(first, src, ts)
        np.minimum.at(first, dst, ts)
        miss = ~np.isfinite(first)
        first[miss] = np.median(first[~miss])
        out["time"] = first
        print(f"node time: earliest edge timestamp; {miss.sum():,} nodes without edges set to the median")
    dest = os.path.join(os.path.dirname(os.path.abspath(path)), "dgraphfin_graphleak.npz")
    np.savez_compressed(dest, **out)
    lab = y >= 0
    print(f"nodes {n:,}, edges {len(src):,}, features {X.shape[1]}, labelled {lab.sum():,}, "
          f"fraud share {y[lab].mean():.2%}")
    print("saved", dest)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
