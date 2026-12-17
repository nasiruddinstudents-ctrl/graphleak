"""Synthetic graphs with one planted leak each (or none)."""
import numpy as np
from graphleak import GraphData


def make(kind="clean", n=3000, d=8, prev=0.1, seed=0):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < prev).astype(int)
    X = rng.normal(size=(n, d)).astype(np.float32)
    X[:, 0] += 0.6 * y                       # a weak genuine signal
    # homophilous-ish edges: random plus some fraud-fraud links
    src = rng.integers(0, n, 6 * n); dst = rng.integers(0, n, 6 * n)
    f = np.where(y == 1)[0]
    src = np.concatenate([src, rng.choice(f, 2 * len(f))]); dst = np.concatenate([dst, rng.choice(f, 2 * len(f))])
    time = group = None
    if kind == "label_proxy":
        X[:, 3] = y + rng.normal(scale=0.15, size=n)          # feature built from the label
    elif kind == "duplicates":
        # each record appears 4 times: identical features, same label, features carry no real signal,
        # so a model can only score well by memorising copies seen in training
        base = n // 4
        X = np.repeat(rng.normal(size=(base, d)).astype(np.float32), 4, axis=0)
        y = np.repeat(y[:base], 4)
        n = len(y); src, dst = src % n, dst % n
    elif kind == "temporal":
        time = np.sort(rng.integers(0, 50, n))
        # the feature-label relation reverses over time: random split mixes the regimes
        w = np.where(time < 25, 1.5, -1.5)
        X[:, 1] = w * y + rng.normal(size=n)
    elif kind == "entity":
        group = rng.integers(0, n // 10, n)                    # ~10 nodes per entity
        ent_fraud = rng.random(n // 10) < prev
        y = ent_fraud[group].astype(int)                       # label set by entity
        emb = rng.normal(size=(n // 10, 4))
        X[:, 4:8] = emb[group] + rng.normal(scale=0.1, size=(n, 4))   # entity fingerprint
        X[:, 0] = rng.normal(size=n) + 0.3 * y
    return GraphData(X, y, src, dst, time=time, group=group, name=f"synthetic-{kind}")
