"""Simulation study of graphleak's detection rates (false positives on clean data, true positives on
planted problems), across graph size, prevalence and effect strength.

Run:  python3 benchmarks/simulation.py --reps 8 --out benchmarks/simulation_results.csv
"""
import argparse, itertools, time
import numpy as np, pandas as pd
from graphleak import GraphData, run_all


def base(n, prev, rng, d=8):
    y = (rng.random(n) < prev).astype(int)
    X = rng.normal(size=(n, d)).astype(np.float32)
    X[:, 0] += 0.6 * y                                  # weak genuine signal
    src = rng.integers(0, n, 6 * n); dst = rng.integers(0, n, 6 * n)
    f = np.where(y == 1)[0]
    if len(f):
        src = np.concatenate([src, rng.choice(f, 2 * len(f))]); dst = np.concatenate([dst, rng.choice(f, 2 * len(f))])
    return X, y, src, dst


def scenario(kind, n, prev, strength, rng):
    """Returns GraphData and the check that should (or should not) fire."""
    X, y, src, dst = base(n, prev, rng)
    time = group = None
    if kind == "proxy":                      # one feature built from the label, noise sd = strength
        X[:, 3] = y + rng.normal(scale=strength, size=n)
    elif kind == "redundant_signal":         # strong genuine signal spread over 4 correlated features
        z = 1.5 * y + rng.normal(size=n)
        for j in range(3, 7):
            X[:, j] = z + rng.normal(scale=0.5, size=n)
    elif kind == "duplicates":               # records copied k times, no other signal
        k = int(strength); m = n // k
        X = np.repeat(rng.normal(size=(m, X.shape[1])).astype(np.float32), k, axis=0); y = np.repeat(y[:m], k)
        n = len(y); src, dst = src % n, dst % n
    elif kind == "temporal":                 # feature-label relation reverses after the midpoint, size = strength
        time = np.sort(rng.integers(0, 50, n))
        w = np.where(time < 25, strength, -strength)
        X[:, 1] = w * y + rng.normal(size=n)
    elif kind == "stationary":               # time given but nothing changes (negative control)
        time = np.sort(rng.integers(0, 50, n))
    elif kind == "entity":                   # label set by entity, entity fingerprint in features
        g = max(n // int(strength), 2)
        group = rng.integers(0, g, n)
        ef = rng.random(g) < prev
        y = ef[group].astype(int)
        emb = rng.normal(size=(g, 4))
        X[:, 4:8] = emb[group] + rng.normal(scale=0.1, size=(n, 4))
    elif kind == "random_groups":            # groups given but unrelated to labels (negative control)
        group = rng.integers(0, max(n // 10, 2), n)
    return GraphData(X, y, src, dst, time=time, group=group)


DESIGN = [
    # kind, check, should_flag, strengths
    ("clean", "label_proxy", False, [0]),
    ("redundant_signal", "label_proxy_unique", False, [0]),
    ("proxy", "label_proxy", True, [0.15, 0.3, 0.5, 1.0]),
    ("clean", "duplicates", False, [0]),
    ("duplicates", "duplicates", True, [2, 4]),
    ("stationary", "temporal", False, [0]),
    ("temporal", "temporal", True, [0.5, 1.0, 1.5]),
    ("random_groups", "entity_overlap", False, [0]),
    ("entity", "entity_overlap", True, [5, 10]),
    ("clean", "test_selection", False, [0]),
]


def main(reps, out, sizes, prevs):
    rows = []
    t0 = time.time()
    for (kind, check, should, strengths), n, prev in itertools.product(DESIGN, sizes, prevs):
        for st in strengths:
            for r in range(reps):
                rng = np.random.default_rng(10_000 * r + int(1000 * prev) + n)
                d = scenario(kind, n, prev, st, rng)
                if (d.y == 1).sum() < 10:
                    continue
                run_check = "label_proxy" if check.startswith("label_proxy") else check
                a = run_all(d, seeds=(0, 1, 2), log=lambda s: None, only=[run_check])
                res = a["results"][0]
                flagged = res["status"] == "FLAG"
                if check == "label_proxy_unique":       # success = no feature called unique
                    flagged = bool(res["metrics"].get("unique_features"))
                rows.append(dict(scenario=kind, check=check, should_flag=should, strength=st, n=n, prevalence=prev,
                                 rep=r, flagged=flagged))
        print(f"{kind:17s} {check:19s} done ({time.time()-t0:.0f}s)", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    summ = (df.groupby(["check", "scenario", "should_flag", "strength", "n", "prevalence"])["flagged"]
              .agg(["mean", "count"]).reset_index().rename(columns={"mean": "flag_rate", "count": "reps"}))
    summ.to_csv(out.replace(".csv", "_summary.csv"), index=False)
    print(summ.to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=8)
    ap.add_argument("--out", default="benchmarks/simulation_results.csv")
    ap.add_argument("--sizes", default="1500,4000")
    ap.add_argument("--prevs", default="0.05,0.15")
    a = ap.parse_args()
    main(a.reps, a.out, [int(x) for x in a.sizes.split(",")], [float(x) for x in a.prevs.split(",")])
