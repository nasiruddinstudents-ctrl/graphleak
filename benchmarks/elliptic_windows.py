"""Elliptic / Elliptic++: separate optimistic random-split evaluation from genuine drift.

Compares, on the SAME test windows:
  random   : models trained on a random 40% of labelled nodes from all time steps
  temporal : models trained on steps 1-29 only (validation 30-34)
Test windows: steps 35-42 (before the dark-market shutdown) and 43-49 (after).
If random-trained models beat temporal-trained ones on the same window, the random split lets
information from the test period (same-era nodes) into training: optimistic evaluation. Drift shows
up as the drop from window 35-42 to window 43-49 for temporal-trained models.

Run on the Mac:
  python3 benchmarks/elliptic_windows.py "<Elliptic++ Dataset folder>" --seeds 10 --out runs/elliptic_windows.csv
"""
import argparse, json
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score
from graphleak import load
from graphleak.checks import _fit_predict, _ms, _paired


def main(folder, seeds, out, extra):
    d = load(folder, extra=extra)
    t, y = d.time, d.y
    lab = np.where(y >= 0)[0]
    cross = int((t[d.src] != t[d.dst]).sum())
    NB = d.neighbour_mean()
    F = {"RF": d.X, "RF-Graph": np.hstack([d.X, NB])}
    win = {"35-42": lab[(t[lab] >= 35) & (t[lab] <= 42)], "43-49": lab[(t[lab] >= 43)]}
    tr_temp = lab[t[lab] <= 29]
    pool_rand = lab                                   # random split draws training nodes from all steps
    info = {"labelled": int(len(lab)), "edges_crossing_time_steps": cross,
            "prevalence_train_1_29": round(float(y[tr_temp].mean()), 4),
            **{f"prevalence_test_{k}": round(float(y[v].mean()), 4) for k, v in win.items()},
            **{f"test_nodes_{k}": int(len(v)) for k, v in win.items()}}
    print(json.dumps(info, indent=1))
    rows = []
    for s in range(seeds):
        rng = np.random.default_rng(s)
        for wname, te in win.items():
            # random training set: 40% of labelled nodes outside this test window's evaluated nodes
            cand = np.setdiff1d(pool_rand, te)
            tr_rand = rng.choice(cand, size=min(len(tr_temp), len(cand)), replace=False)
            for mname, M in F.items():
                for split, tr in (("temporal", tr_temp), ("random", tr_rand)):
                    p = _fit_predict(M, y, tr, te, "rf", s)[0]
                    rows.append(dict(seed=s, window=wname, model=mname, train=split,
                                     auprc=average_precision_score(y[te], p)))
        print(f"seed {s} done", flush=True)
    df = pd.DataFrame(rows); df.to_csv(out, index=False)
    print("\nMean test AUPRC (95% CI over seeds), same test window, training set differs:")
    for (w, m), g in df.groupby(["window", "model"]):
        r = g[g.train == "random"].sort_values("seed").auprc.values
        q = g[g.train == "temporal"].sort_values("seed").auprc.values
        pr, pq, gap = _ms(r), _ms(q), _paired(r, q)
        print(f"  window {w:5s} {m:8s} random-trained {pr['mean']:.3f} {pr['ci95']}  "
              f"temporal-trained {pq['mean']:.3f} {pq['ci95']}  gap {gap['mean']:+.3f} {gap['ci95']}")
    print("\nDrift for temporal-trained models (window 35-42 minus 43-49):")
    for m, g in df[df.train == "temporal"].groupby("model"):
        a = g[g.window == "35-42"].sort_values("seed").auprc.values
        b = g[g.window == "43-49"].sort_values("seed").auprc.values
        print(f"  {m:8s} {np.mean(a):.3f} -> {np.mean(b):.3f}  drop {np.mean(a)-np.mean(b):+.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder"); ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--out", default="runs/elliptic_windows.csv"); ap.add_argument("--extra", action="store_true")
    a = ap.parse_args()
    main(a.folder, a.seeds, a.out, a.extra)
