"""Elliptic++ wallets: separate transaction-overlap leakage from era (drift).

For a fixed test window, the SAME test wallets are scored by random forests trained on
three training sets of equal size (released wallet features without the three lifetime ones):
  random      any other labelled wallet up to the end of the window (what a random split does)
  no-overlap  as random, minus every wallet that shares a transaction with a test wallet
  temporal    only wallets that first appear before the window (train on the past)
random - no-overlap = what shared transactions leak (wallet labels are defined by them)
no-overlap - temporal = what same-era training adds (drift)

Usage: python3 benchmarks/wallet_overlap.py "<Elliptic++ Dataset folder>" --seeds 10 --out runs/wallet_overlap.json
"""
import argparse, json, os, time
import numpy as np, pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score as ap

FUTURE = ["last_block_appeared_in", "total_txs", "num_timesteps_appeared_in"]

def ci(v):
    v = np.asarray(v, float); m = float(v.mean())
    if len(v) < 2: return [m, m, m]
    h = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)); return [m, m - h, m + h]
f0 = lambda v: "{:.3f} [{:.3f}, {:.3f}]".format(*ci(v))
f1 = lambda v: "{:+.3f} [{:+.3f}, {:+.3f}]".format(*ci(v))

def main():
    p = argparse.ArgumentParser(); p.add_argument("folder"); p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--cap", type=int, default=100000); p.add_argument("--out", default="runs/wallet_overlap.json")
    p.add_argument("--windows", default="35-42,43-49"); p.add_argument("--test-frac", type=float, default=0.5)
    a = p.parse_args(); F = lambda n: os.path.join(a.folder, n); t0 = time.time()
    wf = pd.read_csv(F("wallets_features.csv"))
    wf = wf.sort_values("Time step", kind="stable").drop_duplicates("address", keep="first")
    wc = pd.read_csv(F("wallets_classes.csv")); cl = wc["class"].astype(str).str.strip().str.lower()
    lab = dict(zip(wc.address, np.where(cl.isin(["1", "illicit"]), 1, np.where(cl.isin(["2", "licit"]), 0, -1))))
    wf["y"] = wf.address.map(lab).fillna(-1).astype(int); w = wf[wf.y >= 0].set_index("address")
    feats = [c for c in wf.columns if c not in ("address", "Time step", "y") + tuple(FUTURE)]
    X = w[feats].fillna(0).astype(np.float32); y = w.y; t = w["Time step"].astype(int)
    at = pd.read_csv(F("AddrTx_edgelist.csv")); ta = pd.read_csv(F("TxAddr_edgelist.csv"))
    ev = pd.concat([pd.DataFrame({"addr": at.iloc[:, 0], "tx": at.iloc[:, 1]}),
                    pd.DataFrame({"addr": ta.iloc[:, 1], "tx": ta.iloc[:, 0]})])
    ev = ev[ev.addr.isin(w.index)].drop_duplicates()
    print(f"labelled wallets {len(w):,}  illicit {int(y.sum()):,}  features {len(feats)}  wallet-tx links {len(ev):,}")
    R = {"settings": vars(a), "features": feats}
    for win in a.windows.split(","):
        lo, hi = map(int, win.split("-")); key = f"window_{lo}_{hi}"
        res = {k: [] for k in ("random", "no_overlap", "temporal", "control")}; illf = {k: [] for k in res}; share = {k: [] for k in res}; ns = []
        for s in range(a.seeds):
            rng = np.random.default_rng(s)
            inwin = w.index[(t >= lo) & (t <= hi)].values
            test = rng.choice(inwin, int(len(inwin) * a.test_frac), replace=False); ts = set(test)
            pool = w.index[(t <= hi) & ~w.index.isin(ts)]
            ttx = ev.tx[ev.addr.isin(ts)].unique()
            touch = set(ev.addr[ev.tx.isin(ttx)].unique())
            rem = pool[pool.isin(touch)]
            # control: remove the same number of wallets, with the same labels, chosen at random
            keep = []
            for lab_ in (0, 1):
                pl_l = pool[(y.loc[pool] == lab_).values]; k_ = int((y.loc[rem] == lab_).sum())
                drop = rng.choice(pl_l.values, min(k_, len(pl_l)), replace=False)
                keep.append(pl_l[~pl_l.isin(set(drop))])
            pools = {"random": pool, "no_overlap": pool[~pool.isin(touch)],
                     "temporal": w.index[t < lo], "control": keep[0].append(keep[1])}
            n = min(a.cap, *(len(v) for v in pools.values())); ns.append(n)
            ill_tx_test = set(ev.tx[ev.addr.isin(set(test[y.loc[test].values == 1]))])
            # every training set gets the same illicit share (that of the random pool)
            q = float(y.loc[pool].mean()); n1 = int(round(n * q))
            for k, pl in pools.items():
                p1 = pl[(y.loc[pl] == 1).values]; p0 = pl[(y.loc[pl] == 0).values]
                if len(p1) >= n1 and len(p0) >= n - n1:
                    tr = np.concatenate([rng.choice(p1.values, n1, replace=False), rng.choice(p0.values, n - n1, replace=False)])
                else:
                    tr = rng.choice(pl.values, n, replace=False)
                illf[k].append(float(y.loc[tr].mean()))
                m = RandomForestClassifier(100, min_samples_leaf=2, n_jobs=-1, random_state=s).fit(X.loc[tr], y.loc[tr])
                res[k].append(ap(y.loc[test], m.predict_proba(X.loc[test])[:, 1]))
                trill = set(tr[y.loc[tr].values == 1])
                share[k].append(len(set(ev.tx[ev.addr.isin(trill)]) & ill_tx_test) / max(1, len(ill_tx_test)))
            print(f"  {key} seed {s} done")
        r, no, tp, co = (np.array(res[k]) for k in ("random", "no_overlap", "temporal", "control"))
        base = float(y.loc[w.index[(t >= lo) & (t <= hi)]].mean())
        print(f"\n{key}: test wallets ~{int(len(inwin)*a.test_frac):,}, base rate {base:.3f}, training size {min(ns):,}")
        print(f"  AUPRC  random {f0(r)}   no-overlap {f0(no)}   temporal {f0(tp)}   control {f0(co)}")
        print(f"  illicit share in training: " + ", ".join(f"{k} {np.mean(v):.3f}" for k, v in illf.items()))
        print(f"  control: removing the same number of random wallets (same labels) costs {f1(r - co)}")
        print(f"  overlap leakage (random - no-overlap)  {f1(r - no)}")
        print(f"  era / drift (no-overlap - temporal)    {f1(no - tp)}")
        print(f"  illicit test transactions also touched by an illicit training wallet: "
              f"random {np.mean(share['random']):.3f}, no-overlap {np.mean(share['no_overlap']):.3f}, temporal {np.mean(share['temporal']):.3f}\n")
        R[key] = dict(base_rate=base, n_train=int(min(ns)), random=ci(r), no_overlap=ci(no), temporal=ci(tp),
                      overlap_leakage=ci(r - no), era=ci(no - tp), control=ci(co), control_cost=ci(r - co),
                      illicit_share={k: float(np.mean(v)) for k, v in illf.items()},
                      shared_illicit_tx={k: float(np.mean(v)) for k, v in share.items()})
    R["seconds"] = round(time.time() - t0, 1); os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(R, open(a.out, "w"), indent=1); print(f"saved {a.out} ({R['seconds']}s)")

if __name__ == "__main__":
    main()
