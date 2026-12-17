"""Elliptic++ wallets under the dataset authors' own protocol, and what shared transactions add to it.

Reproduces the split in git-disl/EllipticPlusPlus, 'Actors Dataset/Elliptic++_Actors_Classification.ipynb':
  wallets_features_classes_combined.csv -> drop 'Time step' -> drop_duplicates -> drop class 3 ->
  train_test_split(test_size=0.30, random_state=15, shuffle=False)   (last 30% of rows = test)
  RandomForestClassifier(n_estimators=50); precision/recall/F1 on the illicit class.

Then, on the same test wallets:
  official     training set as in the notebook
  no-overlap   minus every training wallet that shares a transaction with a test wallet
  control      minus the same number of training wallets, same labels, chosen at random
Reports F1 (illicit), AUPRC, and how often test illicit transactions are also touched by
illicit training wallets. Repeated over --seeds random-forest seeds.

Usage: python3 benchmarks/official_split_overlap.py "<Elliptic++ Dataset folder>" --seeds 10
"""
import argparse, json, os, time
import numpy as np, pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, precision_recall_fscore_support
from sklearn.model_selection import train_test_split

def ci(v):
    v = np.asarray(v, float); m = float(v.mean())
    if len(v) < 2: return [m, m, m]
    h = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)); return [m, m - h, m + h]
f0 = lambda v: "{:.3f} [{:.3f}, {:.3f}]".format(*ci(v))
f1s = lambda v: "{:+.3f} [{:+.3f}, {:+.3f}]".format(*ci(v))

def main():
    p = argparse.ArgumentParser(); p.add_argument("folder"); p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--out", default="runs/official_split_overlap.json"); a = p.parse_args()
    F = lambda n: os.path.join(a.folder, n); t0 = time.time()
    comb = pd.read_csv(F("wallets_features_classes_combined.csv"))
    # time step of each address in file order (first occurrence), for describing the split
    tfirst = comb.groupby("address")["Time step"].min()
    d = comb.drop(columns=["Time step"]).drop_duplicates()
    keep_addr = d.loc[d["class"] != 3, "address"]
    d = d.loc[d["address"].isin(keep_addr)]
    y = d["class"].apply(lambda x: 0 if x == 2 else 1)
    Xtr, Xte, ytr, yte = train_test_split(d, y, test_size=0.30, random_state=15, shuffle=False)
    a_tr, a_te = Xtr["address"].values, Xte["address"].values
    cols = [c for c in d.columns if c not in ("address", "class")]
    print(f"rows after notebook preprocessing {len(d):,} (unique addresses {d.address.nunique():,})")
    print(f"train {len(Xtr):,} (illicit {int(ytr.sum()):,})   test {len(Xte):,} (illicit {int(yte.sum()):,})")
    both = len(set(a_tr) & set(a_te))
    print(f"addresses with rows in both train and test: {both:,}")
    ttr, tte = tfirst.reindex(a_tr), tfirst.reindex(a_te)
    print(f"first time step  train: median {ttr.median():.0f} [{ttr.min():.0f}-{ttr.max():.0f}]   "
          f"test: median {tte.median():.0f} [{tte.min():.0f}-{tte.max():.0f}]")
    at = pd.read_csv(F("AddrTx_edgelist.csv")); ta = pd.read_csv(F("TxAddr_edgelist.csv"))
    ev = pd.concat([pd.DataFrame({"addr": at.iloc[:, 0], "tx": at.iloc[:, 1]}),
                    pd.DataFrame({"addr": ta.iloc[:, 1], "tx": ta.iloc[:, 0]})]).drop_duplicates()
    te_set = set(a_te); ttx = set(ev.tx[ev.addr.isin(te_set)])
    touch = set(ev.addr[ev.tx.isin(ttx)]) - te_set
    ov = np.isin(a_tr, list(touch))
    ill_te_tx = set(ev.tx[ev.addr.isin(set(a_te[yte.values == 1]))])
    ill_tr_tx = set(ev.tx[ev.addr.isin(set(a_tr[ytr.values == 1]))])
    share = len(ill_te_tx & ill_tr_tx) / max(1, len(ill_te_tx))
    print(f"training wallets sharing a transaction with a test wallet: {int(ov.sum()):,} "
          f"({ov.mean():.1%}; illicit among them {int(ytr.values[ov].sum()):,})")
    print(f"test illicit transactions also touched by an illicit training wallet: {share:.3f}")
    Xtr_v, Xte_v = Xtr[cols].values, Xte[cols].values; ytr_v, yte_v = ytr.values, yte.values
    res = {k: {"f1": [], "p": [], "r": [], "auprc": []} for k in ("official", "no_overlap", "control")}
    for s in range(a.seeds):
        rng = np.random.default_rng(s)
        ctrl = np.ones(len(a_tr), bool)
        for lab in (0, 1):
            idx = np.where(ytr_v == lab)[0]; k = int((ytr_v[ov] == lab).sum())
            ctrl[rng.choice(idx, min(k, len(idx)), replace=False)] = False
        for k, m in (("official", np.ones(len(a_tr), bool)), ("no_overlap", ~ov), ("control", ctrl)):
            clf = RandomForestClassifier(n_estimators=50, random_state=s, n_jobs=-1).fit(Xtr_v[m], ytr_v[m])
            pr = clf.predict(Xte_v); sc = clf.predict_proba(Xte_v)[:, 1]
            pp, rr, ff, _ = precision_recall_fscore_support(yte_v, pr, zero_division=0)
            res[k]["p"].append(pp[1]); res[k]["r"].append(rr[1]); res[k]["f1"].append(ff[1])
            res[k]["auprc"].append(average_precision_score(yte_v, sc))
        print(f"  seed {s} done")
    print("\nIllicit-class results on the official test set (mean [95% CI] over seeds):")
    for k in res:
        r = res[k]; print(f"  {k:10s} P {np.mean(r['p']):.3f}  R {np.mean(r['r']):.3f}  F1 {f0(r['f1'])}  AUPRC {f0(r['auprc'])}")
    for met in ("f1", "auprc"):
        print(f"  {met}: shared-transaction leakage (official - no-overlap) {f1s(np.array(res['official'][met]) - np.array(res['no_overlap'][met]))}"
              f"   control cost (official - control) {f1s(np.array(res['official'][met]) - np.array(res['control'][met]))}")
    R = dict(addresses_in_both=both, n_train=len(Xtr), n_test=len(Xte), test_illicit=int(yte.sum()), overlap_train_wallets=int(ov.sum()),
             shared_illicit_tx=share, time_train=[float(ttr.median()), float(ttr.min()), float(ttr.max())],
             time_test=[float(tte.median()), float(tte.min()), float(tte.max())],
             results={k: {m: ci(v) for m, v in r.items()} for k, r in res.items()}, seconds=round(time.time() - t0, 1))
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True); json.dump(R, open(a.out, "w"), indent=1)
    print(f"saved {a.out} ({R['seconds']}s)")

if __name__ == "__main__":
    main()
