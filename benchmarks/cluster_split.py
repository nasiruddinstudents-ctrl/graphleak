"""Elliptic++ wallets: random vs temporal vs cluster-held-out evaluation.

A cluster is a set of labelled wallets connected through shared transactions (wallet labels can
only pass between wallets through a shared transaction). If very large transactions join most wallets
into one giant cluster, transactions touching more than d labelled wallets are ignored when forming
clusters, for the smallest-d-free setting in --hub-thresholds that leaves no cluster above
--max-cluster-share of wallets. Afterwards, any training wallet that still shares ANY transaction with
a test wallet is removed, so train and test share no transaction at all (count reported).

All three designs use labelled wallets first appearing in steps 1..--max-step (default 42, before the
dark-market shutdown), released wallet features at first appearance without the three lifetime features,
a 30% test share, training sets subsampled to the same size, and random forests with fixed settings
(no tuning). Ten seeds by default.

  random     stratified random 70/30 split of wallets
  temporal   latest 30% of wallets by first time step as test, earlier wallets as training
  cluster    whole clusters assigned to test until 30% of wallets, residual sharers removed from training
  cluster_test_any_train  same cluster test sets, training drawn from all other wallets (only hub
             transactions above the threshold can then link train and test) - separates new-cluster
             generalisation from the composition of the restricted training pool

Usage: python3 benchmarks/cluster_split.py "<Elliptic++ Dataset folder>" --seeds 10
"""
import argparse, json, os, time
import numpy as np, pandas as pd, scipy.sparse as sp
from scipy import stats
from scipy.sparse.csgraph import connected_components
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, precision_recall_fscore_support
from sklearn.model_selection import train_test_split

FUTURE = ["last_block_appeared_in", "total_txs", "num_timesteps_appeared_in"]

def ci(v):
    v = np.asarray(v, float); m = float(v.mean())
    if len(v) < 2: return [m, m, m]
    h = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)); return [m, m - h, m + h]
f0 = lambda v: "{:.3f} [{:.3f}, {:.3f}]".format(*ci(v))
f1 = lambda v: "{:+.3f} [{:+.3f}, {:+.3f}]".format(*ci(v))

def clusters(widx, ev, nW, hub):
    deg = ev.groupby("tx")["w"].nunique()
    keep_tx = deg.index if hub is None else deg.index[deg <= hub]
    e = ev[ev.tx.isin(keep_tx)]
    tcode = {t: i for i, t in enumerate(pd.unique(e.tx))}
    rows = e.w.values; cols = nW + e.tx.map(tcode).values
    n = nW + len(tcode)
    A = sp.coo_matrix((np.ones(len(e)), (rows, cols)), shape=(n, n))
    _, lab = connected_components(A, directed=False)
    return lab[:nW], len(keep_tx), len(deg)

def main():
    p = argparse.ArgumentParser(); p.add_argument("folder"); p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--max-step", type=int, default=42); p.add_argument("--test-share", type=float, default=0.30)
    p.add_argument("--max-cluster-share", type=float, default=0.10)
    p.add_argument("--hub-thresholds", default="none,1000,200,50,20,10,5")
    p.add_argument("--out", default="runs/cluster_split.json"); a = p.parse_args()
    F = lambda n: os.path.join(a.folder, n); t0 = time.time(); R = {"settings": vars(a)}
    wf = pd.read_csv(F("wallets_features.csv"))
    wf = wf.sort_values("Time step", kind="stable").drop_duplicates("address", keep="first")
    wc = pd.read_csv(F("wallets_classes.csv")); cl = wc["class"].astype(str).str.strip().str.lower()
    lab = dict(zip(wc.address, np.where(cl.isin(["1", "illicit"]), 1, np.where(cl.isin(["2", "licit"]), 0, -1))))
    wf["y"] = wf.address.map(lab).fillna(-1).astype(int)
    w = wf[(wf.y >= 0) & (wf["Time step"] <= a.max_step)].reset_index(drop=True)
    feats = [c for c in wf.columns if c not in ("address", "Time step", "y") + tuple(FUTURE)]
    X = w[feats].fillna(0).astype(np.float32).values; y = w.y.values; t = w["Time step"].astype(int).values
    nW = len(w); aidx = {ad: i for i, ad in enumerate(w.address)}
    at = pd.read_csv(F("AddrTx_edgelist.csv")); ta = pd.read_csv(F("TxAddr_edgelist.csv"))
    ev = pd.concat([pd.DataFrame({"a": at.iloc[:, 0], "tx": at.iloc[:, 1]}),
                    pd.DataFrame({"a": ta.iloc[:, 1], "tx": ta.iloc[:, 0]})]).drop_duplicates()
    ev["w"] = ev.a.map(aidx); ev = ev.dropna(subset=["w"]); ev["w"] = ev.w.astype(int)
    print(f"labelled wallets in steps 1-{a.max_step}: {nW:,} (illicit {int(y.sum()):,}, {y.mean():.3f}); wallet-tx links {len(ev):,}")

    # clusters
    chosen = None
    for h in a.hub_thresholds.split(","):
        hub = None if h == "none" else int(h)
        cl_, ntx, ntx_all = clusters(None, ev, nW, hub)
        sizes = np.bincount(cl_); share = sizes.max() / nW
        print(f"  hub threshold {h:>5}: transactions kept {ntx:,}/{ntx_all:,}; clusters {np.count_nonzero(sizes):,}; "
              f"largest {sizes.max():,} wallets ({share:.1%}); median size {int(np.median(sizes[sizes>0]))}")
        R.setdefault("cluster_search", []).append(dict(hub=h, tx_kept=int(ntx), clusters=int(np.count_nonzero(sizes)),
                                                       largest=int(sizes.max()), largest_share=float(share)))
        if share <= a.max_cluster_share: chosen = (h, cl_); break
    if chosen is None:
        print("No hub threshold gives clusters below the limit; a clean cluster-held-out split is not feasible here.")
        R["feasible"] = False; json.dump(R, open(a.out, "w"), indent=1); return
    h, cl_ = chosen; R["feasible"] = True; R["hub_used"] = h
    sizes = np.bincount(cl_)
    q = np.percentile(sizes[cl_], [50, 90, 99]); print(f"using hub threshold {h}; cluster size seen by a wallet: median {q[0]:.0f}, 90th {q[1]:.0f}, 99th {q[2]:.0f}")
    w_tx = ev.groupby("w")["tx"].apply(set)

    res = {k: {"auprc": [], "f1": [], "prev": [], "lift": [], "shared_illicit_tx": []} for k in ("random", "temporal", "cluster", "cluster_test_any_train")}
    removed = []; ntr = []
    members = pd.Series(np.arange(nW)).groupby(cl_).apply(list)
    order = np.argsort(t, kind="stable"); ncut = int(round(nW * (1 - a.test_share)))
    for s in range(a.seeds):
        rng = np.random.default_rng(s)
        tr_r, te_r = train_test_split(np.arange(nW), test_size=a.test_share, stratify=y, random_state=s)
        tr_t, te_t = order[:ncut], order[ncut:]
        g = rng.permutation(np.unique(cl_)); te_c = []; cnt = 0
        for gi in g:
            if cnt >= a.test_share * nW: break
            te_c += members[gi]; cnt += len(members[gi])
        te_c = np.array(te_c); te_set = set(te_c)
        tr_c = np.array([i for i in range(nW) if i not in te_set])
        te_tx = set().union(*[w_tx.get(i, set()) for i in te_c])
        share_mask = np.array([bool(w_tx.get(i, set()) & te_tx) for i in tr_c])
        tr_c_all = tr_c.copy()
        removed.append(int(share_mask.sum())); tr_c = tr_c[~share_mask]
        n = min(len(tr_r), len(tr_t), len(tr_c)); ntr.append(n)
        for k, tr, te in (("random", tr_r, te_r), ("temporal", tr_t, te_t), ("cluster", tr_c, te_c), ("cluster_test_any_train", tr_c_all, te_c)):
            tr = rng.choice(tr, n, replace=False)
            m = RandomForestClassifier(100, min_samples_leaf=2, n_jobs=-1, random_state=s).fit(X[tr], y[tr])
            sc = m.predict_proba(X[te])[:, 1]; pr = (sc >= 0.5).astype(int)
            ap = average_precision_score(y[te], sc); prev = y[te].mean()
            res[k]["auprc"].append(ap); res[k]["prev"].append(prev); res[k]["lift"].append(ap / prev)
            res[k]["f1"].append(precision_recall_fscore_support(y[te], pr, zero_division=0)[2][1])
            itr = set().union(*[w_tx.get(i, set()) for i in tr[y[tr] == 1]]); ite = set().union(*[w_tx.get(i, set()) for i in te[y[te] == 1]])
            res[k]["shared_illicit_tx"].append(len(itr & ite) / max(1, len(ite)))
        print(f"  seed {s} done")
    print(f"\ntraining size per design {min(ntr):,}; residual sharing wallets removed from cluster training: median {int(np.median(removed)):,}")
    print("Test results (mean [95% interval over seeds]); AUPRC depends on prevalence, so lift = AUPRC / prevalence is also shown")
    for k, r in res.items():
        print(f"  {k:22s} AUPRC {f0(r['auprc'])}  prevalence {np.mean(r['prev']):.3f}  lift {f0(r['lift'])}  F1 {f0(r['f1'])}  "
              f"illicit test tx also touched by illicit training wallets {np.mean(r['shared_illicit_tx']):.3f}")
    for a_, b_ in (("random", "cluster"), ("random", "cluster_test_any_train"), ("cluster_test_any_train", "cluster"), ("random", "temporal")):
        print(f"  {a_} minus {b_}: AUPRC {f1(np.array(res[a_]['auprc']) - np.array(res[b_]['auprc']))}   "
              f"lift {f1(np.array(res[a_]['lift']) - np.array(res[b_]['lift']))}")
    R["results"] = {k: {m: ci(v) for m, v in r.items()} for k, r in res.items()}
    R["n_train"] = int(min(ntr)); R["removed_residual"] = removed; R["seconds"] = round(time.time() - t0, 1)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True); json.dump(R, open(a.out, "w"), indent=1, default=str)
    print(f"saved {a.out} ({R['seconds']}s)")

if __name__ == "__main__":
    main()
