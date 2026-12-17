"""Elliptic++ wallets, official protocol: balance diagnostics, a stratum-matched control, and a
test-subgroup ablation that leaves the training set untouched.

1. Label semantics: counts of labelled wallets by the labels of the transactions they touch
   (illicit only / licit only / both / unknown only / none), and of unknown (class 3) wallets.
2. Balance: first time step, transaction degree and the 52 released features, for
   full training set, the removed (sharing) wallets, no-overlap set, random control, matched control.
   Standardised mean differences (SMD) against the full training set.
3. Matched control: from each stratum (label x first time step x degree bin), remove at random
   as many wallets as the overlap removal takes from that stratum. Kept sets then match the
   no-overlap set on label, time and degree, but still contain sharing wallets.
4. Test-subgroup ablation: the official model (full training set) and the no-overlap model are
   evaluated separately on test wallets that share a transaction with a training wallet
   ('exposed') and those that do not ('unexposed').

Usage: python3 benchmarks/wallet_balance.py "<Elliptic++ Dataset folder>" --seeds 10
"""
import argparse, json, os, time
import numpy as np, pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, precision_recall_fscore_support
from sklearn.model_selection import train_test_split

def ci(v):
    v = np.asarray(v, float); m = float(np.nanmean(v))
    if len(v) < 2: return [m, m, m]
    h = stats.t.ppf(0.975, len(v) - 1) * np.nanstd(v, ddof=1) / np.sqrt(len(v)); return [m, m - h, m + h]
f0 = lambda v: "{:.3f} [{:.3f}, {:.3f}]".format(*ci(v))

def smd(a, b):
    sa, sb = a.std(), b.std(); s = np.sqrt((sa ** 2 + sb ** 2) / 2)
    return 0.0 if s == 0 or np.isnan(s) else float((a.mean() - b.mean()) / s)

def dbin(d):
    return np.select([d <= 1, d <= 2, d <= 4, d <= 9], [0, 1, 2, 3], 4)

def main():
    p = argparse.ArgumentParser(); p.add_argument("folder"); p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--out", default="runs/wallet_balance.json"); a = p.parse_args()
    F = lambda n: os.path.join(a.folder, n); t0 = time.time(); R = {}
    comb = pd.read_csv(F("wallets_features_classes_combined.csv"))
    tfirst = comb.groupby("address")["Time step"].min()
    allcls = comb.drop_duplicates("address").set_index("address")["class"]
    d = comb.drop(columns=["Time step"]).drop_duplicates()
    d = d.loc[d["address"].isin(d.loc[d["class"] != 3, "address"])]
    y = d["class"].apply(lambda x: 0 if x == 2 else 1)
    Xtr, Xte, ytr, yte = train_test_split(d, y, test_size=0.30, random_state=15, shuffle=False)
    a_tr, a_te = Xtr["address"].values, Xte["address"].values
    cols = [c for c in d.columns if c not in ("address", "class")]
    at = pd.read_csv(F("AddrTx_edgelist.csv")); ta = pd.read_csv(F("TxAddr_edgelist.csv"))
    ev = pd.concat([pd.DataFrame({"addr": at.iloc[:, 0], "tx": at.iloc[:, 1], "dir": "input"}),
                    pd.DataFrame({"addr": ta.iloc[:, 1], "tx": ta.iloc[:, 0], "dir": "output"})]).drop_duplicates()
    txc = pd.read_csv(F("txs_classes.csv")); txl = dict(zip(txc.iloc[:, 0], txc.iloc[:, 1].astype(str).str.strip()))
    ev["txlab"] = ev.tx.map(txl).map({"1": "illicit", "2": "licit"}).fillna("unknown")

    # 1. label semantics
    g = ev.groupby("addr")["txlab"].agg(lambda s: set(s))
    def cat(sv):
        if sv is None or (isinstance(sv, float)): return "no transaction links"
        i, l = "illicit" in sv, "licit" in sv
        return "illicit and licit" if i and l else "illicit only" if i else "licit only" if l else "unknown-label transactions only"
    lab_all = allcls.astype(str).map({"1": "illicit wallet", "2": "licit wallet", "3": "unknown wallet"})
    tab = pd.crosstab(lab_all, lab_all.index.map(lambda x: cat(g.get(x))))
    print("\n[1] wallets by their own class (rows) and the labels of transactions they touch (columns):")
    print(tab.to_string()); R["label_semantics"] = tab.to_dict()
    print("edge types: AddrTx = address is an input (sender) of the transaction; TxAddr = address is an output (receiver)")

    # overlap
    te_set = set(a_te); ttx = set(ev.tx[ev.addr.isin(te_set)]); touch = set(ev.addr[ev.tx.isin(ttx)]) - te_set
    ov = np.isin(a_tr, list(touch))
    trtx = set(ev.tx[ev.addr.isin(set(a_tr))]); exposed = np.isin(a_te, list(set(ev.addr[ev.tx.isin(trtx)])))
    deg = ev.groupby("addr")["tx"].nunique()
    ttr = tfirst.reindex(a_tr).values; dtr = deg.reindex(a_tr).fillna(0).values; ytr_v = ytr.values
    Xtr_v, Xte_v, yte_v = Xtr[cols].values.astype(float), Xte[cols].values.astype(float), yte.values
    strata = pd.Series(list(zip(ytr_v, ttr, dbin(dtr))))
    print(f"\ntraining wallets {len(a_tr):,}; sharing a transaction with a test wallet {int(ov.sum()):,} ({ov.mean():.1%})")
    print(f"test wallets {len(a_te):,}; exposed (share a transaction with any training wallet) {int(exposed.sum()):,} ({exposed.mean():.1%})")

    # 2-3. balance and matched control
    def masks(rng):
        ctrl = np.ones(len(a_tr), bool)
        for lab in (0, 1):
            idx = np.where(ytr_v == lab)[0]; k = int((ytr_v[ov] == lab).sum())
            ctrl[rng.choice(idx, min(k, len(idx)), replace=False)] = False
        mctrl = np.ones(len(a_tr), bool)
        for key, idx in strata.groupby(strata).groups.items():
            idx = np.asarray(list(idx)); k = int(ov[idx].sum())
            if k: mctrl[rng.choice(idx, k, replace=False)] = False
        return {"official": np.ones(len(a_tr), bool), "no_overlap": ~ov, "random_control": ctrl, "matched_control": mctrl}
    M0 = masks(np.random.default_rng(0))
    print("\n[2] balance (standardised mean difference against the full training set; |SMD| < 0.1 is usually read as balanced)")
    bal = {}
    full = pd.DataFrame(Xtr_v, columns=cols)
    for k, m in list(M0.items()) + [("removed_sharing_wallets", ov)]:
        sub = full[m]
        smds = [abs(smd(sub[c].values, full[c].values)) for c in cols]
        bal[k] = dict(n=int(m.sum()), illicit_share=float(ytr_v[m].mean()), mean_first_step=float(np.mean(ttr[m])),
                      median_degree=float(np.median(dtr[m])), smd_time=smd(ttr[m], ttr), smd_degree=smd(np.log1p(dtr[m]), np.log1p(dtr)),
                      smd_features_mean=float(np.mean(smds)), smd_features_max=float(np.max(smds)),
                      share_sharing=float(ov[m].mean()))
        b = bal[k]; print(f"  {k:24s} n {b['n']:>7,}  illicit {b['illicit_share']:.3f}  first step {b['mean_first_step']:.1f} (SMD {b['smd_time']:+.2f})  "
                          f"median degree {b['median_degree']:.0f} (SMD log {b['smd_degree']:+.2f})  features |SMD| mean {b['smd_features_mean']:.2f} max {b['smd_features_max']:.2f}  sharing {b['share_sharing']:.2f}")
    R["balance"] = bal

    # 3-4. models
    res = {k: {"auprc": [], "f1": [], "auprc_exposed": [], "auprc_unexposed": []} for k in M0}
    for s in range(a.seeds):
        M = masks(np.random.default_rng(s))
        for k, m in M.items():
            clf = RandomForestClassifier(n_estimators=50, random_state=s, n_jobs=-1).fit(Xtr_v[m], ytr_v[m])
            sc = clf.predict_proba(Xte_v)[:, 1]; pr = clf.predict(Xte_v)
            res[k]["auprc"].append(average_precision_score(yte_v, sc))
            res[k]["f1"].append(precision_recall_fscore_support(yte_v, pr, zero_division=0)[2][1])
            for nm, sel in (("auprc_exposed", exposed), ("auprc_unexposed", ~exposed)):
                res[k][nm].append(average_precision_score(yte_v[sel], sc[sel]) if yte_v[sel].sum() > 0 else np.nan)
        print(f"  seed {s} done")
    print("\n[3] official test set, mean [95% CI] over seeds")
    for k, r in res.items():
        print(f"  {k:16s} F1 {f0(r['f1'])}  AUPRC {f0(r['auprc'])}")
    be, bu = float(yte_v[exposed].mean()), float(yte_v[~exposed].mean()) if (~exposed).any() else float("nan")
    print(f"\n[4] test subgroups: exposed n {int(exposed.sum()):,} (base rate {be:.3f}); unexposed n {int((~exposed).sum()):,} (base rate {bu:.3f})")
    for k in ("official", "no_overlap", "matched_control"):
        r = res[k]; print(f"  {k:16s} AUPRC exposed {f0(r['auprc_exposed'])}   unexposed {f0(r['auprc_unexposed'])}")
    R["results"] = {k: {m: ci(v) for m, v in r.items()} for k, r in res.items()}
    R["subgroups"] = dict(exposed_n=int(exposed.sum()), exposed_base=be, unexposed_n=int((~exposed).sum()), unexposed_base=bu)
    R["seconds"] = round(time.time() - t0, 1); os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(R, open(a.out, "w"), indent=1, default=str); print(f"saved {a.out} ({R['seconds']}s)")

if __name__ == "__main__":
    main()
