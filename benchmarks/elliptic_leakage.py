"""Three leakage tests on the Elliptic++ dataset (transactions + wallets).

A. Wallet features that use future activity
   A1  which released wallet features are constant across a wallet's rows and track
       its LAST appearance or total lifetime (i.e. encode activity after the row's time)
   A2  random forest at the wallet's first appearance: released features vs released
       features minus the future-dependent ones (benchmark as released)
   A3  recomputed activity counts: as-of (data up to the row's time) vs lifetime
       (whole history). The difference is the value of future information.
B. Wallet labels that pass through the graph
   B1  how far wallet labels follow from transaction labels (label rule)
   B2  label propagation through shared transactions: AUPRC of a model-free score
       built only from TRAINING wallets' labels, random vs temporal split
C. Linked transactions across train and test
   random stratified folds vs folds grouped by connected component (steps 1..42),
   same nodes, paired by seed

Usage:
  python3 benchmarks/elliptic_leakage.py "<Elliptic++ Dataset folder>" --seeds 10 --out runs/elliptic_leakage.json
  python3 benchmarks/elliptic_leakage.py "<folder>" --inspect      # print files and columns only
"""
import argparse, glob, json, os, sys, time
import numpy as np, pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score as ap, roc_auc_score as auroc
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold, train_test_split

def ci(v):
    v = np.asarray(v, float); n = len(v); m = float(v.mean())
    if n < 2: return m, m, m
    h = stats.t.ppf(0.975, n - 1) * v.std(ddof=1) / np.sqrt(n)
    return m, m - h, m + h

def fmt(v): m, lo, hi = ci(v); return f"{m:+.3f} [{lo:+.3f}, {hi:+.3f}]"
def fmt0(v): m, lo, hi = ci(v); return f"{m:.3f} [{lo:.3f}, {hi:.3f}]"

def find(folder, *keys, exclude=()):
    for f in sorted(glob.glob(os.path.join(folder, "**", "*.csv"), recursive=True)):
        b = os.path.basename(f).lower()
        if all(k in b for k in keys) and not any(e in b for e in exclude):
            return f
    return None

def col(df, *keys, default=None):
    for c in df.columns:
        if all(k in c.lower().replace(" ", "_") for k in keys): return c
    if default is not None: return df.columns[default]
    raise KeyError(f"no column with {keys} in {list(df.columns)[:12]}")

def classes(s):
    s = s.astype(str).str.strip().str.lower()
    return np.where(s.isin(["1", "illicit"]), 1, np.where(s.isin(["2", "licit"]), 0, -1))

def rf(seed, n=100):
    return RandomForestClassifier(n_estimators=n, min_samples_leaf=2, n_jobs=-1,
                                  random_state=seed, class_weight=None)

def load(folder):
    F = dict(txf=find(folder, "txs_features"), txc=find(folder, "txs_classes"),
             txe=find(folder, "txs_edgelist"),
             wf=find(folder, "wallets_features", exclude=("classes", "combined")),
             wc=find(folder, "wallets_classes"), at=find(folder, "addrtx"),
             ta=find(folder, "txaddr"), aa=find(folder, "addraddr"))
    return F

def main():
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("folder"); ap_.add_argument("--seeds", type=int, default=10)
    ap_.add_argument("--train-max", type=int, default=34)
    ap_.add_argument("--test-min", type=int, default=35); ap_.add_argument("--test-max", type=int, default=42)
    ap_.add_argument("--max-wallets", type=int, default=150000)
    ap_.add_argument("--only", default="ABC"); ap_.add_argument("--inspect", action="store_true")
    ap_.add_argument("--out", default="runs/elliptic_leakage.json")
    a = ap_.parse_args()
    F = load(a.folder)
    print("files:"); [print(f"  {k:4s} {v}") for k, v in F.items()]
    if a.inspect:
        for k, v in F.items():
            if v: print(f"\n{k}: {list(pd.read_csv(v, nrows=2).columns)}")
        return
    R = {"settings": vars(a)}; t0 = time.time()

    # ---------- transactions ----------
    txf = pd.read_csv(F["txf"]); tid = col(txf, "txid", default=0); tts = col(txf, "time", default=1)
    txc = pd.read_csv(F["txc"]); txc["y"] = classes(txc[col(txc, "class", default=1)])
    txc = txc.rename(columns={col(txc, "txid", default=0): tid})[[tid, "y"]]
    tx = txf.merge(txc, on=tid, how="left"); tx["y"] = tx["y"].fillna(-1).astype(int)
    ttime = dict(zip(tx[tid], tx[tts])); tlab = dict(zip(tx[tid], tx["y"]))
    print(f"transactions {len(tx):,}  labelled {int((tx.y>=0).sum()):,}  illicit {int((tx.y==1).sum()):,}")

    # ---------- wallet activity from edges ----------
    if "A" in a.only or "B" in a.only:
        at = pd.read_csv(F["at"]); ta = pd.read_csv(F["ta"])
        ev = pd.concat([
            pd.DataFrame({"addr": at[col(at, "addr", default=0)], "tx": at[col(at, "tx", default=1)], "send": 1}),
            pd.DataFrame({"addr": ta[col(ta, "addr", default=1)], "tx": ta[col(ta, "tx", default=0)], "send": 0})])
        ev["t"] = ev["tx"].map(ttime); ev = ev.dropna(subset=["t"]); ev["t"] = ev["t"].astype(int)
        wc = pd.read_csv(F["wc"]); wc["y"] = classes(wc[col(wc, "class", default=1)])
        wlab = dict(zip(wc[col(wc, "addr", default=0)], wc["y"]))
        g = ev.groupby("addr")["t"]; first_t = g.min(); last_t = g.max()
        print(f"wallet events {len(ev):,}  wallets {ev.addr.nunique():,}  labelled {int((wc.y>=0).sum()):,}")

    # ---------- A ----------
    if "A" in a.only:
        print("\n[A] wallet features and future activity")
        wf = pd.read_csv(F["wf"]); wa = col(wf, "addr", default=0); wt = col(wf, "time", default=1)
        feats = [c for c in wf.columns if c not in (wa, wt) and np.issubdtype(wf[c].dtype, np.number)]
        multi = wf.groupby(wa)[wt].transform("nunique") > 1
        sub = wf[multi]
        const = {c: float((sub.groupby(wa)[c].nunique() == 1).mean()) for c in feats} if len(sub) else {}
        per = sub.drop_duplicates(wa).set_index(wa)
        per = per.join(pd.DataFrame({"first_t": first_t, "last_t": last_t,
                                     "n_steps": ev.groupby("addr")["t"].nunique()}), how="inner")
        A1 = []
        for c in feats:
            rl = per[[c, "last_t"]].corr("spearman").iloc[0, 1] if len(per) > 10 else np.nan
            rf_ = per[[c, "first_t"]].corr("spearman").iloc[0, 1] if len(per) > 10 else np.nan
            rn = per[[c, "n_steps"]].corr("spearman").iloc[0, 1] if len(per) > 10 else np.nan
            fut = const.get(c, 0) >= 0.95 and ((abs(rl) >= 0.7 and abs(rl) > abs(rf_) + 0.1) or abs(rn) >= 0.7)
            A1.append(dict(feature=c, constant_within_wallet=round(const.get(c, np.nan), 3),
                           rho_last=round(float(rl), 3), rho_first=round(float(rf_), 3),
                           rho_nsteps=round(float(rn), 3), future_dependent=bool(fut)))
        fut = [d["feature"] for d in A1 if d["future_dependent"]]
        print(f"  wallets with rows in >1 time step: {per.shape[0]:,}")
        print(f"  future-dependent released features ({len(fut)}): {fut}")
        R["A1_features"] = A1; R["A1_future_features"] = fut

        # A2: released features at first appearance, temporal split
        fr = wf.sort_values(wt).drop_duplicates(wa, keep="first").copy()
        fr["y"] = fr[wa].map(wlab).fillna(-1).astype(int); fr = fr[fr.y >= 0]
        tr = fr[fr[wt] <= a.train_max]; te = fr[(fr[wt] >= a.test_min) & (fr[wt] <= a.test_max)]
        if len(tr) > a.max_wallets: tr = tr.sample(a.max_wallets, random_state=0)
        keep = [c for c in feats if c not in fut]
        print(f"  A2 train {len(tr):,} (illicit {int(tr.y.sum()):,}), test {len(te):,} (illicit {int(te.y.sum()):,})")
        s_all, s_keep = [], []
        for s in range(a.seeds):
            b = tr.sample(frac=0.8, random_state=s)
            for cols, out in ((feats, s_all), (keep, s_keep)):
                m = rf(s).fit(b[cols].fillna(0), b.y); out.append(ap(te.y, m.predict_proba(te[cols].fillna(0))[:, 1]))
        d = np.array(s_all) - np.array(s_keep)
        print(f"  A2 AUPRC all {fmt0(s_all)}  without future-dependent {fmt0(s_keep)}  gap {fmt(d)}")
        R["A2"] = dict(all=ci(s_all), without_future=ci(s_keep), gap=ci(d), n_test=len(te), n_test_illicit=int(te.y.sum()))

        # A3: recomputed as-of vs lifetime counts at first appearance
        c = ev.groupby(["addr", "t"]).agg(n_send=("send", "sum"), n_all=("send", "size")).reset_index()
        c["n_recv"] = c.n_all - c.n_send
        tot = c.groupby("addr").agg(L_send=("n_send", "sum"), L_recv=("n_recv", "sum"), L_steps=("t", "nunique"),
                                    L_last=("t", "max"), L_first=("t", "min"))
        f0 = c.sort_values("t").drop_duplicates("addr", keep="first").set_index("addr")
        X = pd.DataFrame({"t": f0.t, "A_send": f0.n_send, "A_recv": f0.n_recv}).join(tot)
        X["L_span"] = X.L_last - X.L_first; X["L_future_steps"] = X.L_last - X.t
        X["y"] = X.index.map(wlab); X = X[X.y.notna() & (X.y >= 0)]; X["y"] = X.y.astype(int)
        tr = X[X.t <= a.train_max]; te = X[(X.t >= a.test_min) & (X.t <= a.test_max)]
        if len(tr) > a.max_wallets: tr = tr.sample(a.max_wallets, random_state=0)
        asof = ["A_send", "A_recv"]; life = asof + ["L_send", "L_recv", "L_steps", "L_span", "L_future_steps"]
        s_a, s_l = [], []
        for s in range(a.seeds):
            b = tr.sample(frac=0.8, random_state=s)
            for cols, out in ((asof, s_a), (life, s_l)):
                m = rf(s).fit(b[cols], b.y); out.append(ap(te.y, m.predict_proba(te[cols])[:, 1]))
        d = np.array(s_l) - np.array(s_a)
        print(f"  A3 AUPRC as-of {fmt0(s_a)}  lifetime {fmt0(s_l)}  value of future info {fmt(d)}")
        R["A3"] = dict(asof=ci(s_a), lifetime=ci(s_l), future_gain=ci(d), base_rate=float(te.y.mean()))

    # ---------- B ----------
    if "B" in a.only:
        print("\n[B] wallet labels through the graph")
        ev["ty"] = ev.tx.map(tlab).fillna(-1).astype(int); ev["wy"] = ev.addr.map(wlab).fillna(-1).astype(int)
        w = ev.groupby("addr").agg(touch_ill=("ty", lambda v: int((v == 1).any())),
                                   touch_lic=("ty", lambda v: int((v == 0).any())))
        w["y"] = w.index.map(wlab); w = w[w.y.notna() & (w.y >= 0)]
        tab = pd.crosstab(w.y, w.touch_ill)
        p1 = float(w[w.touch_ill == 1].y.mean()) if (w.touch_ill == 1).any() else np.nan
        p0 = float(w[w.touch_ill == 0].y.mean()) if (w.touch_ill == 0).any() else np.nan
        au = float(auroc(w.y, w.touch_ill)) if w.y.nunique() == 2 else np.nan
        print(f"  P(illicit | touches illicit tx) {p1:.3f}   P(illicit | no illicit tx) {p0:.3f}   AUROC {au:.3f}")
        print(tab.to_string())
        R["B1"] = dict(p_illicit_given_touch=p1, p_illicit_given_none=p0, auroc_touch=au,
                       share_illicit_touching=float(w[w.y == 1].touch_ill.mean()))

        lab = w[["y"]].copy(); lab["first_t"] = lab.index.map(first_t)
        def prop(train_idx, test_idx):
            yl = pd.Series(-1, index=lab.index); yl.loc[train_idx] = lab.loc[train_idx, "y"]
            e = ev[["addr", "tx"]].copy(); e["l"] = e.addr.map(yl).fillna(-1)
            txmax = e.groupby("tx")["l"].max()
            e["s"] = e.tx.map(txmax)
            sc = e[e.addr.isin(test_idx)].groupby("addr")["s"].max().reindex(test_idx).fillna(-1)
            yt = lab.loc[test_idx, "y"]
            return ap(yt, sc.clip(lower=0) + 0.001 * (sc >= 0)), float((sc == 1)[yt == 1].mean())
        rnd, rnd_cov = [], []
        for s in range(a.seeds):
            tr_i, te_i = train_test_split(lab.index, test_size=0.4, stratify=lab.y, random_state=s)
            v, cv = prop(tr_i, te_i); rnd.append(v); rnd_cov.append(cv)
        tr_i = lab.index[lab.first_t <= a.train_max]
        te_i = lab.index[(lab.first_t >= a.test_min) & (lab.first_t <= a.test_max)]
        tv, tcov = prop(tr_i, te_i)
        print(f"  B2 label propagation via shared transactions (no features, no model)")
        print(f"     random split  AUPRC {fmt0(rnd)}   test illicit wallets sharing a tx with a training illicit wallet {np.mean(rnd_cov):.3f}")
        print(f"     temporal split AUPRC {tv:.3f}   share {tcov:.3f}   base rate {float(lab.loc[te_i,'y'].mean()):.3f}")
        R["B2"] = dict(random=ci(rnd), random_share=float(np.mean(rnd_cov)), temporal=tv, temporal_share=tcov,
                       base_rate_temporal=float(lab.loc[te_i, "y"].mean()), base_rate_random=float(lab.y.mean()))

    # ---------- C ----------
    if "C" in a.only:
        print("\n[C] linked transactions across train and test (steps 1..%d)" % a.test_max)
        import scipy.sparse as sp
        from scipy.sparse.csgraph import connected_components
        d = tx[(tx.y >= 0) & (tx[tts] <= a.test_max)].reset_index(drop=True)
        allx = tx[tx[tts] <= a.test_max].reset_index(drop=True); idx = {t: i for i, t in enumerate(allx[tid])}
        te_ = pd.read_csv(F["txe"]); u = te_.iloc[:, 0].map(idx); v = te_.iloc[:, 1].map(idx)
        ok = u.notna() & v.notna(); u = u[ok].astype(int).values; v = v[ok].astype(int).values
        A = sp.coo_matrix((np.ones(len(u)), (u, v)), shape=(len(allx), len(allx)))
        nc, comp = connected_components(A, directed=False)
        grp = comp[d[tid].map(idx).values]
        sizes = pd.Series(grp).value_counts()
        print(f"  labelled {len(d):,}; components {nc:,} (containing labelled: {len(sizes):,}; largest {int(sizes.iloc[0]):,}, median {int(sizes.median())})")
        X = d.drop(columns=[tid, tts, "y"]).select_dtypes("number").fillna(0).values; y = d.y.values
        r_s, g_s = [], []
        for s in range(a.seeds):
            for kf, out, kw in ((StratifiedKFold(5, shuffle=True, random_state=s), r_s, {}),
                                (StratifiedGroupKFold(5, shuffle=True, random_state=s), g_s, {"groups": grp})):
                pr = np.zeros(len(y))
                for tri, tei in kf.split(X, y, **kw):
                    pr[tei] = rf(s).fit(X[tri], y[tri]).predict_proba(X[tei])[:, 1]
                out.append(ap(y, pr))
            print(f"  seed {s} done")
        dd = np.array(r_s) - np.array(g_s)
        print(f"  C AUPRC random folds {fmt0(r_s)}  component-grouped folds {fmt0(g_s)}  gap {fmt(dd)}")
        R["C"] = dict(random=ci(r_s), grouped=ci(g_s), gap=ci(dd), n_components=int(nc),
                      largest=int(sizes.iloc[0]), n_groups=int(len(sizes)))

    R["seconds"] = round(time.time() - t0, 1)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(R, open(a.out, "w"), indent=1, default=float)
    print(f"\nsaved {a.out}  ({R['seconds']}s)")

if __name__ == "__main__":
    main()
