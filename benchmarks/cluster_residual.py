"""Elliptic++ wallets: residual cross-split links in the cluster-held-out design.

Clusters are formed after ignoring hub transactions that touch more than d labelled wallets, so a
training wallet can still share a hub transaction with a test wallet. This script measures those
residual links and asks whether they matter, for several hub thresholds d:

  * share of test wallets that share any transaction with a training wallet (and with an illicit one);
  * AUPRC and lift on linked versus unlinked test wallets, with training unchanged
    (a model helped by cross-split links should do worse on unlinked wallets);
  * the same subgroup analysis for a random split, for reference.

Same population, features, training size and random-forest settings as cluster_split.py.
Usage: python3 benchmarks/cluster_residual.py "<Elliptic++ Dataset folder>" --seeds 10
"""
import argparse, json, os, time
import numpy as np, pandas as pd, scipy.sparse as sp
from scipy import stats
from scipy.sparse.csgraph import connected_components
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split

FUTURE = ["last_block_appeared_in", "total_txs", "num_timesteps_appeared_in"]

def ci(v):
    v = np.asarray([x for x in v if x == x], float)
    if len(v) == 0: return [float("nan")] * 3
    m = float(v.mean())
    if len(v) < 2: return [m, m, m]
    h = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)); return [m, m - h, m + h]
fmt = lambda v: "{:.3f} [{:.3f}, {:.3f}]".format(*ci(v))

def load(folder, max_step):
    F = lambda n: os.path.join(folder, n)
    wf = pd.read_csv(F("wallets_features.csv"))
    wf = wf.sort_values("Time step", kind="stable").drop_duplicates("address", keep="first")
    wc = pd.read_csv(F("wallets_classes.csv")); cl = wc["class"].astype(str).str.strip().str.lower()
    lab = dict(zip(wc.address, np.where(cl.isin(["1", "illicit"]), 1, np.where(cl.isin(["2", "licit"]), 0, -1))))
    wf["y"] = wf.address.map(lab).fillna(-1).astype(int)
    w = wf[(wf.y >= 0) & (wf["Time step"] <= max_step)].reset_index(drop=True)
    feats = [c for c in wf.columns if c not in ("address", "Time step", "y") + tuple(FUTURE)]
    X = w[feats].fillna(0).astype(np.float32).values; y = w.y.values
    aidx = {ad: i for i, ad in enumerate(w.address)}
    at = pd.read_csv(F("AddrTx_edgelist.csv")); ta = pd.read_csv(F("TxAddr_edgelist.csv"))
    ev = pd.concat([pd.DataFrame({"a": at.iloc[:, 0], "tx": at.iloc[:, 1]}),
                    pd.DataFrame({"a": ta.iloc[:, 1], "tx": ta.iloc[:, 0]})]).drop_duplicates()
    ev["w"] = ev.a.map(aidx); ev = ev.dropna(subset=["w"]); ev["w"] = ev.w.astype(int)
    return X, y, len(w), ev

def incidence(ev, nW):
    codes, uniq = pd.factorize(ev.tx)
    B = sp.csr_matrix((np.ones(len(ev), np.float32), (ev.w.values, codes)), shape=(nW, len(uniq)))
    B.data[:] = 1
    deg = np.asarray(B.sum(0)).ravel()          # labelled wallets per transaction
    return B, deg

def clusters(B, deg, hub):
    keep = np.ones(B.shape[1], bool) if hub is None else deg <= hub
    Bk = B[:, keep]; nW, nT = Bk.shape
    A = sp.bmat([[None, Bk], [Bk.T, None]], format="csr")
    _, lab = connected_components(A, directed=False)
    return lab[:nW]

def linked(B, deg, tr, te, ytr=None):
    t = np.zeros(B.shape[0], np.float32); t[tr if ytr is None else tr[ytr == 1]] = 1
    tx_hit = (B.T @ t) > 0                       # transactions touched by training wallets
    hit = (B[te] @ tx_hit.astype(np.float32)) > 0
    return hit, tx_hit

def main():
    p = argparse.ArgumentParser(); p.add_argument("folder"); p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--max-step", type=int, default=42); p.add_argument("--test-share", type=float, default=0.30)
    p.add_argument("--hubs", default="5,10,20"); p.add_argument("--n-train", type=int, default=24177)
    p.add_argument("--out", default="runs/cluster_residual.json"); a = p.parse_args()
    t0 = time.time(); X, y, nW, ev = load(a.folder, a.max_step); B, deg = incidence(ev, nW)
    print(f"labelled wallets in steps 1-{a.max_step}: {nW:,} (illicit share {y.mean():.3f}); transactions {B.shape[1]:,}")
    R = {"settings": vars(a), "designs": {}}
    designs = [("random", None)] + [(f"cluster_d{h}", int(h)) for h in a.hubs.split(",")]
    for name, hub in designs:
        if hub is not None:
            cl_ = clusters(B, deg, hub); sizes = np.bincount(cl_); share = sizes.max() / nW
            members = pd.Series(np.arange(nW)).groupby(cl_).apply(np.array)
            print(f"\n{name}: largest cluster {share:.1%} of wallets")
            if share > a.test_share:
                print("  largest cluster exceeds the test share; skipped"); R["designs"][name] = {"skipped": True, "largest_share": share}; continue
        r = {k: [] for k in ("auprc", "lift", "linked_share", "linked_illicit_share", "auprc_linked", "auprc_unlinked",
                             "lift_linked", "lift_unlinked", "prev_linked", "prev_unlinked", "max_deg_linking_tx", "median_deg_linking_tx")}
        for s in range(a.seeds):
            rng = np.random.default_rng(s)
            if hub is None:
                tr, te = train_test_split(np.arange(nW), test_size=a.test_share, stratify=y, random_state=s)
            else:
                te = []; cnt = 0
                for gi in rng.permutation(len(members)):
                    if cnt >= a.test_share * nW: break
                    te.append(members.iloc[gi]); cnt += len(members.iloc[gi])
                te = np.concatenate(te); mask = np.ones(nW, bool); mask[te] = False; tr = np.where(mask)[0]
            tr = rng.choice(tr, min(a.n_train, len(tr)), replace=False)
            m = RandomForestClassifier(100, min_samples_leaf=2, n_jobs=-1, random_state=s).fit(X[tr], y[tr])
            sc = m.predict_proba(X[te])[:, 1]; yt = y[te]
            hit, tx_hit = linked(B, deg, tr, te); hit_i, _ = linked(B, deg, tr, te, y[tr])
            ap = average_precision_score(yt, sc); r["auprc"].append(ap); r["lift"].append(ap / yt.mean())
            r["linked_share"].append(hit.mean()); r["linked_illicit_share"].append(hit_i.mean())
            te_tx = (B[te].sum(0) > 0).A1; link_tx = tx_hit & te_tx
            r["max_deg_linking_tx"].append(float(deg[link_tx].max()) if link_tx.any() else 0.0)
            r["median_deg_linking_tx"].append(float(np.median(deg[link_tx])) if link_tx.any() else 0.0)
            for g, msk in (("linked", hit), ("unlinked", ~hit)):
                ok = msk.sum() > 0 and 0 < yt[msk].sum() < msk.sum()
                apg = average_precision_score(yt[msk], sc[msk]) if ok else float("nan")
                r[f"auprc_{g}"].append(apg); r[f"prev_{g}"].append(yt[msk].mean() if msk.any() else float("nan"))
                r[f"lift_{g}"].append(apg / yt[msk].mean() if ok else float("nan"))
            print(f"  seed {s}: AUPRC {ap:.3f}; test wallets linked to training {hit.mean():.1%} "
                  f"(to illicit training {hit_i.mean():.1%}); linked {r['auprc_linked'][-1]:.3f} / unlinked {r['auprc_unlinked'][-1]:.3f}")
        print(f"  {name}: AUPRC {fmt(r['auprc'])}; linked share {fmt(r['linked_share'])}; linked to illicit {fmt(r['linked_illicit_share'])}")
        print(f"    linked   AUPRC {fmt(r['auprc_linked'])} (base {np.nanmean(r['prev_linked']):.3f}, lift {fmt(r['lift_linked'])})")
        print(f"    unlinked AUPRC {fmt(r['auprc_unlinked'])} (base {np.nanmean(r['prev_unlinked']):.3f}, lift {fmt(r['lift_unlinked'])})")
        print(f"    linking transactions: median wallets per transaction {np.median(r['median_deg_linking_tx']):.0f}, max {np.max(r['max_deg_linking_tx']):.0f}")
        R["designs"][name] = {k: ci(v) for k, v in r.items()}
    R["seconds"] = round(time.time() - t0, 1)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True); json.dump(R, open(a.out, "w"), indent=1, default=str)
    print(f"\nsaved {a.out} ({R['seconds']}s)")

if __name__ == "__main__":
    main()
