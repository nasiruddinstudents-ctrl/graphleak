"""Convert the Elliptic++ wallet (actor) graph into graphleak .npz files.

One node per wallet, described by its released feature row at FIRST appearance (the earliest
point at which a deployed model could score it). Edges: AddrAddr_edgelist (wallet to wallet).
time = first time step. Labels: 1 illicit, 0 licit, -1 unknown.

Writes two files:
  ellipticpp_wallets.npz             all released wallet features
  ellipticpp_wallets_nofuture.npz    without last_block_appeared_in, total_txs,
                                     num_timesteps_appeared_in (flagged as future-dependent)

Usage: python3 scripts/prepare_ellipticpp_wallets.py "<Elliptic++ Dataset folder>" --out runs/
"""
import argparse, os
import numpy as np, pandas as pd

FUTURE = ["last_block_appeared_in", "total_txs", "num_timesteps_appeared_in"]

def main():
    a = argparse.ArgumentParser(); a.add_argument("folder"); a.add_argument("--out", default=".")
    a = a.parse_args(); f = lambda n: os.path.join(a.folder, n)
    wf = pd.read_csv(f("wallets_features.csv"))
    wf = wf.sort_values("Time step", kind="stable").drop_duplicates("address", keep="first").reset_index(drop=True)
    wc = pd.read_csv(f("wallets_classes.csv"))
    cl = wc["class"].astype(str).str.strip().str.lower()
    lab = dict(zip(wc["address"], np.where(cl.isin(["1", "illicit"]), 1, np.where(cl.isin(["2", "licit"]), 0, -1))))
    y = wf["address"].map(lab).fillna(-1).astype(np.int64).values
    t = wf["Time step"].astype(np.int64).values
    idx = {v: i for i, v in enumerate(wf["address"])}
    e = pd.read_csv(f("AddrAddr_edgelist.csv"))
    s = e.iloc[:, 0].map(idx); d = e.iloc[:, 1].map(idx); ok = s.notna() & d.notna()
    s = s[ok].astype(np.int64).values; d = d[ok].astype(np.int64).values
    keep = s != d; s, d = s[keep], d[keep]
    feats = [c for c in wf.columns if c not in ("address", "Time step")]
    os.makedirs(a.out, exist_ok=True)
    for name, cols in (("ellipticpp_wallets.npz", feats),
                       ("ellipticpp_wallets_nofuture.npz", [c for c in feats if c not in FUTURE])):
        X = wf[cols].fillna(0).astype(np.float32).values
        np.savez_compressed(os.path.join(a.out, name), X=X, y=y, src=s, dst=d, time=t,
                            feature_names=np.array(cols))
        print(f"{name}: {len(y):,} wallets, {len(s):,} edges, {len(cols)} features, "
              f"labelled {int((y>=0).sum()):,}, illicit {int((y==1).sum()):,}")

if __name__ == "__main__":
    main()
