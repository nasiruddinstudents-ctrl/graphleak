"""Command line: graphleak audit DATA [options]   |   graphleak fix DATA --drop COLS --out FILE.npz"""
import argparse, sys
import numpy as np
from .data import load
from .checks import run_all, THRESHOLDS
from .report import save


def main(argv=None):
    p = argparse.ArgumentParser(prog="graphleak", description="Leakage audit for graph fraud/anomaly benchmarks")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("audit", "fix"):
        s = sub.add_parser(name)
        s.add_argument("data", help=".mat (CARE-GNN release), .npz, or node .csv")
        s.add_argument("--edges", help="edge .csv (with a node .csv)")
        s.add_argument("--relation", default="homo", help="relation in a .mat file (default homo)")
        s.add_argument("--label", default="label"); s.add_argument("--time"); s.add_argument("--group")
        s.add_argument("--id-col")
        s.add_argument("--extra", action="store_true", help="Elliptic++: use all features, not the original 165")
        s.add_argument("--drop", default="", help="comma-separated feature columns to remove first, e.g. 19")
    a_ = sub.choices["audit"]
    a_.add_argument("--out", default="graphleak_out")
    a_.add_argument("--seeds", type=int, default=10, help="number of repeated random splits (default 10)")
    a_.add_argument("--max-nodes", type=int, default=200000)
    a_.add_argument("--only", default="", help="comma-separated checks to run")
    a_.add_argument("--gnn", action="store_true", help="also compare a GNN with an identical MLP in the graph-value check (needs PyTorch)")
    for k, v in THRESHOLDS.items():
        a_.add_argument("--" + k.replace("_", "-"), type=float, default=v)
    sub.choices["fix"].add_argument("--out", required=True, help="output .npz")
    a = p.parse_args(argv)

    d = load(a.data, edges=a.edges, relation=a.relation, label=a.label, time=a.time, group=a.group, id_col=a.id_col, extra=a.extra)
    drop = [int(c) for c in a.drop.split(",") if c.strip()]
    if drop:
        d = d.drop_features(drop)
    if a.cmd == "fix":
        kw = dict(X=d.X, y=d.y, src=d.src, dst=d.dst, feature_names=np.array(d.feature_names))
        if d.time is not None: kw["time"] = d.time
        if d.group is not None: kw["group"] = d.group
        np.savez_compressed(a.out, **kw)
        print(f"saved {a.out}: {d.X.shape[1]} features (removed {drop})")
        return 0
    th = {k: getattr(a, k) for k in THRESHOLDS}
    only = [c.strip() for c in a.only.split(",") if c.strip()] or None
    print(f"auditing {d.name}: {d.X.shape[0]:,} nodes, {len(d.src):,} edges, {d.X.shape[1]} features")
    res = run_all(d, seeds=tuple(range(a.seeds)), max_nodes=a.max_nodes, thresholds=th, only=only, gnn=a.gnn)
    jp, mp = save(res, a.out)
    print(f"report: {mp}\nfull results: {jp}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
