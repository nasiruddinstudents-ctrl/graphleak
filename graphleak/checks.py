"""Leakage checks for node-level graph fraud / anomaly benchmarks.

Every check returns a dict: {check, status, headline, metrics, note}.
status is one of FLAG (pre-registered threshold crossed), OK, SKIPPED (input missing) or INFO.

Thresholds are fixed in THRESHOLDS before any dataset is audited. Change them only through the
command line, and report the values used (the report prints them).
"""
import time as _time
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, cross_val_predict
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

THRESHOLDS = {
    # 1. label proxy: one feature nearly reproduces the label
    "single_feature_auroc_hi": 0.85,      # flag if AUROC >= this ...
    "single_feature_auroc_lo": 0.15,      # ... or <= this
    "single_feature_tree_auprc": 0.60,    # or a depth-2 tree on that one feature reaches this AUPRC
    "unique_auprc_drop": 0.05,            # a flagged feature is "unique" if removing it alone costs this much
    # 2-4. split channels: flag if AUPRC under the leaky split exceeds the strict split by this much
    "duplicate_auprc_gap": 0.05,
    "entity_auprc_gap": 0.05,
    "temporal_auprc_gap": 0.10,
    # 5. selecting on the test set: flag if it inflates test AUPRC or macro-F1 by this much
    "selection_gap": 0.02,
}


# ---------------------------------------------------------------- helpers
def _split(idx, y, groups, seed):
    """40/20/40 train/val/test over labelled nodes, stratified; groups never cross splits."""
    g = np.arange(len(idx)) if groups is None else groups
    skf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    folds = [te for _, te in skf.split(np.zeros(len(idx)), y, g)]
    return idx[np.concatenate(folds[:2])], idx[folds[2]], idx[np.concatenate(folds[3:])]


def _temporal_split(idx, t):
    """Earliest 40% of labelled nodes (by time) train, next 20% val, latest 40% test.
    Nodes with the same time value are never split across sets."""
    steps = np.unique(t[idx])
    counts = np.array([(t[idx] == s).sum() for s in steps]); cum = np.cumsum(counts) / counts.sum()
    s_tr = steps[cum <= 0.4]; s_va = steps[(cum > 0.4) & (cum <= 0.6)]
    if len(s_tr) == 0 or len(s_va) == 0:
        raise ValueError("too few distinct time values for a 40/20/40 temporal split")
    tr = idx[np.isin(t[idx], s_tr)]; va = idx[np.isin(t[idx], s_va)]
    te = idx[~np.isin(t[idx], np.concatenate([s_tr, s_va]))]
    return tr, va, te


def _model(kind, seed, **kw):
    if kind == "logreg":
        return LogisticRegression(max_iter=3000, class_weight="balanced")
    return RandomForestClassifier(n_estimators=kw.get("n_estimators", 100), n_jobs=-1, random_state=seed,
                                  class_weight="balanced_subsample",
                                  min_samples_leaf=kw.get("min_samples_leaf", 2), max_depth=kw.get("max_depth"))


def _fit_predict(F, y, tr, te, kind="rf", seed=0, **kw):
    sc = StandardScaler().fit(F[tr])          # fitted on training nodes only
    m = _model(kind, seed, **kw).fit(sc.transform(F[tr]), y[tr])
    return m.predict_proba(sc.transform(F[te]))[:, 1], m, sc


def _ap(y, p):
    return float(average_precision_score(y, p))


def _ms(v):
    """Mean, SD, 95% t-interval and the per-split values (repeated random splits)."""
    from scipy import stats
    v = np.asarray(v, float); n = len(v)
    sd = float(v.std(ddof=1)) if n > 1 else 0.0
    h = float(stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n)) if n > 1 else 0.0
    return {"mean": round(float(v.mean()), 4), "sd": round(sd, 4),
            "ci95": [round(float(v.mean()) - h, 4), round(float(v.mean()) + h, 4)], "n": n,
            "values": [round(float(x), 4) for x in v]}


def _paired(a, b):
    """Mean of a - b over the same splits, with a 95% t-interval (paired)."""
    return _ms(np.asarray(a, float) - np.asarray(b, float))


def _counts(y, te):
    return {"test_nodes": int(len(te)), "test_positives": int((y[te] == 1).sum())}


def _sample(idx, y, max_nodes, seed):
    if len(idx) <= max_nodes:
        return idx
    rng = np.random.default_rng(seed)
    pos, neg = idx[y[idx] == 1], idx[y[idx] != 1]
    k = int(round(max_nodes * len(pos) / len(idx)))
    return np.sort(np.concatenate([rng.choice(pos, k, replace=False), rng.choice(neg, max_nodes - k, replace=False)]))


def _res(check, status, headline, metrics, note=""):
    return {"check": check, "status": status, "headline": headline, "metrics": metrics, "note": note}


# ---------------------------------------------------------------- 1. label proxy
def check_label_proxy(d, idx, th, top_k=3, seeds=(0, 1, 2), **_):
    X, y = d.X, d.y
    auc = np.array([roc_auc_score(y[idx], X[idx, j]) if X[idx, j].std() > 0 else 0.5 for j in range(X.shape[1])])
    order = np.argsort(-np.abs(auc - 0.5))
    tree = {}
    for j in order[:top_k]:
        p = cross_val_predict(DecisionTreeClassifier(max_depth=2, class_weight="balanced", random_state=0),
                              X[idx][:, [j]], y[idx], cv=StratifiedKFold(5, shuffle=True, random_state=0),
                              method="predict_proba")[:, 1]
        tree[int(j)] = round(_ap(y[idx], p), 4)
    flagged = sorted({int(j) for j in range(X.shape[1]) if auc[j] >= th["single_feature_auroc_hi"]
                      or auc[j] <= th["single_feature_auroc_lo"]} |
                     {j for j, v in tree.items() if v >= th["single_feature_tree_auprc"]})
    metrics = {"top_single_feature_auroc": [{"feature": int(j), "name": d.feature_names[j], "auroc": round(float(auc[j]), 4)}
                                            for j in order[:5]],
               "depth2_tree_auprc": {d.feature_names[j]: v for j, v in tree.items()},
               "prevalence": round(float((y[idx] == 1).mean()), 4), "flagged_features": flagged,
               "flagged_names": [d.feature_names[j] for j in flagged]}
    if not flagged:
        return _res("label_proxy", "OK", f"no single feature reproduces the label (best AUROC {auc[order[0]]:.3f})", metrics)
    # how much of a plain model's performance rests on the flagged features
    with_, without = [], []
    keep = [j for j in range(X.shape[1]) if j not in flagged]
    for s in seeds:
        tr, _, te = _split(idx, y[idx], None, s)
        with_.append(_ap(y[te], _fit_predict(X, y, tr, te, "rf", s)[0]))
        without.append(_ap(y[te], _fit_predict(X[:, keep], y, tr, te, "rf", s)[0]) if keep else (y[te] == 1).mean())
    metrics["rf_auprc_all_features"] = _ms(with_)
    metrics["rf_auprc_without_flagged"] = _ms(without)
    drop = np.mean(with_) - np.mean(without)
    metrics["auprc_drop_without_flagged"] = round(float(drop), 4)
    metrics["auprc_drop_without_flagged_paired"] = _paired(with_, without)
    # one at a time: a feature whose removal alone costs much carries information no other feature has
    if len(flagged) > 1:
        each = {}
        for j in flagged:
            k = [c for c in range(X.shape[1]) if c != j]; v = []
            for s in seeds:
                tr, _, te = _split(idx, y[idx], None, s)
                v.append(_ap(y[te], _fit_predict(X[:, k], y, tr, te, "rf", s)[0]))
            each[d.feature_names[j]] = round(float(np.mean(with_) - np.mean(v)), 4)
        metrics["auprc_drop_removing_each_alone"] = each
        unique = [j for j in flagged if each[d.feature_names[j]] >= th["unique_auprc_drop"]]
    else:
        unique = list(flagged)
    metrics["unique_features"] = unique
    metrics["unique_names"] = [d.feature_names[j] for j in unique]
    redundant = [d.feature_names[j] for j in flagged if j not in unique]
    head = (f"{len(flagged)} feature(s) nearly reproduce the label ({', '.join(metrics['flagged_names'])}); "
            f"removing them costs a random forest {drop:.3f} AUPRC")
    if unique and redundant:
        head += (f". Unique information sits in {', '.join(metrics['unique_names'])}; "
                 f"{', '.join(redundant)} are strong but replaceable")
    return _res("label_proxy", "FLAG", head,
                metrics,
                "A flag is a candidate, not proof. Check how each flagged feature was built: if it is computed from "
                "the same source as the label (or after the label event), it is a leak; if it is a genuine "
                "pre-label signal, it is not.")


# ---------------------------------------------------------------- 2. duplicates
def check_duplicates(d, idx, th, seeds=(0, 1, 2), **_):
    X, y = d.X, d.y
    _, inv, cnt = np.unique(X[idx], axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel(); dup = cnt[inv] > 1
    groups_y = {}
    for g, lab in zip(inv[dup], y[idx][dup]):
        groups_y.setdefault(g, set()).add(int(lab))
    conflicting = sum(len(v) > 1 for v in groups_y.values())
    metrics = {"share_in_duplicate_groups": round(float(dup.mean()), 4), "duplicate_groups": len(groups_y),
               "groups_with_conflicting_labels": int(conflicting)}
    if dup.mean() == 0:
        return _res("duplicates", "OK", "no duplicate feature vectors among labelled nodes", metrics)
    r, g = [], []
    for s in seeds:
        tr, _, te = _split(idx, y[idx], None, s); r.append(_ap(y[te], _fit_predict(X, y, tr, te, "rf", s)[0]))
        tr, _, te = _split(idx, y[idx], inv, s); g.append(_ap(y[te], _fit_predict(X, y, tr, te, "rf", s)[0]))
    gap = float(np.mean(r) - np.mean(g))
    metrics.update(rf_auprc_random=_ms(r), rf_auprc_duplicates_grouped=_ms(g), auprc_gap=round(gap, 4),
                   auprc_gap_paired=_paired(r, g))
    flag = gap >= th["duplicate_auprc_gap"]
    return _res("duplicates", "FLAG" if flag else "OK",
                f"{dup.mean():.1%} of labelled nodes share a feature vector; random split inflates AUPRC by {gap:+.3f}",
                metrics)


# ---------------------------------------------------------------- 3. temporal
def check_temporal(d, idx, th, seeds=(0, 1, 2), **_):
    if d.time is None:
        return _res("temporal", "SKIPPED", "no time attribute given (--time)", {})
    X, y = d.X, d.y
    try:
        ttr, tva, tte = _temporal_split(idx, d.time)
    except ValueError as e:
        return _res("temporal", "SKIPPED", str(e), {})
    r, t = [], []
    for s in seeds:
        tr, _, te = _split(idx, y[idx], None, s); r.append(_ap(y[te], _fit_predict(X, y, tr, te, "rf", s)[0]))
        t.append(_ap(y[tte], _fit_predict(X, y, ttr, tte, "rf", s)[0]))
    gap = float(np.mean(r) - np.mean(t))
    metrics = {"rf_auprc_random": _ms(r), "rf_auprc_temporal": _ms(t), "auprc_gap": round(gap, 4),
               "auprc_gap_paired": _paired(r, t), "temporal_split": _counts(y, tte),
               "temporal_test_prevalence": round(float((y[tte] == 1).mean()), 4),
               "random_test_prevalence": round(float((y[idx] == 1).mean()), 4)}
    return _res("temporal", "FLAG" if gap >= th["temporal_auprc_gap"] else "OK",
                f"random split scores {gap:+.3f} AUPRC above train-on-past / test-on-future", metrics,
                "The gap mixes leakage (future information in training) with genuine drift. Either way, a random "
                "split overstates performance on future cases. Compare prevalences: AUPRC moves with them.")


# ---------------------------------------------------------------- 4. entity overlap
def check_entity_overlap(d, idx, th, seeds=(0, 1, 2), **_):
    if d.group is None:
        return _res("entity_overlap", "SKIPPED", "no entity attribute given (--group)", {})
    X, y, grp = d.X, d.y, d.group[idx]
    shared, r, g = [], [], []
    for s in seeds:
        tr, _, te = _split(idx, y[idx], None, s)
        shared.append(float(np.isin(d.group[te], d.group[tr]).mean()))
        r.append(_ap(y[te], _fit_predict(X, y, tr, te, "rf", s)[0]))
        tr, _, te = _split(idx, y[idx], grp, s)
        g.append(_ap(y[te], _fit_predict(X, y, tr, te, "rf", s)[0]))
    # label purity of entities: how far the entity alone predicts the label
    lab = {}
    for e, l in zip(grp, y[idx]):
        lab.setdefault(e, []).append(l)
    multi = [v for v in lab.values() if len(v) > 1]
    purity = float(np.mean([max(np.mean(v), 1 - np.mean(v)) for v in multi])) if multi else float("nan")
    gap = float(np.mean(r) - np.mean(g))
    metrics = {"share_test_nodes_with_entity_in_train": round(float(np.mean(shared)), 4),
               "entities": int(len(lab)), "entities_with_several_nodes": len(multi),
               "mean_label_purity_of_entities": round(purity, 4),
               "rf_auprc_random": _ms(r), "rf_auprc_entity_disjoint": _ms(g), "auprc_gap": round(gap, 4),
               "auprc_gap_paired": _paired(r, g)}
    return _res("entity_overlap", "FLAG" if gap >= th["entity_auprc_gap"] else "OK",
                f"{np.mean(shared):.1%} of test nodes share an entity with training; random split inflates AUPRC by {gap:+.3f}",
                metrics)


# ---------------------------------------------------------------- 5. selection on the test set
def check_test_selection(d, idx, th, seeds=(0, 1, 2), **_):
    X, y = d.X, d.y
    grid = [dict(min_samples_leaf=l, max_depth=m) for l in (1, 5, 20) for m in (None, 6)]
    gap_ap, gap_f1 = [], []
    for s in seeds:
        tr, va, te = _split(idx, y[idx], None, s)
        pv, pt = [], []
        for kw in grid:
            sc = StandardScaler().fit(X[tr]); m = _model("rf", s, **kw).fit(sc.transform(X[tr]), y[tr])
            pv.append(m.predict_proba(sc.transform(X[va]))[:, 1]); pt.append(m.predict_proba(sc.transform(X[te]))[:, 1])
        ap_v = [_ap(y[va], p) for p in pv]; ap_t = [_ap(y[te], p) for p in pt]
        honest = int(np.argmax(ap_v)); peek = int(np.argmax(ap_t))
        gap_ap.append(ap_t[peek] - ap_t[honest])
        # threshold for macro-F1: chosen on validation vs chosen on test
        ths = np.linspace(0.05, 0.95, 37)
        f1v = [f1_score(y[va], pv[honest] >= t, average="macro") for t in ths]
        f1t = [f1_score(y[te], pt[honest] >= t, average="macro") for t in ths]
        gap_f1.append(max(f1t) - f1t[int(np.argmax(f1v))])
    metrics = {"auprc_gain_from_choosing_model_on_test": _ms(gap_ap),
               "macro_f1_gain_from_choosing_threshold_on_test": _ms(gap_f1), "grid_size": len(grid)}
    # flag only when the gain is reliably above the threshold: lower 95% bound over splits
    lo = max(metrics["auprc_gain_from_choosing_model_on_test"]["ci95"][0],
             metrics["macro_f1_gain_from_choosing_threshold_on_test"]["ci95"][0])
    metrics["flag_rule"] = "lower 95% bound of the larger gain >= selection_gap"
    return _res("test_selection", "FLAG" if lo >= th["selection_gap"] else "OK",
                f"choosing on the test set would add {np.mean(gap_ap):+.3f} AUPRC and {np.mean(gap_f1):+.3f} macro-F1",
                metrics,
                "This measures how much a paper could gain by picking hyperparameters, epochs or thresholds on "
                "test data. It does not show that any paper did; check each method's code.")


# ---------------------------------------------------------------- 6. graph value (diagnostic)
def _topology(d):
    """Label-free structural features: log degree, mean and max log neighbour degree."""
    A = d.adjacency()
    deg = np.asarray(A.sum(1)).ravel().astype(np.float32)
    ld = np.log1p(deg)
    nd = np.asarray(A @ ld).ravel() / np.maximum(deg, 1)
    mx = np.zeros_like(ld)
    Ac = A.tocsr()
    for i in range(Ac.shape[0]):
        row = Ac.indices[Ac.indptr[i]:Ac.indptr[i + 1]]
        if len(row):
            mx[i] = ld[row].max()
    return np.vstack([ld, nd, mx]).T.astype(np.float32)


def check_graph_value(d, idx, th, seeds=(0, 1, 2), drop=None, strict=None, gnn=False, **_):
    """Same nodes, same splits, same model family and budget; only the information given changes:
    own features, topology only, neighbour features only, own + neighbour, own + neighbour + topology."""
    X, y = d.X, d.y
    NB = d.neighbour_mean()
    TOP = _topology(d)
    A = None
    if gnn:
        from . import gnn as G
        A = G._norm_adj(d, G._torch())
    sets = {"as released": list(range(X.shape[1]))}
    if drop:
        sets["flagged unique features removed"] = [j for j in range(X.shape[1]) if j not in set(drop)]
    split_names = ["random"] + ([strict] if strict else [])
    out = {}
    for sp_name in split_names:
        out[sp_name] = {}
        splits = []
        for s in seeds:
            if sp_name == "temporal":
                splits.append(_temporal_split(idx, d.time))
            else:
                grp = d.group[idx] if sp_name == "entity" else None
                splits.append(_split(idx, y[idx], grp, s))
        topo = [_ap(y[te], _fit_predict(TOP, y, tr, te, "rf", s)[0]) for (tr, va, te), s in zip(splits, seeds)]
        for label, cols in sets.items():
            F = X[:, cols]; N = NB[:, cols]
            variants = {"own_features": F, "neighbour_features_only": N,
                        "own_plus_neighbour": np.hstack([F, N]), "own_plus_neighbour_plus_topology": np.hstack([F, N, TOP])}
            sc = {k: [_ap(y[te], _fit_predict(M, y, tr, te, "rf", s)[0]) for (tr, va, te), s in zip(splits, seeds)]
                  for k, M in variants.items()}
            sc["topology_only"] = topo
            res = {k: _ms(v) for k, v in sc.items()}
            res["graph_advantage"] = round(float(np.mean(sc["own_plus_neighbour"]) - np.mean(sc["own_features"])), 4)
            res["graph_advantage_paired"] = _paired(sc["own_plus_neighbour"], sc["own_features"])
            res["split_sizes"] = _counts(y, splits[0][2])
            # backwards-compatible names
            res["rf_auprc"] = res["own_features"]; res["rf_graph_auprc"] = res["own_plus_neighbour"]
            if gnn:
                from . import gnn as GN
                g, m = GN.graph_advantage(d, cols, splits, seeds, A=A)
                res.update(gnn_auprc=_ms(g), mlp_auprc=_ms(m),
                           gnn_advantage=round(float(np.mean(g) - np.mean(m)), 4),
                           gnn_advantage_paired=_paired(g, m))
            out[sp_name][label] = res
    parts = []
    for sp_name in split_names:
        r = out[sp_name]
        ci = r["as released"]["graph_advantage_paired"]["ci95"]
        txt = f"{r['as released']['graph_advantage']:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}] ({sp_name} split"
        if "flagged unique features removed" in r:
            c2 = r["flagged unique features removed"]["graph_advantage_paired"]["ci95"]
            txt += f"; {r['flagged unique features removed']['graph_advantage']:+.3f} [{c2[0]:+.3f}, {c2[1]:+.3f}] with flagged unique features removed"
        txt += ")"
        if gnn:
            txt += f" [GNN vs MLP: {r['as released']['gnn_advantage']:+.3f}"
            if "flagged unique features removed" in r:
                txt += f" -> {r['flagged unique features removed']['gnn_advantage']:+.3f}"
            txt += "]"
        parts.append(txt)
    return _res("graph_value", "INFO", "neighbour features add " + ", ".join(parts) + " AUPRC (95% CI over splits)", out,
                "All variants use the same labelled nodes, the same splits and the same random-forest settings; only the "
                "information given changes. Neighbour means and topology are computed over the whole graph (transductive: "
                "test nodes' features and edges are visible, their labels are not), as in GADBench. With --gnn, a 2-layer "
                "GraphSAGE-style GNN is compared with an identical MLP. A diagnostic, not a leak test.")


ALL_CHECKS = [check_label_proxy, check_duplicates, check_temporal, check_entity_overlap,
              check_test_selection, check_graph_value]


def run_all(d, seeds=(0, 1, 2), max_nodes=200000, thresholds=None, log=print, only=None, gnn=False):
    th = dict(THRESHOLDS, **(thresholds or {}))
    idx = _sample(d.labelled, d.y, max_nodes, 0)
    strict = "temporal" if d.time is not None else ("entity" if d.group is not None else None)
    out = {"dataset": d.name, "nodes": int(d.X.shape[0]), "edges": int(len(d.src)), "features": int(d.X.shape[1]),
           "labelled": int(len(d.labelled)), "audited_nodes": int(len(idx)),
           "prevalence": round(float((d.y[d.labelled] == 1).mean()), 4),
           "has_time": d.time is not None, "gnn": gnn, "has_group": d.group is not None,
           "seeds": list(seeds), "thresholds": th, "info": d.info, "results": []}
    drop = None
    for fn in ALL_CHECKS:
        name = fn.__name__.replace("check_", "")
        if only and name not in only:
            continue
        t0 = _time.time()
        r = fn(d, idx, th, seeds=seeds, drop=drop, strict=strict, gnn=gnn)
        r["seconds"] = round(_time.time() - t0, 1)
        if name == "label_proxy" and r["status"] == "FLAG":
            # only features that carry unique information are removed for the graph-value comparison;
            # if none does, the flagged set is a strong genuine signal spread over several features
            drop = r["metrics"]["unique_features"] or None
        out["results"].append(r)
        log(f"[{r['status']:7s}] {name:15s} {r['headline']}  ({r['seconds']}s)")
    return out
