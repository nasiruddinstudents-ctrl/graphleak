# Leakage audit: YelpChi.mat

45,954 nodes, 7,693,958 edges, 32 features, 45,954 labelled (prevalence 14.53%); audited 45,954 labelled nodes over seeds [0, 1, 2].

| Check | Status | Result |
|---|---|---|
| 1. Label-proxy feature | **OK** | no single feature reproduces the label (best AUROC 0.336) |
| 2. Duplicate nodes | **OK** | no duplicate feature vectors among labelled nodes |
| 3. Temporal split | **SKIPPED** | no time attribute given (--time) |
| 4. Entity overlap | **SKIPPED** | no entity attribute given (--group) |
| 5. Selection on the test set | **OK** | choosing on the test set would add +0.000 AUPRC and +0.002 macro-F1 |
| 6. Graph value (diagnostic) | **INFO** | neighbour features add +0.015 (random split) AUPRC |

## Details

### 1. Label-proxy feature: OK
no single feature reproduces the label (best AUROC 0.336).

```json
{
 "top_single_feature_auroc": [
  {
   "feature": 5,
   "name": "f5",
   "auroc": 0.3359
  },
  {
   "feature": 8,
   "name": "f8",
   "auroc": 0.3995
  },
  {
   "feature": 21,
   "name": "f21",
   "auroc": 0.597
  },
  {
   "feature": 20,
   "name": "f20",
   "auroc": 0.5941
  },
  {
   "feature": 2,
   "name": "f2",
   "auroc": 0.4116
  }
 ],
 "depth2_tree_auprc": {
  "f5": 0.2203,
  "f8": 0.192,
  "f21": 0.2113
 },
 "prevalence": 0.1453,
 "flagged_features": [],
 "flagged_names": []
}
```

### 2. Duplicate nodes: OK
no duplicate feature vectors among labelled nodes.

```json
{
 "share_in_duplicate_groups": 0.0,
 "duplicate_groups": 0,
 "groups_with_conflicting_labels": 0
}
```

### 3. Temporal split: SKIPPED
no time attribute given (--time).

```json
{}
```

### 4. Entity overlap: SKIPPED
no entity attribute given (--group).

```json
{}
```

### 5. Selection on the test set: OK
choosing on the test set would add +0.000 AUPRC and +0.002 macro-F1.

*This measures how much a paper could gain by picking hyperparameters, epochs or thresholds on test data. It does not show that any paper did; check each method's code.*

```json
{
 "auprc_gain_from_choosing_model_on_test": {
  "mean": 0.0,
  "sd": 0.0
 },
 "macro_f1_gain_from_choosing_threshold_on_test": {
  "mean": 0.0021,
  "sd": 0.0018
 },
 "grid_size": 6
}
```

### 6. Graph value (diagnostic): INFO
neighbour features add +0.015 (random split) AUPRC.

*RF-Graph = random forest on own features plus the mean of neighbours' features (all nodes, as in GADBench). A diagnostic, not a leak test: it shows whether conclusions about graph structure change once leaks are removed or the split is made realistic.*

```json
{
 "random": {
  "as released": {
   "rf_auprc": {
    "mean": 0.7145,
    "sd": 0.004
   },
   "rf_graph_auprc": {
    "mean": 0.7299,
    "sd": 0.0026
   },
   "graph_advantage": 0.0154
  }
 }
}
```

## Thresholds (fixed before the audit)

| Name | Value |
|---|---|
| single_feature_auroc_hi | 0.85 |
| single_feature_auroc_lo | 0.15 |
| single_feature_tree_auprc | 0.6 |
| unique_auprc_drop | 0.05 |
| duplicate_auprc_gap | 0.05 |
| entity_auprc_gap | 0.05 |
| temporal_auprc_gap | 0.1 |
| selection_gap | 0.02 |

Model checks use a random forest (100 trees) with a stratified 40/20/40 split; the scaler is fitted on training nodes only. AUPRC is reported because fraud labels are rare.