# Leakage audit: tsocial_plain.npz

5,781,065 nodes, 146,211,016 edges, 10 features, 5,781,065 labelled (prevalence 3.01%); audited 200,000 labelled nodes over seeds [0, 1, 2].

| Check | Status | Result |
|---|---|---|
| 1. Label-proxy feature | **OK** | no single feature reproduces the label (best AUROC 0.304) |
| 2. Duplicate nodes | **OK** | 7.8% of labelled nodes share a feature vector; random split inflates AUPRC by +0.041 |
| 3. Temporal split | **SKIPPED** | no time attribute given (--time) |
| 4. Entity overlap | **SKIPPED** | no entity attribute given (--group) |
| 5. Selection on the test set | **OK** | choosing on the test set would add +0.000 AUPRC and +0.003 macro-F1 |
| 6. Graph value (diagnostic) | **INFO** | neighbour features add +0.473 AUPRC as released |

## Details

### 1. Label-proxy feature: OK
no single feature reproduces the label (best AUROC 0.304).

```json
{
 "top_single_feature_auroc": [
  {
   "feature": 1,
   "name": "f1",
   "auroc": 0.3039
  },
  {
   "feature": 2,
   "name": "f2",
   "auroc": 0.3351
  },
  {
   "feature": 5,
   "name": "f5",
   "auroc": 0.3501
  },
  {
   "feature": 3,
   "name": "f3",
   "auroc": 0.4027
  },
  {
   "feature": 0,
   "name": "f0",
   "auroc": 0.4445
  }
 ],
 "depth2_tree_auprc": {
  "f1": 0.076,
  "f2": 0.0539,
  "f5": 0.0733
 },
 "prevalence": 0.0301,
 "flagged_features": [],
 "flagged_names": []
}
```

### 2. Duplicate nodes: OK
7.8% of labelled nodes share a feature vector; random split inflates AUPRC by +0.041.

```json
{
 "share_in_duplicate_groups": 0.0778,
 "duplicate_groups": 6816,
 "groups_with_conflicting_labels": 333,
 "rf_auprc_random": {
  "mean": 0.1437,
  "sd": 0.0026
 },
 "rf_auprc_duplicates_grouped": {
  "mean": 0.1029,
  "sd": 0.0015
 },
 "auprc_gap": 0.0408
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
choosing on the test set would add +0.000 AUPRC and +0.003 macro-F1.

*This measures how much a paper could gain by picking hyperparameters, epochs or thresholds on test data. It does not show that any paper did; check each method's code.*

```json
{
 "auprc_gain_from_choosing_model_on_test": {
  "mean": 0.0,
  "sd": 0.0
 },
 "macro_f1_gain_from_choosing_threshold_on_test": {
  "mean": 0.0026,
  "sd": 0.0023
 },
 "grid_size": 6
}
```

### 6. Graph value (diagnostic): INFO
neighbour features add +0.473 AUPRC as released.

*RF-Graph = random forest on own features plus the mean of neighbours' features (all nodes, as in GADBench). A diagnostic, not a leak test: it shows whether conclusions about graph structure change once leaks are removed.*

```json
{
 "split": "random",
 "as released": {
  "rf_auprc": {
   "mean": 0.1437,
   "sd": 0.0026
  },
  "rf_graph_auprc": {
   "mean": 0.6168,
   "sd": 0.0023
  },
  "graph_advantage": 0.4731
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