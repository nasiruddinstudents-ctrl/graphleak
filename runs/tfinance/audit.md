# Leakage audit: tfinance_plain.npz

39,357 nodes, 42,445,086 edges, 10 features, 39,357 labelled (prevalence 4.58%); audited 39,357 labelled nodes over seeds [0, 1, 2].

| Check | Status | Result |
|---|---|---|
| 1. Label-proxy feature | **FLAG** | 6 feature(s) nearly reproduce the label (f1, f2, f4, f5, f6, f7); removing them costs a random forest 0.304 AUPRC |
| 2. Duplicate nodes | **OK** | 0.1% of labelled nodes share a feature vector; random split inflates AUPRC by +0.006 |
| 3. Temporal split | **SKIPPED** | no time attribute given (--time) |
| 4. Entity overlap | **SKIPPED** | no entity attribute given (--group) |
| 5. Selection on the test set | **OK** | choosing on the test set would add +0.000 AUPRC and +0.005 macro-F1 |
| 6. Graph value (diagnostic) | **INFO** | neighbour features add +0.068 AUPRC as released, +0.251 with flagged unique features removed |

## Details

### 1. Label-proxy feature: FLAG
6 feature(s) nearly reproduce the label (f1, f2, f4, f5, f6, f7); removing them costs a random forest 0.304 AUPRC.

*A flag is a candidate, not proof. Check how each flagged feature was built: if it is computed from the same source as the label (or after the label event), it is a leak; if it is a genuine pre-label signal, it is not.*

```json
{
 "top_single_feature_auroc": [
  {
   "feature": 7,
   "name": "f7",
   "auroc": 0.0791
  },
  {
   "feature": 5,
   "name": "f5",
   "auroc": 0.0817
  },
  {
   "feature": 1,
   "name": "f1",
   "auroc": 0.0843
  },
  {
   "feature": 2,
   "name": "f2",
   "auroc": 0.1035
  },
  {
   "feature": 4,
   "name": "f4",
   "auroc": 0.1462
  }
 ],
 "depth2_tree_auprc": {
  "f7": 0.3873,
  "f5": 0.4608,
  "f1": 0.6267
 },
 "prevalence": 0.0458,
 "flagged_features": [
  1,
  2,
  4,
  5,
  6,
  7
 ],
 "flagged_names": [
  "f1",
  "f2",
  "f4",
  "f5",
  "f6",
  "f7"
 ],
 "rf_auprc_all_features": {
  "mean": 0.815,
  "sd": 0.0075
 },
 "rf_auprc_without_flagged": {
  "mean": 0.5114,
  "sd": 0.0079
 },
 "auprc_drop_without_flagged": 0.3036,
 "auprc_drop_removing_each_alone": {
  "f1": 0.0307,
  "f2": 0.018,
  "f4": 0.0009,
  "f5": 0.0002,
  "f6": 0.0042,
  "f7": 0.001
 },
 "unique_features": [],
 "unique_names": []
}
```

### 2. Duplicate nodes: OK
0.1% of labelled nodes share a feature vector; random split inflates AUPRC by +0.006.

```json
{
 "share_in_duplicate_groups": 0.0011,
 "duplicate_groups": 19,
 "groups_with_conflicting_labels": 0,
 "rf_auprc_random": {
  "mean": 0.815,
  "sd": 0.0075
 },
 "rf_auprc_duplicates_grouped": {
  "mean": 0.8093,
  "sd": 0.0138
 },
 "auprc_gap": 0.0057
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
choosing on the test set would add +0.000 AUPRC and +0.005 macro-F1.

*This measures how much a paper could gain by picking hyperparameters, epochs or thresholds on test data. It does not show that any paper did; check each method's code.*

```json
{
 "auprc_gain_from_choosing_model_on_test": {
  "mean": 0.0003,
  "sd": 0.0005
 },
 "macro_f1_gain_from_choosing_threshold_on_test": {
  "mean": 0.0048,
  "sd": 0.0014
 },
 "grid_size": 6
}
```

### 6. Graph value (diagnostic): INFO
neighbour features add +0.068 AUPRC as released, +0.251 with flagged unique features removed.

*RF-Graph = random forest on own features plus the mean of neighbours' features (all nodes, as in GADBench). A diagnostic, not a leak test: it shows whether conclusions about graph structure change once leaks are removed.*

```json
{
 "split": "random",
 "as released": {
  "rf_auprc": {
   "mean": 0.815,
   "sd": 0.0075
  },
  "rf_graph_auprc": {
   "mean": 0.8826,
   "sd": 0.0157
  },
  "graph_advantage": 0.0676
 },
 "flagged unique features removed": {
  "rf_auprc": {
   "mean": 0.5114,
   "sd": 0.0079
  },
  "rf_graph_auprc": {
   "mean": 0.7623,
   "sd": 0.0184
  },
  "graph_advantage": 0.251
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