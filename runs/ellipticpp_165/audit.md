# Leakage audit: Elliptic++ Dataset

203,769 nodes, 234,355 edges, 165 features, 46,564 labelled (prevalence 9.76%); audited 46,564 labelled nodes over seeds [0, 1, 2].

| Check | Status | Result |
|---|---|---|
| 1. Label-proxy feature | **OK** | no single feature reproduces the label (best AUROC 0.157) |
| 2. Duplicate nodes | **OK** | 0.1% of labelled nodes share a feature vector; random split inflates AUPRC by -0.004 |
| 3. Temporal split | **FLAG** | random split scores +0.193 AUPRC above train-on-past / test-on-future |
| 4. Entity overlap | **SKIPPED** | no entity attribute given (--group) |
| 5. Selection on the test set | **OK** | choosing on the test set would add +0.000 AUPRC and +0.001 macro-F1 |
| 6. Graph value (diagnostic) | **INFO** | neighbour features add +0.014 AUPRC as released |

## Details

### 1. Label-proxy feature: OK
no single feature reproduces the label (best AUROC 0.157).

```json
{
 "top_single_feature_auroc": [
  {
   "feature": 89,
   "name": "Local_feature_90",
   "auroc": 0.1569
  },
  {
   "feature": 52,
   "name": "Local_feature_53",
   "auroc": 0.1643
  },
  {
   "feature": 54,
   "name": "Local_feature_55",
   "auroc": 0.1757
  },
  {
   "feature": 4,
   "name": "Local_feature_5",
   "auroc": 0.1783
  },
  {
   "feature": 13,
   "name": "Local_feature_14",
   "auroc": 0.1784
  }
 ],
 "depth2_tree_auprc": {
  "Local_feature_90": 0.3776,
  "Local_feature_53": 0.3057,
  "Local_feature_55": 0.301
 },
 "prevalence": 0.0976,
 "flagged_features": [],
 "flagged_names": []
}
```

### 2. Duplicate nodes: OK
0.1% of labelled nodes share a feature vector; random split inflates AUPRC by -0.004.

```json
{
 "share_in_duplicate_groups": 0.0008,
 "duplicate_groups": 11,
 "groups_with_conflicting_labels": 0,
 "rf_auprc_random": {
  "mean": 0.9735,
  "sd": 0.0049
 },
 "rf_auprc_duplicates_grouped": {
  "mean": 0.9778,
  "sd": 0.0008
 },
 "auprc_gap": -0.0043
}
```

### 3. Temporal split: FLAG
random split scores +0.193 AUPRC above train-on-past / test-on-future.

*The gap mixes leakage (future information in training) with genuine drift. Either way, a random split overstates performance on future cases. Compare prevalences: AUPRC moves with them.*

```json
{
 "rf_auprc_random": {
  "mean": 0.9735,
  "sd": 0.0049
 },
 "rf_auprc_temporal": {
  "mean": 0.7803,
  "sd": 0.0009
 },
 "auprc_gap": 0.1932,
 "temporal_test_prevalence": 0.0784,
 "random_test_prevalence": 0.0976
}
```

### 4. Entity overlap: SKIPPED
no entity attribute given (--group).

```json
{}
```

### 5. Selection on the test set: OK
choosing on the test set would add +0.000 AUPRC and +0.001 macro-F1.

*This measures how much a paper could gain by picking hyperparameters, epochs or thresholds on test data. It does not show that any paper did; check each method's code.*

```json
{
 "auprc_gain_from_choosing_model_on_test": {
  "mean": 0.0,
  "sd": 0.0
 },
 "macro_f1_gain_from_choosing_threshold_on_test": {
  "mean": 0.0006,
  "sd": 0.0005
 },
 "grid_size": 6
}
```

### 6. Graph value (diagnostic): INFO
neighbour features add +0.014 AUPRC as released.

*RF-Graph = random forest on own features plus the mean of neighbours' features (all nodes, as in GADBench). A diagnostic, not a leak test: it shows whether conclusions about graph structure change once leaks are removed.*

```json
{
 "split": "temporal",
 "as released": {
  "rf_auprc": {
   "mean": 0.7803,
   "sd": 0.0009
  },
  "rf_graph_auprc": {
   "mean": 0.794,
   "sd": 0.0035
  },
  "graph_advantage": 0.0137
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