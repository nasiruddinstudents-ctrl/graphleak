# Leakage audit: Amazon.mat

11,944 nodes, 8,796,784 edges, 25 features, 8,639 labelled (prevalence 9.50%); audited 8,639 labelled nodes over seeds [0, 1, 2].

| Check | Status | Result |
|---|---|---|
| 1. Label-proxy feature | **FLAG** | 4 feature(s) nearly reproduce the label (f13, f15, f18, f19); removing them costs a random forest 0.430 AUPRC. Unique information sits in f19; f13, f15, f18 are strong but replaceable |
| 2. Duplicate nodes | **OK** | 6.4% of labelled nodes share a feature vector; random split inflates AUPRC by +0.012 |
| 3. Temporal split | **SKIPPED** | no time attribute given (--time) |
| 4. Entity overlap | **SKIPPED** | no entity attribute given (--group) |
| 5. Selection on the test set | **OK** | choosing on the test set would add +0.003 AUPRC and +0.001 macro-F1 |
| 6. Graph value (diagnostic) | **INFO** | neighbour features add +0.001 (random split; +0.124 with flagged unique features removed) [GNN vs MLP: +0.003 -> +0.072] AUPRC |

## Details

### 1. Label-proxy feature: FLAG
4 feature(s) nearly reproduce the label (f13, f15, f18, f19); removing them costs a random forest 0.430 AUPRC. Unique information sits in f19; f13, f15, f18 are strong but replaceable.

*A flag is a candidate, not proof. Check how each flagged feature was built: if it is computed from the same source as the label (or after the label event), it is a leak; if it is a genuine pre-label signal, it is not.*

```json
{
 "top_single_feature_auroc": [
  {
   "feature": 19,
   "name": "f19",
   "auroc": 0.8826
  },
  {
   "feature": 18,
   "name": "f18",
   "auroc": 0.13
  },
  {
   "feature": 15,
   "name": "f15",
   "auroc": 0.1338
  },
  {
   "feature": 13,
   "name": "f13",
   "auroc": 0.148
  },
  {
   "feature": 16,
   "name": "f16",
   "auroc": 0.1622
  }
 ],
 "depth2_tree_auprc": {
  "f19": 0.7905,
  "f18": 0.4268,
  "f15": 0.4204
 },
 "prevalence": 0.095,
 "flagged_features": [
  13,
  15,
  18,
  19
 ],
 "flagged_names": [
  "f13",
  "f15",
  "f18",
  "f19"
 ],
 "rf_auprc_all_features": {
  "mean": 0.9102,
  "sd": 0.0146
 },
 "rf_auprc_without_flagged": {
  "mean": 0.4801,
  "sd": 0.0072
 },
 "auprc_drop_without_flagged": 0.4302,
 "auprc_drop_removing_each_alone": {
  "f13": 0.0007,
  "f15": 0.0024,
  "f18": 0.0007,
  "f19": 0.4241
 },
 "unique_features": [
  19
 ],
 "unique_names": [
  "f19"
 ]
}
```

### 2. Duplicate nodes: OK
6.4% of labelled nodes share a feature vector; random split inflates AUPRC by +0.012.

```json
{
 "share_in_duplicate_groups": 0.0638,
 "duplicate_groups": 258,
 "groups_with_conflicting_labels": 0,
 "rf_auprc_random": {
  "mean": 0.9102,
  "sd": 0.0146
 },
 "rf_auprc_duplicates_grouped": {
  "mean": 0.8981,
  "sd": 0.0112
 },
 "auprc_gap": 0.0121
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
choosing on the test set would add +0.003 AUPRC and +0.001 macro-F1.

*This measures how much a paper could gain by picking hyperparameters, epochs or thresholds on test data. It does not show that any paper did; check each method's code.*

```json
{
 "auprc_gain_from_choosing_model_on_test": {
  "mean": 0.0032,
  "sd": 0.0053
 },
 "macro_f1_gain_from_choosing_threshold_on_test": {
  "mean": 0.001,
  "sd": 0.0006
 },
 "grid_size": 6
}
```

### 6. Graph value (diagnostic): INFO
neighbour features add +0.001 (random split; +0.124 with flagged unique features removed) [GNN vs MLP: +0.003 -> +0.072] AUPRC.

*RF-Graph = random forest on own features plus the mean of neighbours' features (all nodes, as in GADBench). With --gnn, a 2-layer GraphSAGE-style GNN is compared with an identical MLP (same width, training and early stopping). A diagnostic, not a leak test: it shows whether conclusions about graph structure change once leaks are removed or the split is made realistic.*

```json
{
 "random": {
  "as released": {
   "rf_auprc": {
    "mean": 0.9102,
    "sd": 0.0146
   },
   "rf_graph_auprc": {
    "mean": 0.9108,
    "sd": 0.0107
   },
   "graph_advantage": 0.0006,
   "gnn_auprc": {
    "mean": 0.901,
    "sd": 0.0059
   },
   "mlp_auprc": {
    "mean": 0.8985,
    "sd": 0.0137
   },
   "gnn_advantage": 0.0025
  },
  "flagged unique features removed": {
   "rf_auprc": {
    "mean": 0.4861,
    "sd": 0.0097
   },
   "rf_graph_auprc": {
    "mean": 0.61,
    "sd": 0.0208
   },
   "graph_advantage": 0.1238,
   "gnn_auprc": {
    "mean": 0.5946,
    "sd": 0.0402
   },
   "mlp_auprc": {
    "mean": 0.5228,
    "sd": 0.0169
   },
   "gnn_advantage": 0.0718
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