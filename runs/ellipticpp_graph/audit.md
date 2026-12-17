# Leakage audit: Elliptic++ Dataset

203,769 nodes, 234,355 edges, 165 features, 46,564 labelled (prevalence 9.76%); audited 46,564 labelled nodes over seeds [0, 1, 2].

| Check | Status | Result |
|---|---|---|
| 6. Graph value (diagnostic) | **INFO** | neighbour features add -0.001 (random split), +0.014 (temporal split) AUPRC |

## Details

### 6. Graph value (diagnostic): INFO
neighbour features add -0.001 (random split), +0.014 (temporal split) AUPRC.

*RF-Graph = random forest on own features plus the mean of neighbours' features (all nodes, as in GADBench). A diagnostic, not a leak test: it shows whether conclusions about graph structure change once leaks are removed or the split is made realistic.*

```json
{
 "random": {
  "as released": {
   "rf_auprc": {
    "mean": 0.9735,
    "sd": 0.0049
   },
   "rf_graph_auprc": {
    "mean": 0.9722,
    "sd": 0.0052
   },
   "graph_advantage": -0.0013
  }
 },
 "temporal": {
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