# Leakage audit: YelpChi.mat

45,954 nodes, 7,693,958 edges, 32 features, 45,954 labelled (prevalence 14.53%); audited 45,954 labelled nodes over seeds [0, 1, 2, 3, 4, 5, 6, 7, 8, 9].

| Check | Status | Result |
|---|---|---|
| 1. Label-proxy feature | **OK** | no single feature reproduces the label (best AUROC 0.336) |
| 2. Duplicate nodes | **OK** | no duplicate feature vectors among labelled nodes |
| 3. Temporal split | **SKIPPED** | no time attribute given (--time) |
| 4. Entity overlap | **SKIPPED** | no entity attribute given (--group) |
| 5. Selection on the test set | **OK** | choosing on the test set would add +0.000 AUPRC and +0.001 macro-F1 |
| 6. Graph value (diagnostic) | **INFO** | neighbour features add +0.014 [+0.011, +0.017] (random split) AUPRC (95% CI over splits) |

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
choosing on the test set would add +0.000 AUPRC and +0.001 macro-F1.

*This measures how much a paper could gain by picking hyperparameters, epochs or thresholds on test data. It does not show that any paper did; check each method's code.*

```json
{
 "auprc_gain_from_choosing_model_on_test": {
  "mean": 0.0,
  "sd": 0.0,
  "ci95": [
   0.0,
   0.0
  ],
  "n": 10,
  "values": [
   0.0,
   0.0,
   0.0,
   0.0,
   0.0,
   0.0,
   0.0,
   0.0,
   0.0,
   0.0
  ]
 },
 "macro_f1_gain_from_choosing_threshold_on_test": {
  "mean": 0.0011,
  "sd": 0.0016,
  "ci95": [
   -0.0,
   0.0023
  ],
  "n": 10,
  "values": [
   0.0035,
   0.0028,
   0.0,
   0.0,
   0.0039,
   0.0,
   0.0,
   0.001,
   0.0,
   0.0
  ]
 },
 "grid_size": 6
}
```

### 6. Graph value (diagnostic): INFO
neighbour features add +0.014 [+0.011, +0.017] (random split) AUPRC (95% CI over splits).

*All variants use the same labelled nodes, the same splits and the same random-forest settings; only the information given changes. Neighbour means and topology are computed over the whole graph (transductive: test nodes' features and edges are visible, their labels are not), as in GADBench. With --gnn, a 2-layer GraphSAGE-style GNN is compared with an identical MLP. A diagnostic, not a leak test.*

```json
{
 "random": {
  "as released": {
   "own_features": {
    "mean": 0.7205,
    "sd": 0.0081,
    "ci95": [
     0.7147,
     0.7263
    ],
    "n": 10,
    "values": [
     0.7168,
     0.7169,
     0.71,
     0.7067,
     0.7191,
     0.7317,
     0.7278,
     0.7267,
     0.7248,
     0.7246
    ]
   },
   "neighbour_features_only": {
    "mean": 0.2694,
    "sd": 0.005,
    "ci95": [
     0.2659,
     0.273
    ],
    "n": 10,
    "values": [
     0.274,
     0.2708,
     0.2712,
     0.2619,
     0.2677,
     0.2612,
     0.2772,
     0.2709,
     0.2675,
     0.2719
    ]
   },
   "own_plus_neighbour": {
    "mean": 0.7345,
    "sd": 0.0069,
    "ci95": [
     0.7295,
     0.7395
    ],
    "n": 10,
    "values": [
     0.7309,
     0.7318,
     0.727,
     0.7252,
     0.7315,
     0.7424,
     0.7478,
     0.7389,
     0.7334,
     0.7363
    ]
   },
   "own_plus_neighbour_plus_topology": {
    "mean": 0.7436,
    "sd": 0.0074,
    "ci95": [
     0.7383,
     0.7489
    ],
    "n": 10,
    "values": [
     0.7427,
     0.7464,
     0.7324,
     0.7332,
     0.7421,
     0.7523,
     0.7552,
     0.7476,
     0.7385,
     0.7457
    ]
   },
   "topology_only": {
    "mean": 0.2497,
    "sd": 0.0036,
    "ci95": [
     0.2471,
     0.2523
    ],
    "n": 10,
    "values": [
     0.2579,
     0.2508,
     0.2514,
     0.2454,
     0.2501,
     0.2457,
     0.2501,
     0.2472,
     0.2473,
     0.251
    ]
   },
   "graph_advantage": 0.014,
   "graph_advantage_paired": {
    "mean": 0.014,
    "sd": 0.0036,
    "ci95": [
     0.0114,
     0.0166
    ],
    "n": 10,
    "values": [
     0.0141,
     0.0149,
     0.017,
     0.0185,
     0.0124,
     0.0107,
     0.02,
     0.0122,
     0.0085,
     0.0116
    ]
   },
   "split_sizes": {
    "test_nodes": 18381,
    "test_positives": 2670
   },
   "rf_auprc": {
    "mean": 0.7205,
    "sd": 0.0081,
    "ci95": [
     0.7147,
     0.7263
    ],
    "n": 10,
    "values": [
     0.7168,
     0.7169,
     0.71,
     0.7067,
     0.7191,
     0.7317,
     0.7278,
     0.7267,
     0.7248,
     0.7246
    ]
   },
   "rf_graph_auprc": {
    "mean": 0.7345,
    "sd": 0.0069,
    "ci95": [
     0.7295,
     0.7395
    ],
    "n": 10,
    "values": [
     0.7309,
     0.7318,
     0.727,
     0.7252,
     0.7315,
     0.7424,
     0.7478,
     0.7389,
     0.7334,
     0.7363
    ]
   }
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