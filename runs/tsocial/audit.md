# Leakage audit: tsocial_plain.npz

5,781,065 nodes, 146,211,016 edges, 10 features, 5,781,065 labelled (prevalence 3.01%); audited 200,000 labelled nodes over seeds [0, 1, 2, 3, 4, 5, 6, 7, 8, 9].

| Check | Status | Result |
|---|---|---|
| 1. Label-proxy feature | **OK** | no single feature reproduces the label (best AUROC 0.304) |
| 2. Duplicate nodes | **OK** | 7.8% of labelled nodes share a feature vector; random split inflates AUPRC by +0.041 |
| 3. Temporal split | **SKIPPED** | no time attribute given (--time) |
| 4. Entity overlap | **SKIPPED** | no entity attribute given (--group) |
| 5. Selection on the test set | **OK** | choosing on the test set would add +0.002 AUPRC and +0.002 macro-F1 |
| 6. Graph value (diagnostic) | **INFO** | neighbour features add +0.470 [+0.466, +0.474] (random split) AUPRC (95% CI over splits) |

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
  "mean": 0.144,
  "sd": 0.0029,
  "ci95": [
   0.1419,
   0.1461
  ],
  "n": 10,
  "values": [
   0.1429,
   0.1466,
   0.1417,
   0.1418,
   0.1481,
   0.145,
   0.1443,
   0.1463,
   0.1382,
   0.1452
  ]
 },
 "rf_auprc_duplicates_grouped": {
  "mean": 0.1029,
  "sd": 0.0022,
  "ci95": [
   0.1014,
   0.1045
  ],
  "n": 10,
  "values": [
   0.1017,
   0.1023,
   0.1046,
   0.1027,
   0.1002,
   0.1042,
   0.1079,
   0.1019,
   0.1021,
   0.1016
  ]
 },
 "auprc_gap": 0.0411,
 "auprc_gap_paired": {
  "mean": 0.0411,
  "sd": 0.004,
  "ci95": [
   0.0382,
   0.0439
  ],
  "n": 10,
  "values": [
   0.0411,
   0.0443,
   0.0371,
   0.0391,
   0.0479,
   0.0408,
   0.0364,
   0.0443,
   0.0361,
   0.0436
  ]
 }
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
choosing on the test set would add +0.002 AUPRC and +0.002 macro-F1.

*This measures how much a paper could gain by picking hyperparameters, epochs or thresholds on test data. It does not show that any paper did; check each method's code.*

```json
{
 "auprc_gain_from_choosing_model_on_test": {
  "mean": 0.0015,
  "sd": 0.0024,
  "ci95": [
   -0.0002,
   0.0033
  ],
  "n": 10,
  "values": [
   0.0,
   0.0,
   0.0,
   0.0067,
   0.0,
   0.0,
   0.0048,
   0.0008,
   0.0032,
   0.0
  ]
 },
 "macro_f1_gain_from_choosing_threshold_on_test": {
  "mean": 0.002,
  "sd": 0.0013,
  "ci95": [
   0.001,
   0.0029
  ],
  "n": 10,
  "values": [
   0.0052,
   0.0011,
   0.0015,
   0.0021,
   0.0012,
   0.0026,
   0.0017,
   0.0017,
   0.0004,
   0.0025
  ]
 },
 "grid_size": 6,
 "flag_rule": "lower 95% bound of the larger gain >= selection_gap"
}
```

### 6. Graph value (diagnostic): INFO
neighbour features add +0.470 [+0.466, +0.474] (random split) AUPRC (95% CI over splits).

*All variants use the same labelled nodes, the same splits and the same random-forest settings; only the information given changes. Neighbour means and topology are computed over the whole graph (transductive: test nodes' features and edges are visible, their labels are not), as in GADBench. With --gnn, a 2-layer GraphSAGE-style GNN is compared with an identical MLP. A diagnostic, not a leak test.*

```json
{
 "random": {
  "as released": {
   "own_features": {
    "mean": 0.144,
    "sd": 0.0029,
    "ci95": [
     0.1419,
     0.1461
    ],
    "n": 10,
    "values": [
     0.1429,
     0.1466,
     0.1417,
     0.1418,
     0.1481,
     0.145,
     0.1443,
     0.1463,
     0.1382,
     0.1452
    ]
   },
   "neighbour_features_only": {
    "mean": 0.6087,
    "sd": 0.0073,
    "ci95": [
     0.6035,
     0.6138
    ],
    "n": 10,
    "values": [
     0.6073,
     0.614,
     0.6092,
     0.5967,
     0.617,
     0.598,
     0.6032,
     0.6151,
     0.6149,
     0.6111
    ]
   },
   "own_plus_neighbour": {
    "mean": 0.6142,
    "sd": 0.0047,
    "ci95": [
     0.6109,
     0.6176
    ],
    "n": 10,
    "values": [
     0.6151,
     0.6194,
     0.6159,
     0.6126,
     0.6083,
     0.6095,
     0.6088,
     0.6169,
     0.6133,
     0.6225
    ]
   },
   "own_plus_neighbour_plus_topology": {
    "mean": 0.8507,
    "sd": 0.004,
    "ci95": [
     0.8478,
     0.8535
    ],
    "n": 10,
    "values": [
     0.8541,
     0.8582,
     0.8512,
     0.8466,
     0.852,
     0.8455,
     0.8483,
     0.8465,
     0.8519,
     0.8521
    ]
   },
   "topology_only": {
    "mean": 0.5827,
    "sd": 0.0078,
    "ci95": [
     0.5771,
     0.5884
    ],
    "n": 10,
    "values": [
     0.585,
     0.5899,
     0.5684,
     0.59,
     0.5782,
     0.5723,
     0.5907,
     0.5825,
     0.5894,
     0.5809
    ]
   },
   "graph_advantage": 0.4702,
   "graph_advantage_paired": {
    "mean": 0.4702,
    "sd": 0.0055,
    "ci95": [
     0.4663,
     0.4741
    ],
    "n": 10,
    "values": [
     0.4723,
     0.4728,
     0.4742,
     0.4708,
     0.4602,
     0.4645,
     0.4645,
     0.4706,
     0.4752,
     0.4773
    ]
   },
   "split_sizes": {
    "test_nodes": 80000,
    "test_positives": 2411
   },
   "rf_auprc": {
    "mean": 0.144,
    "sd": 0.0029,
    "ci95": [
     0.1419,
     0.1461
    ],
    "n": 10,
    "values": [
     0.1429,
     0.1466,
     0.1417,
     0.1418,
     0.1481,
     0.145,
     0.1443,
     0.1463,
     0.1382,
     0.1452
    ]
   },
   "rf_graph_auprc": {
    "mean": 0.6142,
    "sd": 0.0047,
    "ci95": [
     0.6109,
     0.6176
    ],
    "n": 10,
    "values": [
     0.6151,
     0.6194,
     0.6159,
     0.6126,
     0.6083,
     0.6095,
     0.6088,
     0.6169,
     0.6133,
     0.6225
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