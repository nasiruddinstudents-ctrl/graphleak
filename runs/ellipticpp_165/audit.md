# Leakage audit: Elliptic++ Dataset

203,769 nodes, 234,355 edges, 165 features, 46,564 labelled (prevalence 9.76%); audited 46,564 labelled nodes over seeds [0, 1, 2, 3, 4, 5, 6, 7, 8, 9].

| Check | Status | Result |
|---|---|---|
| 1. Label-proxy feature | **OK** | no single feature reproduces the label (best AUROC 0.157) |
| 2. Duplicate nodes | **OK** | 0.1% of labelled nodes share a feature vector; random split inflates AUPRC by -0.002 |
| 3. Temporal split | **FLAG** | random split scores +0.195 AUPRC above train-on-past / test-on-future |
| 4. Entity overlap | **SKIPPED** | no entity attribute given (--group) |
| 5. Selection on the test set | **OK** | choosing on the test set would add +0.000 AUPRC and +0.001 macro-F1 |
| 6. Graph value (diagnostic) | **INFO** | neighbour features add -0.002 [-0.002, -0.001] (random split), +0.012 [+0.009, +0.015] (temporal split) AUPRC (95% CI over splits) |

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
0.1% of labelled nodes share a feature vector; random split inflates AUPRC by -0.002.

```json
{
 "share_in_duplicate_groups": 0.0008,
 "duplicate_groups": 11,
 "groups_with_conflicting_labels": 0,
 "rf_auprc_random": {
  "mean": 0.9745,
  "sd": 0.0039,
  "ci95": [
   0.9717,
   0.9773
  ],
  "n": 10,
  "values": [
   0.9685,
   0.9737,
   0.9783,
   0.9689,
   0.9776,
   0.9719,
   0.9744,
   0.9746,
   0.9792,
   0.978
  ]
 },
 "rf_auprc_duplicates_grouped": {
  "mean": 0.977,
  "sd": 0.0018,
  "ci95": [
   0.9757,
   0.9783
  ],
  "n": 10,
  "values": [
   0.9785,
   0.9779,
   0.9769,
   0.9737,
   0.9788,
   0.9778,
   0.9769,
   0.974,
   0.9788,
   0.9766
  ]
 },
 "auprc_gap": -0.0025,
 "auprc_gap_paired": {
  "mean": -0.0025,
  "sd": 0.0037,
  "ci95": [
   -0.0052,
   0.0002
  ],
  "n": 10,
  "values": [
   -0.01,
   -0.0042,
   0.0014,
   -0.0048,
   -0.0012,
   -0.0059,
   -0.0026,
   0.0005,
   0.0004,
   0.0013
  ]
 }
}
```

### 3. Temporal split: FLAG
random split scores +0.195 AUPRC above train-on-past / test-on-future.

*The gap mixes leakage (future information in training) with genuine drift. Either way, a random split overstates performance on future cases. Compare prevalences: AUPRC moves with them.*

```json
{
 "rf_auprc_random": {
  "mean": 0.9745,
  "sd": 0.0039,
  "ci95": [
   0.9717,
   0.9773
  ],
  "n": 10,
  "values": [
   0.9685,
   0.9737,
   0.9783,
   0.9689,
   0.9776,
   0.9719,
   0.9744,
   0.9746,
   0.9792,
   0.978
  ]
 },
 "rf_auprc_temporal": {
  "mean": 0.7797,
  "sd": 0.0017,
  "ci95": [
   0.7785,
   0.781
  ],
  "n": 10,
  "values": [
   0.7798,
   0.7798,
   0.7813,
   0.7766,
   0.7813,
   0.7822,
   0.7804,
   0.7796,
   0.7781,
   0.7781
  ]
 },
 "auprc_gap": 0.1948,
 "auprc_gap_paired": {
  "mean": 0.1948,
  "sd": 0.004,
  "ci95": [
   0.1919,
   0.1976
  ],
  "n": 10,
  "values": [
   0.1886,
   0.194,
   0.197,
   0.1923,
   0.1963,
   0.1896,
   0.194,
   0.1949,
   0.2011,
   0.1998
  ]
 },
 "temporal_split": {
  "test_nodes": 18949,
  "test_positives": 1485
 },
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
  "mean": 0.0002,
  "sd": 0.0004,
  "ci95": [
   -0.0001,
   0.0005
  ],
  "n": 10,
  "values": [
   0.0,
   0.0,
   0.0,
   0.0,
   0.0,
   0.0,
   0.0013,
   0.0,
   0.0,
   0.0005
  ]
 },
 "macro_f1_gain_from_choosing_threshold_on_test": {
  "mean": 0.0008,
  "sd": 0.0013,
  "ci95": [
   -0.0001,
   0.0018
  ],
  "n": 10,
  "values": [
   0.0008,
   0.001,
   0.0,
   0.0044,
   0.0006,
   0.0,
   0.0004,
   0.001,
   0.0,
   0.0
  ]
 },
 "grid_size": 6,
 "flag_rule": "lower 95% bound of the larger gain >= selection_gap"
}
```

### 6. Graph value (diagnostic): INFO
neighbour features add -0.002 [-0.002, -0.001] (random split), +0.012 [+0.009, +0.015] (temporal split) AUPRC (95% CI over splits).

*All variants use the same labelled nodes, the same splits and the same random-forest settings; only the information given changes. Neighbour means and topology are computed over the whole graph (transductive: test nodes' features and edges are visible, their labels are not), as in GADBench. With --gnn, a 2-layer GraphSAGE-style GNN is compared with an identical MLP. A diagnostic, not a leak test.*

```json
{
 "random": {
  "as released": {
   "own_features": {
    "mean": 0.9745,
    "sd": 0.0039,
    "ci95": [
     0.9717,
     0.9773
    ],
    "n": 10,
    "values": [
     0.9685,
     0.9737,
     0.9783,
     0.9689,
     0.9776,
     0.9719,
     0.9744,
     0.9746,
     0.9792,
     0.978
    ]
   },
   "neighbour_features_only": {
    "mean": 0.8651,
    "sd": 0.0075,
    "ci95": [
     0.8597,
     0.8704
    ],
    "n": 10,
    "values": [
     0.8676,
     0.8556,
     0.8745,
     0.8576,
     0.872,
     0.8614,
     0.8632,
     0.8654,
     0.857,
     0.8765
    ]
   },
   "own_plus_neighbour": {
    "mean": 0.973,
    "sd": 0.004,
    "ci95": [
     0.9702,
     0.9759
    ],
    "n": 10,
    "values": [
     0.9666,
     0.9733,
     0.9767,
     0.9668,
     0.9763,
     0.9705,
     0.9722,
     0.9741,
     0.9773,
     0.9763
    ]
   },
   "own_plus_neighbour_plus_topology": {
    "mean": 0.9734,
    "sd": 0.0036,
    "ci95": [
     0.9709,
     0.976
    ],
    "n": 10,
    "values": [
     0.9687,
     0.9734,
     0.9769,
     0.9678,
     0.9771,
     0.9703,
     0.9725,
     0.9736,
     0.9769,
     0.9772
    ]
   },
   "topology_only": {
    "mean": 0.2879,
    "sd": 0.0072,
    "ci95": [
     0.2828,
     0.2931
    ],
    "n": 10,
    "values": [
     0.2915,
     0.2925,
     0.2921,
     0.2949,
     0.2861,
     0.2939,
     0.2721,
     0.2887,
     0.2791,
     0.2885
    ]
   },
   "graph_advantage": -0.0015,
   "graph_advantage_paired": {
    "mean": -0.0015,
    "sd": 0.0006,
    "ci95": [
     -0.0019,
     -0.001
    ],
    "n": 10,
    "values": [
     -0.0019,
     -0.0004,
     -0.0016,
     -0.0021,
     -0.0013,
     -0.0014,
     -0.0022,
     -0.0005,
     -0.0019,
     -0.0016
    ]
   },
   "split_sizes": {
    "test_nodes": 18625,
    "test_positives": 1818
   },
   "rf_auprc": {
    "mean": 0.9745,
    "sd": 0.0039,
    "ci95": [
     0.9717,
     0.9773
    ],
    "n": 10,
    "values": [
     0.9685,
     0.9737,
     0.9783,
     0.9689,
     0.9776,
     0.9719,
     0.9744,
     0.9746,
     0.9792,
     0.978
    ]
   },
   "rf_graph_auprc": {
    "mean": 0.973,
    "sd": 0.004,
    "ci95": [
     0.9702,
     0.9759
    ],
    "n": 10,
    "values": [
     0.9666,
     0.9733,
     0.9767,
     0.9668,
     0.9763,
     0.9705,
     0.9722,
     0.9741,
     0.9773,
     0.9763
    ]
   }
  }
 },
 "temporal": {
  "as released": {
   "own_features": {
    "mean": 0.7797,
    "sd": 0.0017,
    "ci95": [
     0.7785,
     0.781
    ],
    "n": 10,
    "values": [
     0.7798,
     0.7798,
     0.7813,
     0.7766,
     0.7813,
     0.7822,
     0.7804,
     0.7796,
     0.7781,
     0.7781
    ]
   },
   "neighbour_features_only": {
    "mean": 0.5487,
    "sd": 0.011,
    "ci95": [
     0.5408,
     0.5566
    ],
    "n": 10,
    "values": [
     0.5501,
     0.5543,
     0.5528,
     0.5603,
     0.5462,
     0.5501,
     0.5232,
     0.56,
     0.552,
     0.5381
    ]
   },
   "own_plus_neighbour": {
    "mean": 0.7918,
    "sd": 0.0041,
    "ci95": [
     0.7889,
     0.7947
    ],
    "n": 10,
    "values": [
     0.798,
     0.7922,
     0.7917,
     0.7914,
     0.7855,
     0.7952,
     0.7913,
     0.7971,
     0.7871,
     0.7887
    ]
   },
   "own_plus_neighbour_plus_topology": {
    "mean": 0.7914,
    "sd": 0.0034,
    "ci95": [
     0.789,
     0.7938
    ],
    "n": 10,
    "values": [
     0.7938,
     0.789,
     0.7912,
     0.7869,
     0.7856,
     0.7947,
     0.7905,
     0.7948,
     0.7939,
     0.7939
    ]
   },
   "topology_only": {
    "mean": 0.1078,
    "sd": 0.0007,
    "ci95": [
     0.1073,
     0.1083
    ],
    "n": 10,
    "values": [
     0.1067,
     0.1079,
     0.1078,
     0.109,
     0.1078,
     0.1087,
     0.1068,
     0.1075,
     0.1075,
     0.1081
    ]
   },
   "graph_advantage": 0.0121,
   "graph_advantage_paired": {
    "mean": 0.0121,
    "sd": 0.0041,
    "ci95": [
     0.0092,
     0.015
    ],
    "n": 10,
    "values": [
     0.0181,
     0.0125,
     0.0104,
     0.0148,
     0.0043,
     0.0129,
     0.0109,
     0.0175,
     0.009,
     0.0105
    ]
   },
   "split_sizes": {
    "test_nodes": 18949,
    "test_positives": 1485
   },
   "rf_auprc": {
    "mean": 0.7797,
    "sd": 0.0017,
    "ci95": [
     0.7785,
     0.781
    ],
    "n": 10,
    "values": [
     0.7798,
     0.7798,
     0.7813,
     0.7766,
     0.7813,
     0.7822,
     0.7804,
     0.7796,
     0.7781,
     0.7781
    ]
   },
   "rf_graph_auprc": {
    "mean": 0.7918,
    "sd": 0.0041,
    "ci95": [
     0.7889,
     0.7947
    ],
    "n": 10,
    "values": [
     0.798,
     0.7922,
     0.7917,
     0.7914,
     0.7855,
     0.7952,
     0.7913,
     0.7971,
     0.7871,
     0.7887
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