# Leakage audit: ellipticpp_wallets_nofuture.npz

822,942 nodes, 2,822,983 edges, 52 features, 265,354 labelled (prevalence 5.38%); audited 200,000 labelled nodes over seeds [0, 1, 2, 3, 4, 5, 6, 7, 8, 9].

| Check | Status | Result |
|---|---|---|
| 1. Label-proxy feature | **OK** | no single feature reproduces the label (best AUROC 0.745) |
| 2. Duplicate nodes | **OK** | 13.2% of labelled nodes share a feature vector; random split inflates AUPRC by +0.002 |
| 3. Temporal split | **FLAG** | random split scores +0.772 AUPRC above train-on-past / test-on-future |
| 4. Entity overlap | **SKIPPED** | no entity attribute given (--group) |
| 5. Selection on the test set | **OK** | choosing on the test set would add +0.000 AUPRC and +0.001 macro-F1 |
| 6. Graph value (diagnostic) | **INFO** | neighbour features add +0.038 [+0.037, +0.040] (random split), +0.052 [+0.039, +0.065] (temporal split) AUPRC (95% CI over splits) |

## Details

### 1. Label-proxy feature: OK
no single feature reproduces the label (best AUROC 0.745).

```json
{
 "top_single_feature_auroc": [
  {
   "feature": 26,
   "name": "fees_as_share_total",
   "auroc": 0.7447
  },
  {
   "feature": 28,
   "name": "fees_as_share_max",
   "auroc": 0.7351
  },
  {
   "feature": 4,
   "name": "first_sent_block",
   "auroc": 0.7343
  },
  {
   "feature": 33,
   "name": "blocks_btwn_txs_max",
   "auroc": 0.7234
  },
  {
   "feature": 3,
   "name": "lifetime_in_blocks",
   "auroc": 0.7234
  }
 ],
 "depth2_tree_auprc": {
  "fees_as_share_total": 0.0918,
  "fees_as_share_max": 0.0787,
  "first_sent_block": 0.1496
 },
 "prevalence": 0.0538,
 "flagged_features": [],
 "flagged_names": []
}
```

### 2. Duplicate nodes: OK
13.2% of labelled nodes share a feature vector; random split inflates AUPRC by +0.002.

```json
{
 "share_in_duplicate_groups": 0.1321,
 "duplicate_groups": 7867,
 "groups_with_conflicting_labels": 0,
 "rf_auprc_random": {
  "mean": 0.9131,
  "sd": 0.003,
  "ci95": [
   0.911,
   0.9153
  ],
  "n": 10,
  "values": [
   0.9167,
   0.9133,
   0.9124,
   0.9087,
   0.9158,
   0.9119,
   0.9124,
   0.9133,
   0.9178,
   0.9089
  ]
 },
 "rf_auprc_duplicates_grouped": {
  "mean": 0.9116,
  "sd": 0.0037,
  "ci95": [
   0.9089,
   0.9142
  ],
  "n": 10,
  "values": [
   0.9083,
   0.9122,
   0.9084,
   0.9094,
   0.9092,
   0.9074,
   0.9173,
   0.9178,
   0.9131,
   0.9125
  ]
 },
 "auprc_gap": 0.0016,
 "auprc_gap_paired": {
  "mean": 0.0016,
  "sd": 0.0048,
  "ci95": [
   -0.0019,
   0.005
  ],
  "n": 10,
  "values": [
   0.0084,
   0.0011,
   0.004,
   -0.0007,
   0.0066,
   0.0045,
   -0.0048,
   -0.0044,
   0.0047,
   -0.0036
  ]
 }
}
```

### 3. Temporal split: FLAG
random split scores +0.772 AUPRC above train-on-past / test-on-future.

*The gap mixes leakage (future information in training) with genuine drift. Either way, a random split overstates performance on future cases. Compare prevalences: AUPRC moves with them.*

```json
{
 "rf_auprc_random": {
  "mean": 0.9131,
  "sd": 0.003,
  "ci95": [
   0.911,
   0.9153
  ],
  "n": 10,
  "values": [
   0.9167,
   0.9133,
   0.9124,
   0.9087,
   0.9158,
   0.9119,
   0.9124,
   0.9133,
   0.9178,
   0.9089
  ]
 },
 "rf_auprc_temporal": {
  "mean": 0.1413,
  "sd": 0.0169,
  "ci95": [
   0.1292,
   0.1534
  ],
  "n": 10,
  "values": [
   0.172,
   0.1329,
   0.1547,
   0.1291,
   0.1245,
   0.1426,
   0.155,
   0.1426,
   0.1139,
   0.1457
  ]
 },
 "auprc_gap": 0.7718,
 "auprc_gap_paired": {
  "mean": 0.7718,
  "sd": 0.0175,
  "ci95": [
   0.7593,
   0.7844
  ],
  "n": 10,
  "values": [
   0.7447,
   0.7804,
   0.7577,
   0.7796,
   0.7913,
   0.7692,
   0.7575,
   0.7708,
   0.8039,
   0.7632
  ]
 },
 "temporal_split": {
  "test_nodes": 83127,
  "test_positives": 4903
 },
 "temporal_test_prevalence": 0.059,
 "random_test_prevalence": 0.0538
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
  "mean": 0.0009,
  "sd": 0.0008,
  "ci95": [
   0.0003,
   0.0015
  ],
  "n": 10,
  "values": [
   0.0005,
   0.0002,
   0.0007,
   0.0001,
   0.0005,
   0.0006,
   0.0014,
   0.0024,
   0.0003,
   0.002
  ]
 },
 "grid_size": 6,
 "flag_rule": "lower 95% bound of the larger gain >= selection_gap"
}
```

### 6. Graph value (diagnostic): INFO
neighbour features add +0.038 [+0.037, +0.040] (random split), +0.052 [+0.039, +0.065] (temporal split) AUPRC (95% CI over splits).

*All variants use the same labelled nodes, the same splits and the same random-forest settings; only the information given changes. Neighbour means and topology are computed over the whole graph (transductive: test nodes' features and edges are visible, their labels are not), as in GADBench. With --gnn, a 2-layer GraphSAGE-style GNN is compared with an identical MLP. A diagnostic, not a leak test.*

```json
{
 "random": {
  "as released": {
   "own_features": {
    "mean": 0.9131,
    "sd": 0.003,
    "ci95": [
     0.911,
     0.9153
    ],
    "n": 10,
    "values": [
     0.9167,
     0.9133,
     0.9124,
     0.9087,
     0.9158,
     0.9119,
     0.9124,
     0.9133,
     0.9178,
     0.9089
    ]
   },
   "neighbour_features_only": {
    "mean": 0.9372,
    "sd": 0.0021,
    "ci95": [
     0.9357,
     0.9387
    ],
    "n": 10,
    "values": [
     0.9398,
     0.9354,
     0.9334,
     0.937,
     0.9373,
     0.9357,
     0.9366,
     0.9381,
     0.9396,
     0.9393
    ]
   },
   "own_plus_neighbour": {
    "mean": 0.9514,
    "sd": 0.0021,
    "ci95": [
     0.9499,
     0.9528
    ],
    "n": 10,
    "values": [
     0.9551,
     0.9494,
     0.9509,
     0.948,
     0.9535,
     0.9501,
     0.9519,
     0.9516,
     0.9526,
     0.9504
    ]
   },
   "own_plus_neighbour_plus_topology": {
    "mean": 0.9532,
    "sd": 0.0022,
    "ci95": [
     0.9517,
     0.9548
    ],
    "n": 10,
    "values": [
     0.9564,
     0.9509,
     0.9542,
     0.95,
     0.9549,
     0.9506,
     0.9546,
     0.9531,
     0.9551,
     0.9527
    ]
   },
   "topology_only": {
    "mean": 0.6729,
    "sd": 0.0054,
    "ci95": [
     0.669,
     0.6767
    ],
    "n": 10,
    "values": [
     0.6809,
     0.6672,
     0.6729,
     0.672,
     0.6673,
     0.6694,
     0.682,
     0.6674,
     0.6744,
     0.6753
    ]
   },
   "graph_advantage": 0.0382,
   "graph_advantage_paired": {
    "mean": 0.0382,
    "sd": 0.0018,
    "ci95": [
     0.0369,
     0.0395
    ],
    "n": 10,
    "values": [
     0.0384,
     0.0361,
     0.0385,
     0.0393,
     0.0377,
     0.0382,
     0.0394,
     0.0383,
     0.0348,
     0.0415
    ]
   },
   "split_sizes": {
    "test_nodes": 80000,
    "test_positives": 4301
   },
   "rf_auprc": {
    "mean": 0.9131,
    "sd": 0.003,
    "ci95": [
     0.911,
     0.9153
    ],
    "n": 10,
    "values": [
     0.9167,
     0.9133,
     0.9124,
     0.9087,
     0.9158,
     0.9119,
     0.9124,
     0.9133,
     0.9178,
     0.9089
    ]
   },
   "rf_graph_auprc": {
    "mean": 0.9514,
    "sd": 0.0021,
    "ci95": [
     0.9499,
     0.9528
    ],
    "n": 10,
    "values": [
     0.9551,
     0.9494,
     0.9509,
     0.948,
     0.9535,
     0.9501,
     0.9519,
     0.9516,
     0.9526,
     0.9504
    ]
   }
  }
 },
 "temporal": {
  "as released": {
   "own_features": {
    "mean": 0.1413,
    "sd": 0.0169,
    "ci95": [
     0.1292,
     0.1534
    ],
    "n": 10,
    "values": [
     0.172,
     0.1329,
     0.1547,
     0.1291,
     0.1245,
     0.1426,
     0.155,
     0.1426,
     0.1139,
     0.1457
    ]
   },
   "neighbour_features_only": {
    "mean": 0.2664,
    "sd": 0.0211,
    "ci95": [
     0.2513,
     0.2816
    ],
    "n": 10,
    "values": [
     0.3003,
     0.2518,
     0.2521,
     0.248,
     0.2569,
     0.2672,
     0.2802,
     0.3035,
     0.2477,
     0.2568
    ]
   },
   "own_plus_neighbour": {
    "mean": 0.1931,
    "sd": 0.0086,
    "ci95": [
     0.1869,
     0.1993
    ],
    "n": 10,
    "values": [
     0.1986,
     0.197,
     0.1997,
     0.1867,
     0.206,
     0.1968,
     0.192,
     0.1752,
     0.1877,
     0.1911
    ]
   },
   "own_plus_neighbour_plus_topology": {
    "mean": 0.2039,
    "sd": 0.0184,
    "ci95": [
     0.1907,
     0.2171
    ],
    "n": 10,
    "values": [
     0.1961,
     0.1863,
     0.1773,
     0.2149,
     0.2182,
     0.2237,
     0.2136,
     0.2021,
     0.2273,
     0.1793
    ]
   },
   "topology_only": {
    "mean": 0.0817,
    "sd": 0.001,
    "ci95": [
     0.081,
     0.0825
    ],
    "n": 10,
    "values": [
     0.0813,
     0.0818,
     0.0822,
     0.0808,
     0.0817,
     0.081,
     0.0815,
     0.0843,
     0.0818,
     0.081
    ]
   },
   "graph_advantage": 0.0518,
   "graph_advantage_paired": {
    "mean": 0.0518,
    "sd": 0.0178,
    "ci95": [
     0.039,
     0.0646
    ],
    "n": 10,
    "values": [
     0.0266,
     0.0641,
     0.045,
     0.0576,
     0.0815,
     0.0542,
     0.037,
     0.0327,
     0.0738,
     0.0454
    ]
   },
   "split_sizes": {
    "test_nodes": 83127,
    "test_positives": 4903
   },
   "rf_auprc": {
    "mean": 0.1413,
    "sd": 0.0169,
    "ci95": [
     0.1292,
     0.1534
    ],
    "n": 10,
    "values": [
     0.172,
     0.1329,
     0.1547,
     0.1291,
     0.1245,
     0.1426,
     0.155,
     0.1426,
     0.1139,
     0.1457
    ]
   },
   "rf_graph_auprc": {
    "mean": 0.1931,
    "sd": 0.0086,
    "ci95": [
     0.1869,
     0.1993
    ],
    "n": 10,
    "values": [
     0.1986,
     0.197,
     0.1997,
     0.1867,
     0.206,
     0.1968,
     0.192,
     0.1752,
     0.1877,
     0.1911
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