# Leakage audit: ellipticpp_wallets.npz

822,942 nodes, 2,822,983 edges, 55 features, 265,354 labelled (prevalence 5.38%); audited 200,000 labelled nodes over seeds [0, 1, 2, 3, 4, 5, 6, 7, 8, 9].

| Check | Status | Result |
|---|---|---|
| 1. Label-proxy feature | **OK** | no single feature reproduces the label (best AUROC 0.745) |
| 2. Duplicate nodes | **OK** | 13.2% of labelled nodes share a feature vector; random split inflates AUPRC by +0.002 |
| 3. Temporal split | **FLAG** | random split scores +0.782 AUPRC above train-on-past / test-on-future |
| 4. Entity overlap | **SKIPPED** | no entity attribute given (--group) |
| 5. Selection on the test set | **OK** | choosing on the test set would add +0.000 AUPRC and +0.001 macro-F1 |
| 6. Graph value (diagnostic) | **INFO** | neighbour features add +0.035 [+0.034, +0.036] (random split), +0.069 [+0.045, +0.092] (temporal split) AUPRC (95% CI over splits) |

## Details

### 1. Label-proxy feature: OK
no single feature reproduces the label (best AUROC 0.745).

```json
{
 "top_single_feature_auroc": [
  {
   "feature": 29,
   "name": "fees_as_share_total",
   "auroc": 0.7447
  },
  {
   "feature": 5,
   "name": "total_txs",
   "auroc": 0.7387
  },
  {
   "feature": 31,
   "name": "fees_as_share_max",
   "auroc": 0.7351
  },
  {
   "feature": 6,
   "name": "first_sent_block",
   "auroc": 0.7343
  },
  {
   "feature": 36,
   "name": "blocks_btwn_txs_max",
   "auroc": 0.7234
  }
 ],
 "depth2_tree_auprc": {
  "fees_as_share_total": 0.0918,
  "total_txs": 0.1578,
  "fees_as_share_max": 0.0787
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
  "mean": 0.9167,
  "sd": 0.0029,
  "ci95": [
   0.9146,
   0.9188
  ],
  "n": 10,
  "values": [
   0.9205,
   0.916,
   0.9163,
   0.912,
   0.9191,
   0.9153,
   0.9169,
   0.9172,
   0.921,
   0.9131
  ]
 },
 "rf_auprc_duplicates_grouped": {
  "mean": 0.9147,
  "sd": 0.0036,
  "ci95": [
   0.9121,
   0.9172
  ],
  "n": 10,
  "values": [
   0.9119,
   0.9163,
   0.9124,
   0.9136,
   0.9109,
   0.9107,
   0.92,
   0.9206,
   0.9165,
   0.9137
  ]
 },
 "auprc_gap": 0.0021,
 "auprc_gap_paired": {
  "mean": 0.0021,
  "sd": 0.0045,
  "ci95": [
   -0.0011,
   0.0053
  ],
  "n": 10,
  "values": [
   0.0087,
   -0.0003,
   0.0039,
   -0.0016,
   0.0083,
   0.0046,
   -0.0031,
   -0.0035,
   0.0044,
   -0.0007
  ]
 }
}
```

### 3. Temporal split: FLAG
random split scores +0.782 AUPRC above train-on-past / test-on-future.

*The gap mixes leakage (future information in training) with genuine drift. Either way, a random split overstates performance on future cases. Compare prevalences: AUPRC moves with them.*

```json
{
 "rf_auprc_random": {
  "mean": 0.9167,
  "sd": 0.0029,
  "ci95": [
   0.9146,
   0.9188
  ],
  "n": 10,
  "values": [
   0.9205,
   0.916,
   0.9163,
   0.912,
   0.9191,
   0.9153,
   0.9169,
   0.9172,
   0.921,
   0.9131
  ]
 },
 "rf_auprc_temporal": {
  "mean": 0.1346,
  "sd": 0.0144,
  "ci95": [
   0.1243,
   0.1449
  ],
  "n": 10,
  "values": [
   0.1228,
   0.1434,
   0.1268,
   0.1261,
   0.1299,
   0.1508,
   0.1154,
   0.1253,
   0.1605,
   0.1448
  ]
 },
 "auprc_gap": 0.7821,
 "auprc_gap_paired": {
  "mean": 0.7821,
  "sd": 0.0145,
  "ci95": [
   0.7718,
   0.7925
  ],
  "n": 10,
  "values": [
   0.7978,
   0.7726,
   0.7895,
   0.7859,
   0.7893,
   0.7644,
   0.8015,
   0.7919,
   0.7605,
   0.7682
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
  "mean": 0.0007,
  "sd": 0.0006,
  "ci95": [
   0.0003,
   0.0011
  ],
  "n": 10,
  "values": [
   0.0009,
   0.0,
   0.0,
   0.0007,
   0.001,
   0.0014,
   0.0,
   0.0001,
   0.0011,
   0.0014
  ]
 },
 "grid_size": 6,
 "flag_rule": "lower 95% bound of the larger gain >= selection_gap"
}
```

### 6. Graph value (diagnostic): INFO
neighbour features add +0.035 [+0.034, +0.036] (random split), +0.069 [+0.045, +0.092] (temporal split) AUPRC (95% CI over splits).

*All variants use the same labelled nodes, the same splits and the same random-forest settings; only the information given changes. Neighbour means and topology are computed over the whole graph (transductive: test nodes' features and edges are visible, their labels are not), as in GADBench. With --gnn, a 2-layer GraphSAGE-style GNN is compared with an identical MLP. A diagnostic, not a leak test.*

```json
{
 "random": {
  "as released": {
   "own_features": {
    "mean": 0.9167,
    "sd": 0.0029,
    "ci95": [
     0.9146,
     0.9188
    ],
    "n": 10,
    "values": [
     0.9205,
     0.916,
     0.9163,
     0.912,
     0.9191,
     0.9153,
     0.9169,
     0.9172,
     0.921,
     0.9131
    ]
   },
   "neighbour_features_only": {
    "mean": 0.939,
    "sd": 0.0021,
    "ci95": [
     0.9376,
     0.9405
    ],
    "n": 10,
    "values": [
     0.9423,
     0.9366,
     0.9367,
     0.9393,
     0.9398,
     0.9374,
     0.9369,
     0.9396,
     0.94,
     0.9417
    ]
   },
   "own_plus_neighbour": {
    "mean": 0.9521,
    "sd": 0.002,
    "ci95": [
     0.9506,
     0.9535
    ],
    "n": 10,
    "values": [
     0.9544,
     0.9506,
     0.9518,
     0.9486,
     0.9536,
     0.9506,
     0.9544,
     0.9514,
     0.9545,
     0.9506
    ]
   },
   "own_plus_neighbour_plus_topology": {
    "mean": 0.9539,
    "sd": 0.0023,
    "ci95": [
     0.9523,
     0.9556
    ],
    "n": 10,
    "values": [
     0.9575,
     0.9511,
     0.954,
     0.9511,
     0.9567,
     0.9515,
     0.9562,
     0.9541,
     0.9545,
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
   "graph_advantage": 0.0353,
   "graph_advantage_paired": {
    "mean": 0.0353,
    "sd": 0.0015,
    "ci95": [
     0.0343,
     0.0364
    ],
    "n": 10,
    "values": [
     0.0339,
     0.0346,
     0.0355,
     0.0367,
     0.0345,
     0.0353,
     0.0375,
     0.0343,
     0.0335,
     0.0375
    ]
   },
   "split_sizes": {
    "test_nodes": 80000,
    "test_positives": 4301
   },
   "rf_auprc": {
    "mean": 0.9167,
    "sd": 0.0029,
    "ci95": [
     0.9146,
     0.9188
    ],
    "n": 10,
    "values": [
     0.9205,
     0.916,
     0.9163,
     0.912,
     0.9191,
     0.9153,
     0.9169,
     0.9172,
     0.921,
     0.9131
    ]
   },
   "rf_graph_auprc": {
    "mean": 0.9521,
    "sd": 0.002,
    "ci95": [
     0.9506,
     0.9535
    ],
    "n": 10,
    "values": [
     0.9544,
     0.9506,
     0.9518,
     0.9486,
     0.9536,
     0.9506,
     0.9544,
     0.9514,
     0.9545,
     0.9506
    ]
   }
  }
 },
 "temporal": {
  "as released": {
   "own_features": {
    "mean": 0.1346,
    "sd": 0.0144,
    "ci95": [
     0.1243,
     0.1449
    ],
    "n": 10,
    "values": [
     0.1228,
     0.1434,
     0.1268,
     0.1261,
     0.1299,
     0.1508,
     0.1154,
     0.1253,
     0.1605,
     0.1448
    ]
   },
   "neighbour_features_only": {
    "mean": 0.2715,
    "sd": 0.0174,
    "ci95": [
     0.259,
     0.284
    ],
    "n": 10,
    "values": [
     0.2629,
     0.2832,
     0.274,
     0.2884,
     0.288,
     0.287,
     0.2325,
     0.2607,
     0.2632,
     0.2751
    ]
   },
   "own_plus_neighbour": {
    "mean": 0.2033,
    "sd": 0.0233,
    "ci95": [
     0.1866,
     0.22
    ],
    "n": 10,
    "values": [
     0.2266,
     0.2127,
     0.2375,
     0.2269,
     0.1741,
     0.2049,
     0.198,
     0.203,
     0.1751,
     0.1741
    ]
   },
   "own_plus_neighbour_plus_topology": {
    "mean": 0.2135,
    "sd": 0.0313,
    "ci95": [
     0.1912,
     0.2359
    ],
    "n": 10,
    "values": [
     0.2876,
     0.2201,
     0.1974,
     0.186,
     0.2259,
     0.1827,
     0.1982,
     0.1878,
     0.2265,
     0.223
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
   "graph_advantage": 0.0687,
   "graph_advantage_paired": {
    "mean": 0.0687,
    "sd": 0.0327,
    "ci95": [
     0.0453,
     0.0921
    ],
    "n": 10,
    "values": [
     0.1038,
     0.0693,
     0.1107,
     0.1008,
     0.0442,
     0.0541,
     0.0826,
     0.0777,
     0.0146,
     0.0292
    ]
   },
   "split_sizes": {
    "test_nodes": 83127,
    "test_positives": 4903
   },
   "rf_auprc": {
    "mean": 0.1346,
    "sd": 0.0144,
    "ci95": [
     0.1243,
     0.1449
    ],
    "n": 10,
    "values": [
     0.1228,
     0.1434,
     0.1268,
     0.1261,
     0.1299,
     0.1508,
     0.1154,
     0.1253,
     0.1605,
     0.1448
    ]
   },
   "rf_graph_auprc": {
    "mean": 0.2033,
    "sd": 0.0233,
    "ci95": [
     0.1866,
     0.22
    ],
    "n": 10,
    "values": [
     0.2266,
     0.2127,
     0.2375,
     0.2269,
     0.1741,
     0.2049,
     0.198,
     0.203,
     0.1751,
     0.1741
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