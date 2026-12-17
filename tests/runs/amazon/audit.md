# Leakage audit: Amazon.mat

11,944 nodes, 8,796,784 edges, 25 features, 8,639 labelled (prevalence 9.50%); audited 8,639 labelled nodes over seeds [0, 1, 2, 3, 4, 5, 6, 7, 8, 9].

| Check | Status | Result |
|---|---|---|
| 1. Label-proxy feature | **FLAG** | 4 feature(s) nearly reproduce the label (f13, f15, f18, f19); removing them costs a random forest 0.439 AUPRC. Unique information sits in f19; f13, f15, f18 are strong but replaceable |
| 2. Duplicate nodes | **OK** | 6.4% of labelled nodes share a feature vector; random split inflates AUPRC by +0.006 |
| 3. Temporal split | **SKIPPED** | no time attribute given (--time) |
| 4. Entity overlap | **SKIPPED** | no entity attribute given (--group) |
| 5. Selection on the test set | **OK** | choosing on the test set would add +0.002 AUPRC and +0.001 macro-F1 |
| 6. Graph value (diagnostic) | **INFO** | neighbour features add -0.000 [-0.005, +0.004] (random split; +0.129 [+0.113, +0.144] with flagged unique features removed) AUPRC (95% CI over splits) |

## Details

### 1. Label-proxy feature: FLAG
4 feature(s) nearly reproduce the label (f13, f15, f18, f19); removing them costs a random forest 0.439 AUPRC. Unique information sits in f19; f13, f15, f18 are strong but replaceable.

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
  "mean": 0.907,
  "sd": 0.0131,
  "ci95": [
   0.8977,
   0.9164
  ],
  "n": 10,
  "values": [
   0.9226,
   0.8942,
   0.9139,
   0.8992,
   0.9097,
   0.8798,
   0.9124,
   0.9039,
   0.9201,
   0.9146
  ]
 },
 "rf_auprc_without_flagged": {
  "mean": 0.4682,
  "sd": 0.0142,
  "ci95": [
   0.4581,
   0.4784
  ],
  "n": 10,
  "values": [
   0.4854,
   0.4719,
   0.4829,
   0.4492,
   0.4564,
   0.4455,
   0.4823,
   0.4751,
   0.4702,
   0.4634
  ]
 },
 "auprc_drop_without_flagged": 0.4388,
 "auprc_drop_without_flagged_paired": {
  "mean": 0.4388,
  "sd": 0.0113,
  "ci95": [
   0.4307,
   0.4469
  ],
  "n": 10,
  "values": [
   0.4372,
   0.4223,
   0.431,
   0.4501,
   0.4533,
   0.4343,
   0.4301,
   0.4288,
   0.4499,
   0.4512
  ]
 },
 "auprc_drop_removing_each_alone": {
  "f13": 0.0012,
  "f15": 0.0019,
  "f18": 0.0012,
  "f19": 0.4335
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
6.4% of labelled nodes share a feature vector; random split inflates AUPRC by +0.006.

```json
{
 "share_in_duplicate_groups": 0.0638,
 "duplicate_groups": 258,
 "groups_with_conflicting_labels": 0,
 "rf_auprc_random": {
  "mean": 0.907,
  "sd": 0.0131,
  "ci95": [
   0.8977,
   0.9164
  ],
  "n": 10,
  "values": [
   0.9226,
   0.8942,
   0.9139,
   0.8992,
   0.9097,
   0.8798,
   0.9124,
   0.9039,
   0.9201,
   0.9146
  ]
 },
 "rf_auprc_duplicates_grouped": {
  "mean": 0.9006,
  "sd": 0.0128,
  "ci95": [
   0.8914,
   0.9098
  ],
  "n": 10,
  "values": [
   0.8855,
   0.9021,
   0.9067,
   0.894,
   0.8986,
   0.9201,
   0.9073,
   0.8792,
   0.8957,
   0.9166
  ]
 },
 "auprc_gap": 0.0064,
 "auprc_gap_paired": {
  "mean": 0.0064,
  "sd": 0.0213,
  "ci95": [
   -0.0088,
   0.0217
  ],
  "n": 10,
  "values": [
   0.0371,
   -0.0079,
   0.0072,
   0.0052,
   0.0111,
   -0.0404,
   0.0051,
   0.0247,
   0.0243,
   -0.002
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
choosing on the test set would add +0.002 AUPRC and +0.001 macro-F1.

*This measures how much a paper could gain by picking hyperparameters, epochs or thresholds on test data. It does not show that any paper did; check each method's code.*

```json
{
 "auprc_gain_from_choosing_model_on_test": {
  "mean": 0.0015,
  "sd": 0.0029,
  "ci95": [
   -0.0005,
   0.0036
  ],
  "n": 10,
  "values": [
   0.0003,
   0.0093,
   0.0,
   0.0,
   0.0019,
   0.0025,
   0.0,
   0.0,
   0.0014,
   0.0
  ]
 },
 "macro_f1_gain_from_choosing_threshold_on_test": {
  "mean": 0.0013,
  "sd": 0.0014,
  "ci95": [
   0.0003,
   0.0022
  ],
  "n": 10,
  "values": [
   0.0004,
   0.0016,
   0.0011,
   0.0,
   0.0009,
   0.0,
   0.0015,
   0.0032,
   0.0039,
   0.0
  ]
 },
 "grid_size": 6
}
```

### 6. Graph value (diagnostic): INFO
neighbour features add -0.000 [-0.005, +0.004] (random split; +0.129 [+0.113, +0.144] with flagged unique features removed) AUPRC (95% CI over splits).

*All variants use the same labelled nodes, the same splits and the same random-forest settings; only the information given changes. Neighbour means and topology are computed over the whole graph (transductive: test nodes' features and edges are visible, their labels are not), as in GADBench. With --gnn, a 2-layer GraphSAGE-style GNN is compared with an identical MLP. A diagnostic, not a leak test.*

```json
{
 "random": {
  "as released": {
   "own_features": {
    "mean": 0.907,
    "sd": 0.0131,
    "ci95": [
     0.8977,
     0.9164
    ],
    "n": 10,
    "values": [
     0.9226,
     0.8942,
     0.9139,
     0.8992,
     0.9097,
     0.8798,
     0.9124,
     0.9039,
     0.9201,
     0.9146
    ]
   },
   "neighbour_features_only": {
    "mean": 0.5594,
    "sd": 0.0241,
    "ci95": [
     0.5421,
     0.5766
    ],
    "n": 10,
    "values": [
     0.5999,
     0.56,
     0.5415,
     0.5706,
     0.5888,
     0.519,
     0.5637,
     0.5344,
     0.5558,
     0.5599
    ]
   },
   "own_plus_neighbour": {
    "mean": 0.9067,
    "sd": 0.0125,
    "ci95": [
     0.8978,
     0.9156
    ],
    "n": 10,
    "values": [
     0.9176,
     0.8985,
     0.9164,
     0.9018,
     0.9126,
     0.8838,
     0.9003,
     0.8999,
     0.9277,
     0.9084
    ]
   },
   "own_plus_neighbour_plus_topology": {
    "mean": 0.9053,
    "sd": 0.0146,
    "ci95": [
     0.8949,
     0.9158
    ],
    "n": 10,
    "values": [
     0.9172,
     0.9005,
     0.9162,
     0.9029,
     0.904,
     0.8753,
     0.9031,
     0.894,
     0.929,
     0.9112
    ]
   },
   "topology_only": {
    "mean": 0.3702,
    "sd": 0.0195,
    "ci95": [
     0.3562,
     0.3842
    ],
    "n": 10,
    "values": [
     0.3977,
     0.3642,
     0.3614,
     0.3609,
     0.3875,
     0.361,
     0.3291,
     0.3754,
     0.376,
     0.3888
    ]
   },
   "graph_advantage": -0.0003,
   "graph_advantage_paired": {
    "mean": -0.0003,
    "sd": 0.0061,
    "ci95": [
     -0.0047,
     0.0041
    ],
    "n": 10,
    "values": [
     -0.005,
     0.0043,
     0.0025,
     0.0026,
     0.0029,
     0.004,
     -0.0121,
     -0.004,
     0.0077,
     -0.0062
    ]
   },
   "split_sizes": {
    "test_nodes": 3455,
    "test_positives": 328
   },
   "rf_auprc": {
    "mean": 0.907,
    "sd": 0.0131,
    "ci95": [
     0.8977,
     0.9164
    ],
    "n": 10,
    "values": [
     0.9226,
     0.8942,
     0.9139,
     0.8992,
     0.9097,
     0.8798,
     0.9124,
     0.9039,
     0.9201,
     0.9146
    ]
   },
   "rf_graph_auprc": {
    "mean": 0.9067,
    "sd": 0.0125,
    "ci95": [
     0.8978,
     0.9156
    ],
    "n": 10,
    "values": [
     0.9176,
     0.8985,
     0.9164,
     0.9018,
     0.9126,
     0.8838,
     0.9003,
     0.8999,
     0.9277,
     0.9084
    ]
   }
  },
  "flagged unique features removed": {
   "own_features": {
    "mean": 0.4735,
    "sd": 0.0183,
    "ci95": [
     0.4604,
     0.4866
    ],
    "n": 10,
    "values": [
     0.4958,
     0.4764,
     0.4862,
     0.4503,
     0.4528,
     0.4477,
     0.4979,
     0.4722,
     0.4839,
     0.4718
    ]
   },
   "neighbour_features_only": {
    "mean": 0.5197,
    "sd": 0.0226,
    "ci95": [
     0.5035,
     0.5359
    ],
    "n": 10,
    "values": [
     0.5492,
     0.5229,
     0.5026,
     0.5371,
     0.549,
     0.48,
     0.5232,
     0.495,
     0.525,
     0.513
    ]
   },
   "own_plus_neighbour": {
    "mean": 0.602,
    "sd": 0.0164,
    "ci95": [
     0.5903,
     0.6137
    ],
    "n": 10,
    "values": [
     0.6326,
     0.6054,
     0.5919,
     0.6115,
     0.6106,
     0.5758,
     0.5903,
     0.5858,
     0.6126,
     0.6037
    ]
   },
   "own_plus_neighbour_plus_topology": {
    "mean": 0.6039,
    "sd": 0.0165,
    "ci95": [
     0.5921,
     0.6157
    ],
    "n": 10,
    "values": [
     0.6276,
     0.6077,
     0.59,
     0.607,
     0.6235,
     0.5863,
     0.6006,
     0.5818,
     0.6222,
     0.5923
    ]
   },
   "topology_only": {
    "mean": 0.3702,
    "sd": 0.0195,
    "ci95": [
     0.3562,
     0.3842
    ],
    "n": 10,
    "values": [
     0.3977,
     0.3642,
     0.3614,
     0.3609,
     0.3875,
     0.361,
     0.3291,
     0.3754,
     0.376,
     0.3888
    ]
   },
   "graph_advantage": 0.1285,
   "graph_advantage_paired": {
    "mean": 0.1285,
    "sd": 0.0212,
    "ci95": [
     0.1133,
     0.1437
    ],
    "n": 10,
    "values": [
     0.1368,
     0.129,
     0.1057,
     0.1612,
     0.1577,
     0.1281,
     0.0923,
     0.1136,
     0.1287,
     0.1319
    ]
   },
   "split_sizes": {
    "test_nodes": 3455,
    "test_positives": 328
   },
   "rf_auprc": {
    "mean": 0.4735,
    "sd": 0.0183,
    "ci95": [
     0.4604,
     0.4866
    ],
    "n": 10,
    "values": [
     0.4958,
     0.4764,
     0.4862,
     0.4503,
     0.4528,
     0.4477,
     0.4979,
     0.4722,
     0.4839,
     0.4718
    ]
   },
   "rf_graph_auprc": {
    "mean": 0.602,
    "sd": 0.0164,
    "ci95": [
     0.5903,
     0.6137
    ],
    "n": 10,
    "values": [
     0.6326,
     0.6054,
     0.5919,
     0.6115,
     0.6106,
     0.5758,
     0.5903,
     0.5858,
     0.6126,
     0.6037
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