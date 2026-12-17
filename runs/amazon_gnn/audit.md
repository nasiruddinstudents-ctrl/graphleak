# Leakage audit: Amazon.mat

11,944 nodes, 8,796,784 edges, 25 features, 8,639 labelled (prevalence 9.50%); audited 8,639 labelled nodes over seeds [0, 1, 2, 3, 4].

| Check | Status | Result |
|---|---|---|
| 1. Label-proxy feature | **FLAG** | 4 feature(s) nearly reproduce the label (f13, f15, f18, f19); removing them costs a random forest 0.439 AUPRC. Unique information sits in f19; f13, f15, f18 are strong but replaceable |
| 6. Graph value (diagnostic) | **INFO** | neighbour features add +0.002 [-0.003, +0.006] (random split; +0.138 [+0.110, +0.166] with flagged unique features removed) [GNN vs MLP: +0.004 -> +0.093] AUPRC (95% CI over splits) |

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
  "mean": 0.9079,
  "sd": 0.0114,
  "ci95": [
   0.8938,
   0.9221
  ],
  "n": 5,
  "values": [
   0.9226,
   0.8942,
   0.9139,
   0.8992,
   0.9097
  ]
 },
 "rf_auprc_without_flagged": {
  "mean": 0.4692,
  "sd": 0.016,
  "ci95": [
   0.4493,
   0.489
  ],
  "n": 5,
  "values": [
   0.4854,
   0.4719,
   0.4829,
   0.4492,
   0.4564
  ]
 },
 "auprc_drop_without_flagged": 0.4388,
 "auprc_drop_without_flagged_paired": {
  "mean": 0.4388,
  "sd": 0.013,
  "ci95": [
   0.4227,
   0.4549
  ],
  "n": 5,
  "values": [
   0.4372,
   0.4223,
   0.431,
   0.4501,
   0.4533
  ]
 },
 "auprc_drop_removing_each_alone": {
  "f13": 0.0007,
  "f15": 0.0027,
  "f18": 0.0017,
  "f19": 0.4356
 },
 "unique_features": [
  19
 ],
 "unique_names": [
  "f19"
 ]
}
```

### 6. Graph value (diagnostic): INFO
neighbour features add +0.002 [-0.003, +0.006] (random split; +0.138 [+0.110, +0.166] with flagged unique features removed) [GNN vs MLP: +0.004 -> +0.093] AUPRC (95% CI over splits).

*All variants use the same labelled nodes, the same splits and the same random-forest settings; only the information given changes. Neighbour means and topology are computed over the whole graph (transductive: test nodes' features and edges are visible, their labels are not), as in GADBench. With --gnn, a 2-layer GraphSAGE-style GNN is compared with an identical MLP. A diagnostic, not a leak test.*

```json
{
 "random": {
  "as released": {
   "own_features": {
    "mean": 0.9079,
    "sd": 0.0114,
    "ci95": [
     0.8938,
     0.9221
    ],
    "n": 5,
    "values": [
     0.9226,
     0.8942,
     0.9139,
     0.8992,
     0.9097
    ]
   },
   "neighbour_features_only": {
    "mean": 0.5722,
    "sd": 0.0231,
    "ci95": [
     0.5435,
     0.6009
    ],
    "n": 5,
    "values": [
     0.5999,
     0.56,
     0.5415,
     0.5706,
     0.5888
    ]
   },
   "own_plus_neighbour": {
    "mean": 0.9094,
    "sd": 0.0087,
    "ci95": [
     0.8986,
     0.9202
    ],
    "n": 5,
    "values": [
     0.9176,
     0.8985,
     0.9164,
     0.9018,
     0.9126
    ]
   },
   "own_plus_neighbour_plus_topology": {
    "mean": 0.9081,
    "sd": 0.0079,
    "ci95": [
     0.8983,
     0.9179
    ],
    "n": 5,
    "values": [
     0.9172,
     0.9005,
     0.9162,
     0.9029,
     0.904
    ]
   },
   "topology_only": {
    "mean": 0.3744,
    "sd": 0.0171,
    "ci95": [
     0.3531,
     0.3956
    ],
    "n": 5,
    "values": [
     0.3977,
     0.3642,
     0.3614,
     0.3609,
     0.3875
    ]
   },
   "graph_advantage": 0.0015,
   "graph_advantage_paired": {
    "mean": 0.0015,
    "sd": 0.0037,
    "ci95": [
     -0.0031,
     0.0061
    ],
    "n": 5,
    "values": [
     -0.005,
     0.0043,
     0.0025,
     0.0026,
     0.0029
    ]
   },
   "split_sizes": {
    "test_nodes": 3455,
    "test_positives": 328
   },
   "rf_auprc": {
    "mean": 0.9079,
    "sd": 0.0114,
    "ci95": [
     0.8938,
     0.9221
    ],
    "n": 5,
    "values": [
     0.9226,
     0.8942,
     0.9139,
     0.8992,
     0.9097
    ]
   },
   "rf_graph_auprc": {
    "mean": 0.9094,
    "sd": 0.0087,
    "ci95": [
     0.8986,
     0.9202
    ],
    "n": 5,
    "values": [
     0.9176,
     0.8985,
     0.9164,
     0.9018,
     0.9126
    ]
   },
   "gnn_auprc": {
    "mean": 0.9065,
    "sd": 0.0087,
    "ci95": [
     0.8957,
     0.9173
    ],
    "n": 5,
    "values": [
     0.9079,
     0.8973,
     0.8979,
     0.9131,
     0.9164
    ]
   },
   "mlp_auprc": {
    "mean": 0.9021,
    "sd": 0.0108,
    "ci95": [
     0.8886,
     0.9155
    ],
    "n": 5,
    "values": [
     0.9138,
     0.8873,
     0.8945,
     0.9073,
     0.9074
    ]
   },
   "gnn_advantage": 0.0045,
   "gnn_advantage_paired": {
    "mean": 0.0045,
    "sd": 0.0064,
    "ci95": [
     -0.0034,
     0.0123
    ],
    "n": 5,
    "values": [
     -0.0059,
     0.01,
     0.0034,
     0.0058,
     0.0089
    ]
   }
  },
  "flagged unique features removed": {
   "own_features": {
    "mean": 0.4723,
    "sd": 0.0202,
    "ci95": [
     0.4473,
     0.4973
    ],
    "n": 5,
    "values": [
     0.4958,
     0.4764,
     0.4862,
     0.4503,
     0.4528
    ]
   },
   "neighbour_features_only": {
    "mean": 0.5322,
    "sd": 0.0197,
    "ci95": [
     0.5077,
     0.5566
    ],
    "n": 5,
    "values": [
     0.5492,
     0.5229,
     0.5026,
     0.5371,
     0.549
    ]
   },
   "own_plus_neighbour": {
    "mean": 0.6104,
    "sd": 0.0147,
    "ci95": [
     0.5922,
     0.6287
    ],
    "n": 5,
    "values": [
     0.6326,
     0.6054,
     0.5919,
     0.6115,
     0.6106
    ]
   },
   "own_plus_neighbour_plus_topology": {
    "mean": 0.6112,
    "sd": 0.015,
    "ci95": [
     0.5925,
     0.6298
    ],
    "n": 5,
    "values": [
     0.6276,
     0.6077,
     0.59,
     0.607,
     0.6235
    ]
   },
   "topology_only": {
    "mean": 0.3744,
    "sd": 0.0171,
    "ci95": [
     0.3531,
     0.3956
    ],
    "n": 5,
    "values": [
     0.3977,
     0.3642,
     0.3614,
     0.3609,
     0.3875
    ]
   },
   "graph_advantage": 0.1381,
   "graph_advantage_paired": {
    "mean": 0.1381,
    "sd": 0.0227,
    "ci95": [
     0.11,
     0.1662
    ],
    "n": 5,
    "values": [
     0.1368,
     0.129,
     0.1057,
     0.1612,
     0.1577
    ]
   },
   "split_sizes": {
    "test_nodes": 3455,
    "test_positives": 328
   },
   "rf_auprc": {
    "mean": 0.4723,
    "sd": 0.0202,
    "ci95": [
     0.4473,
     0.4973
    ],
    "n": 5,
    "values": [
     0.4958,
     0.4764,
     0.4862,
     0.4503,
     0.4528
    ]
   },
   "rf_graph_auprc": {
    "mean": 0.6104,
    "sd": 0.0147,
    "ci95": [
     0.5922,
     0.6287
    ],
    "n": 5,
    "values": [
     0.6326,
     0.6054,
     0.5919,
     0.6115,
     0.6106
    ]
   },
   "gnn_auprc": {
    "mean": 0.612,
    "sd": 0.0372,
    "ci95": [
     0.5657,
     0.6582
    ],
    "n": 5,
    "values": [
     0.64,
     0.58,
     0.5637,
     0.6337,
     0.6425
    ]
   },
   "mlp_auprc": {
    "mean": 0.5191,
    "sd": 0.0132,
    "ci95": [
     0.5026,
     0.5355
    ],
    "n": 5,
    "values": [
     0.5397,
     0.5059,
     0.5227,
     0.5171,
     0.51
    ]
   },
   "gnn_advantage": 0.0929,
   "gnn_advantage_paired": {
    "mean": 0.0929,
    "sd": 0.0362,
    "ci95": [
     0.048,
     0.1378
    ],
    "n": 5,
    "values": [
     0.1003,
     0.0741,
     0.041,
     0.1166,
     0.1326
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