# Leakage audit: tfinance_plain.npz

39,357 nodes, 42,445,086 edges, 10 features, 39,357 labelled (prevalence 4.58%); audited 39,357 labelled nodes over seeds [0, 1, 2, 3, 4, 5, 6, 7, 8, 9].

| Check | Status | Result |
|---|---|---|
| 1. Label-proxy feature | **FLAG** | 6 feature(s) nearly reproduce the label (f1, f2, f4, f5, f6, f7); removing them costs a random forest 0.305 AUPRC |
| 2. Duplicate nodes | **OK** | 0.1% of labelled nodes share a feature vector; random split inflates AUPRC by +0.012 |
| 3. Temporal split | **SKIPPED** | no time attribute given (--time) |
| 4. Entity overlap | **SKIPPED** | no entity attribute given (--group) |
| 5. Selection on the test set | **OK** | choosing on the test set would add +0.001 AUPRC and +0.004 macro-F1 |
| 6. Graph value (diagnostic) | **INFO** | neighbour features add +0.065 [+0.059, +0.071] (random split) AUPRC (95% CI over splits) |

## Details

### 1. Label-proxy feature: FLAG
6 feature(s) nearly reproduce the label (f1, f2, f4, f5, f6, f7); removing them costs a random forest 0.305 AUPRC.

*A flag is a candidate, not proof. Check how each flagged feature was built: if it is computed from the same source as the label (or after the label event), it is a leak; if it is a genuine pre-label signal, it is not.*

```json
{
 "top_single_feature_auroc": [
  {
   "feature": 7,
   "name": "f7",
   "auroc": 0.0791
  },
  {
   "feature": 5,
   "name": "f5",
   "auroc": 0.0817
  },
  {
   "feature": 1,
   "name": "f1",
   "auroc": 0.0843
  },
  {
   "feature": 2,
   "name": "f2",
   "auroc": 0.1035
  },
  {
   "feature": 4,
   "name": "f4",
   "auroc": 0.1462
  }
 ],
 "depth2_tree_auprc": {
  "f7": 0.3873,
  "f5": 0.4608,
  "f1": 0.6267
 },
 "prevalence": 0.0458,
 "flagged_features": [
  1,
  2,
  4,
  5,
  6,
  7
 ],
 "flagged_names": [
  "f1",
  "f2",
  "f4",
  "f5",
  "f6",
  "f7"
 ],
 "rf_auprc_all_features": {
  "mean": 0.8207,
  "sd": 0.0125,
  "ci95": [
   0.8118,
   0.8297
  ],
  "n": 10,
  "values": [
   0.8065,
   0.8207,
   0.8177,
   0.8289,
   0.837,
   0.8184,
   0.8068,
   0.8035,
   0.8314,
   0.8365
  ]
 },
 "rf_auprc_without_flagged": {
  "mean": 0.5161,
  "sd": 0.0232,
  "ci95": [
   0.4996,
   0.5327
  ],
  "n": 10,
  "values": [
   0.5151,
   0.5023,
   0.5167,
   0.4814,
   0.5571,
   0.5173,
   0.5428,
   0.4875,
   0.5113,
   0.53
  ]
 },
 "auprc_drop_without_flagged": 0.3046,
 "auprc_drop_without_flagged_paired": {
  "mean": 0.3046,
  "sd": 0.0232,
  "ci95": [
   0.288,
   0.3212
  ],
  "n": 10,
  "values": [
   0.2914,
   0.3184,
   0.301,
   0.3475,
   0.2799,
   0.3011,
   0.2641,
   0.316,
   0.3201,
   0.3065
  ]
 },
 "auprc_drop_removing_each_alone": {
  "f1": 0.0292,
  "f2": 0.0145,
  "f4": 0.0002,
  "f5": 0.0022,
  "f6": 0.0039,
  "f7": -0.0
 },
 "unique_features": [],
 "unique_names": []
}
```

### 2. Duplicate nodes: OK
0.1% of labelled nodes share a feature vector; random split inflates AUPRC by +0.012.

```json
{
 "share_in_duplicate_groups": 0.0011,
 "duplicate_groups": 19,
 "groups_with_conflicting_labels": 0,
 "rf_auprc_random": {
  "mean": 0.8207,
  "sd": 0.0125,
  "ci95": [
   0.8118,
   0.8297
  ],
  "n": 10,
  "values": [
   0.8065,
   0.8207,
   0.8177,
   0.8289,
   0.837,
   0.8184,
   0.8068,
   0.8035,
   0.8314,
   0.8365
  ]
 },
 "rf_auprc_duplicates_grouped": {
  "mean": 0.8087,
  "sd": 0.0088,
  "ci95": [
   0.8024,
   0.8151
  ],
  "n": 10,
  "values": [
   0.8152,
   0.7935,
   0.819,
   0.806,
   0.8048,
   0.8021,
   0.8073,
   0.8124,
   0.8037,
   0.8234
  ]
 },
 "auprc_gap": 0.012,
 "auprc_gap_paired": {
  "mean": 0.012,
  "sd": 0.0157,
  "ci95": [
   0.0008,
   0.0233
  ],
  "n": 10,
  "values": [
   -0.0087,
   0.0272,
   -0.0013,
   0.0229,
   0.0322,
   0.0164,
   -0.0005,
   -0.0089,
   0.0277,
   0.0131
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
choosing on the test set would add +0.001 AUPRC and +0.004 macro-F1.

*This measures how much a paper could gain by picking hyperparameters, epochs or thresholds on test data. It does not show that any paper did; check each method's code.*

```json
{
 "auprc_gain_from_choosing_model_on_test": {
  "mean": 0.0006,
  "sd": 0.0015,
  "ci95": [
   -0.0004,
   0.0017
  ],
  "n": 10,
  "values": [
   0.0,
   0.0009,
   0.0,
   0.0048,
   0.0,
   0.0,
   0.0,
   0.0006,
   0.0,
   0.0001
  ]
 },
 "macro_f1_gain_from_choosing_threshold_on_test": {
  "mean": 0.0035,
  "sd": 0.0029,
  "ci95": [
   0.0014,
   0.0056
  ],
  "n": 10,
  "values": [
   0.0051,
   0.0032,
   0.006,
   0.0085,
   0.0007,
   0.0025,
   0.0,
   0.0025,
   0.0066,
   0.0002
  ]
 },
 "grid_size": 6,
 "flag_rule": "lower 95% bound of the larger gain >= selection_gap"
}
```

### 6. Graph value (diagnostic): INFO
neighbour features add +0.065 [+0.059, +0.071] (random split) AUPRC (95% CI over splits).

*All variants use the same labelled nodes, the same splits and the same random-forest settings; only the information given changes. Neighbour means and topology are computed over the whole graph (transductive: test nodes' features and edges are visible, their labels are not), as in GADBench. With --gnn, a 2-layer GraphSAGE-style GNN is compared with an identical MLP. A diagnostic, not a leak test.*

```json
{
 "random": {
  "as released": {
   "own_features": {
    "mean": 0.8207,
    "sd": 0.0125,
    "ci95": [
     0.8118,
     0.8297
    ],
    "n": 10,
    "values": [
     0.8065,
     0.8207,
     0.8177,
     0.8289,
     0.837,
     0.8184,
     0.8068,
     0.8035,
     0.8314,
     0.8365
    ]
   },
   "neighbour_features_only": {
    "mean": 0.7703,
    "sd": 0.0176,
    "ci95": [
     0.7577,
     0.7829
    ],
    "n": 10,
    "values": [
     0.757,
     0.7849,
     0.7559,
     0.7637,
     0.7808,
     0.7599,
     0.8006,
     0.7426,
     0.7715,
     0.7863
    ]
   },
   "own_plus_neighbour": {
    "mean": 0.8858,
    "sd": 0.011,
    "ci95": [
     0.8779,
     0.8937
    ],
    "n": 10,
    "values": [
     0.8678,
     0.8991,
     0.8808,
     0.8862,
     0.8984,
     0.8817,
     0.8882,
     0.8698,
     0.8896,
     0.8965
    ]
   },
   "own_plus_neighbour_plus_topology": {
    "mean": 0.8944,
    "sd": 0.011,
    "ci95": [
     0.8866,
     0.9023
    ],
    "n": 10,
    "values": [
     0.8782,
     0.9101,
     0.8879,
     0.8989,
     0.9071,
     0.8906,
     0.8974,
     0.8771,
     0.8976,
     0.8995
    ]
   },
   "topology_only": {
    "mean": 0.4891,
    "sd": 0.0134,
    "ci95": [
     0.4795,
     0.4987
    ],
    "n": 10,
    "values": [
     0.4783,
     0.4939,
     0.4839,
     0.4815,
     0.4843,
     0.4919,
     0.5064,
     0.4646,
     0.4974,
     0.5088
    ]
   },
   "graph_advantage": 0.0651,
   "graph_advantage_paired": {
    "mean": 0.0651,
    "sd": 0.0083,
    "ci95": [
     0.0592,
     0.071
    ],
    "n": 10,
    "values": [
     0.0613,
     0.0784,
     0.0631,
     0.0573,
     0.0615,
     0.0633,
     0.0814,
     0.0663,
     0.0582,
     0.06
    ]
   },
   "split_sizes": {
    "test_nodes": 15742,
    "test_positives": 722
   },
   "rf_auprc": {
    "mean": 0.8207,
    "sd": 0.0125,
    "ci95": [
     0.8118,
     0.8297
    ],
    "n": 10,
    "values": [
     0.8065,
     0.8207,
     0.8177,
     0.8289,
     0.837,
     0.8184,
     0.8068,
     0.8035,
     0.8314,
     0.8365
    ]
   },
   "rf_graph_auprc": {
    "mean": 0.8858,
    "sd": 0.011,
    "ci95": [
     0.8779,
     0.8937
    ],
    "n": 10,
    "values": [
     0.8678,
     0.8991,
     0.8808,
     0.8862,
     0.8984,
     0.8817,
     0.8882,
     0.8698,
     0.8896,
     0.8965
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