# graphleak

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25312878.svg)](https://doi.org/10.5281/zenodo.25312878)


A leakage audit for node-level graph fraud and anomaly detection benchmarks.
One command runs five leakage checks and one diagnostic on any dataset, and writes a Markdown report and a JSON file.

```bash
pip install -e .
graphleak audit Amazon.mat --out runs/amazon
graphleak audit Amazon.mat --gnn --out runs/amazon_gnn      # add a GNN-vs-MLP comparison (needs PyTorch)
graphleak audit path/to/elliptic_folder --out runs/elliptic
graphleak audit nodes.csv --edges edges.csv --time step --group sender --out runs/mydata
graphleak fix Amazon.mat --drop 19 --out Amazon_24features.npz
```

## Checks

| # | Check | Question it answers | Needs |
|---|---|---|---|
| 1 | Label proxy | Does one feature nearly reproduce the label? If several do, which carry information no other feature has? | features, labels |
| 2 | Duplicates | Do identical feature vectors cross the train/test split and inflate scores? | features, labels |
| 3 | Temporal | Does a random split score far above train-on-past / test-on-future? | `--time` |
| 4 | Entity overlap | Do test nodes share an entity (sender, user) with training nodes, and does that inflate scores? | `--group` |
| 5 | Selection on the test set | How much could choosing hyperparameters or thresholds on test data inflate reported results? | features, labels |
| 6 | Graph value (diagnostic) | Do neighbour features help under a random split and under the strict split, and does that change once uniquely informative flagged features are removed? | edges |

Each check reports **FLAG**, **OK**, **SKIPPED** (input missing) or **INFO**.
The flag thresholds are fixed in `graphleak/checks.py` (`THRESHOLDS`) before any dataset is audited. They can be changed on the command line, and the report always prints the values used.

A FLAG is a candidate, not proof. For example, a label-proxy flag means a feature nearly reproduces the label. Whether that is a leak depends on how the feature was built. A feature computed from the label's source is a leak. A genuine pre-label signal is not.

## Inputs

- **CARE-GNN `.mat` releases** (Amazon, YelpChi): `--relation` picks the relation (default `homo`).
- **`.npz` files**: keys `X`, `y`, `src`, `dst`, and optionally `time`, `group`, `feature_names`.
- **Node and edge `.csv` files**: one row per node, with a label column and feature columns.
- **An Elliptic or Elliptic++ folder**: time steps become the time attribute. Add `--extra` to use the Elliptic++ extra features.

Labels: `1` for fraud or anomaly, `0` for normal, `-1` for unlabelled.

## Method

- **Splits:** stratified 40/20/40 over labelled nodes. The scaler is fitted on training nodes only.
- **Models:** a random forest with 100 trees, over 10 repeated random splits by default; results give mean, SD, 95% interval and per-split values, and gaps are paired over the same splits.
- **Metric:** AUPRC, because fraud labels are rare.
- **Neighbour features:** the mean of each node's neighbours' features over the whole graph, as in GADBench.
- **GNN option (`--gnn`):** a 2-layer GraphSAGE-style network compared with an MLP of the same width, training and early stopping, so the difference isolates message passing. Full-batch; slow on graphs with millions of edges on a CPU.
- **Amazon:** rows 0-3304 of the CARE-GNN release are unlabelled users stored as 0; they are treated as unlabelled, as in CARE-GNN, DGL, BWGNN and GADBench.
- **Large graphs:** checked on a stratified sample of at most 200,000 labelled nodes (`--max-nodes`).

## Validation studies

- `benchmarks/simulation.py`: detection and false-positive rates for each check across graph sizes, fraud rates and effect strengths.
- `benchmarks/elliptic_windows.py`: separates optimistic random-split evaluation from drift on Elliptic.

## Tests

```bash
cd tests && python -m pytest -q
```

- Synthetic graphs, each with one planted leak, confirm that each check fires on its own leak and stays quiet on clean data.
- If `GRAPHLEAK_DATA` points to the CARE-GNN `Amazon.mat` and `YelpChi.mat`, regression tests confirm two findings:
  - On Amazon, column 19 (minimum unhelpful votes) is the only flagged feature carrying unique information.
  - YelpChi has no label proxy.

## Citing

See `CITATION.cff`. DOI: https://doi.org/10.5281/zenodo.25312878. A DOI is issued through Zenodo on each GitHub release.

## License

MIT
