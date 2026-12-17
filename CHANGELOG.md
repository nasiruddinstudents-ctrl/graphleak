# Changelog

## 0.4.0 (2026-12-17)
- Uncertainty: 10 repeated random splits by default; every score reports mean, SD, 95% t-interval and per-split values; gaps are paired over the same splits.
- Graph-value check: controls on identical nodes and splits (own features, topology only, neighbour features only, own + neighbour, own + neighbour + topology); transductive setting stated.
- Test-set sizes and positive counts reported.
- benchmarks/simulation.py: detection and false-positive rates across graph size, prevalence and effect strength.
- benchmarks/elliptic_windows.py: separates optimistic random-split evaluation from drift on Elliptic.
- scripts/prepare_dgraphfin.py: converts the official DGraph-Fin release.

## 0.3.0 (2026-12-16)
- Graph-value check: optional GNN (`--gnn`), a 2-layer GraphSAGE-style model compared with an identical MLP.
- Amazon (CARE-GNN release): rows 0-3304 are unlabelled users and are now treated as unlabelled, as in CARE-GNN, DGL, BWGNN and GADBench.
- Graph-value check reports both a random split and the strict split (temporal or entity), and removes only flagged features that carry unique information.
- Label-proxy check: removes each flagged feature alone to separate a unique (leak-like) feature from strong but replaceable ones.
- Elliptic / Elliptic++ folder loader.

## 0.1.0
- First version: five leakage checks, graph-value diagnostic, CLI, synthetic tests.
