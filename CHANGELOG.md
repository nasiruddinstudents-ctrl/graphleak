# Changelog

## 0.3.1 (2026-12-16)
- Release for Zenodo DOI (same code as 0.3.0).

## 0.3.0 (2026-12-16)
- Graph-value check: optional GNN (`--gnn`), a 2-layer GraphSAGE-style model compared with an identical MLP.
- Amazon (CARE-GNN release): rows 0-3304 are unlabelled users and are now treated as unlabelled, as in CARE-GNN, DGL, BWGNN and GADBench.
- Graph-value check reports both a random split and the strict split (temporal or entity), and removes only flagged features that carry unique information.
- Label-proxy check: removes each flagged feature alone to separate a unique (leak-like) feature from strong but replaceable ones.
- Elliptic / Elliptic++ folder loader.

## 0.1.0
- First version: five leakage checks, graph-value diagnostic, CLI, synthetic tests.
