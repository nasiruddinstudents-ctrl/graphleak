"""A small GraphSAGE-style GNN and a matching MLP for the graph-value check (needs PyTorch).

Both models share the same depth, width, training loop and early stopping; the only difference is
that the GNN concatenates each node's own representation with the mean of its neighbours' at every
layer. So "GNN minus MLP" isolates what message passing adds.

Training is full-batch and transductive (all node features visible, labels only from training
nodes), the standard setting for these benchmarks. Features are standardised with training-node
statistics only.
"""
import numpy as np
from sklearn.metrics import average_precision_score


def _torch():
    try:
        import torch
        return torch
    except ImportError as e:
        raise ImportError("the GNN option needs PyTorch: pip install torch") from e


def _norm_adj(d, torch):
    A = d.adjacency().tocoo()
    deg = np.asarray(A.sum(1)).ravel(); deg[deg == 0] = 1
    vals = (A.data / deg[A.row]).astype(np.float32)          # row-normalised: neighbour mean
    idx = torch.tensor(np.vstack([A.row, A.col]), dtype=torch.long)
    return torch.sparse_coo_tensor(idx, torch.tensor(vals), A.shape).coalesce()


def _build(torch, d_in, hidden, graph):
    nn = torch.nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            k = 2 if graph else 1
            self.l1 = nn.Linear(d_in * k, hidden)
            self.l2 = nn.Linear(hidden * k, hidden)
            self.out = nn.Linear(hidden, 2)
            self.drop = nn.Dropout(0.2)

        def layer(self, lin, h, A):
            if A is not None:
                h = torch.cat([h, torch.sparse.mm(A, h)], 1)
            return torch.relu(lin(h))

        def forward(self, x, A):
            h = self.drop(self.layer(self.l1, x, A))
            h = self.drop(self.layer(self.l2, h, A))
            return self.out(h)

    return Net()


def fit_predict(d, cols, tr, va, te, seed=0, graph=True, epochs=300, hidden=64, lr=0.01, patience=50, A=None):
    """Train on tr, pick the epoch by validation AUPRC, return test scores."""
    torch = _torch()
    torch.manual_seed(seed); np.random.seed(seed)
    X = d.X[:, cols].astype(np.float32)
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
    x = torch.tensor((X - mu) / sd)
    y = torch.tensor(d.y.clip(0), dtype=torch.long)
    if graph and A is None:
        A = _norm_adj(d, torch)
    net = _build(torch, x.shape[1], hidden, graph)
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=5e-4)
    pos = float((d.y[tr] == 1).mean())
    w = torch.tensor([1.0, (1 - pos) / max(pos, 1e-6)])
    lossf = torch.nn.CrossEntropyLoss(weight=w)
    trt = torch.tensor(tr)
    best, best_state, wait = -1.0, None, 0
    for ep in range(epochs):
        net.train(); opt.zero_grad()
        out = net(x, A if graph else None)
        lossf(out[trt], y[trt]).backward(); opt.step()
        net.eval()
        with torch.no_grad():
            p = torch.softmax(net(x, A if graph else None), 1)[:, 1].numpy()
        v = average_precision_score(d.y[va], p[va])
        if v > best:
            best, best_p, wait = v, p, 0
        else:
            wait += 1
            if wait >= patience:
                break
    return best_p[te]


def graph_advantage(d, cols, splits, seeds, A=None):
    """Mean test AUPRC of GNN and MLP over the given (tr, va, te) splits."""
    torch = _torch()
    if A is None:
        A = _norm_adj(d, torch)
    g, m = [], []
    for (tr, va, te), s in zip(splits, seeds):
        g.append(average_precision_score(d.y[te], fit_predict(d, cols, tr, va, te, s, True, A=A)))
        m.append(average_precision_score(d.y[te], fit_predict(d, cols, tr, va, te, s, False)))
    return g, m
