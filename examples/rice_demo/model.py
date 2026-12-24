# Historical teaching example only. Excluded from the paper workflow.
"""Two GCN layers per relation with sequence-keyed fusion for the rice example."""

import math

import torch
from torch import nn
from torch.nn import functional as F


def normalize(pairs, n, undirected):
    """Make a receiver-by-sender matrix with unit self loops and GCN normalization."""
    edges = set(pairs)
    if any(i == j or min(i, j) < 0 or max(i, j) >= n for i, j in edges):
        raise ValueError("Input edges must join distinct valid nodes")
    if undirected:
        edges |= {(j, i) for i, j in edges}
    edges.update((i, i) for i in range(n))
    src, dst = torch.tensor(sorted(edges), dtype=torch.long).T
    degree = torch.bincount(dst, minlength=n)
    scale = degree.float().rsqrt()
    graph = torch.sparse_coo_tensor(torch.stack((dst, src)), scale[dst] * scale[src], (n, n))
    return graph.coalesce(), degree > 1


class GCN(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.linear = nn.Linear(width, width, bias=False)
        nn.init.xavier_uniform_(self.linear.weight)
        self.bias = nn.Parameter(torch.zeros(width))

    def forward(self, features, graph):
        return torch.sparse.mm(graph, self.linear(features)) + self.bias


class RiceRegressor(nn.Module):
    def __init__(self, input_dim, width=512, dropout=0.3):
        super().__init__()
        if width < 4 or width % 4:
            raise ValueError("Width must be a positive multiple of four")
        self.projection = nn.Sequential(nn.Linear(input_dim, width), nn.LayerNorm(width), nn.GELU())
        self.layers = nn.ModuleDict({
            key: nn.ModuleList([GCN(width), GCN(width)]) for key in ("ppi", "tf")
        })
        self.query = nn.Linear(width, width // 4)
        self.key = nn.Linear(width, width // 4)
        self.value = nn.Linear(width, width)
        self.fusion = nn.Sequential(nn.Linear(2 * width, width), nn.LayerNorm(width), nn.GELU(),
                                    nn.Linear(width, width))
        self.head = nn.Sequential(
            nn.Linear(width, 512), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(512, 256), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(256, 128), nn.GELU(), nn.Dropout(dropout), nn.Linear(128, 1),
        )

    def forward(self, x, graphs):
        sequence = self.projection(x)
        key = self.key(sequence)
        branches = []
        for name in ("ppi", "tf"):
            graph, present = graphs[name]
            h = sequence
            for layer in self.layers[name]:
                h = F.elu(layer(h, graph))
            score = (self.query(h) * key).sum(-1, keepdim=True) / math.sqrt(key.size(-1))
            branches.append(self.value(h) * score.sigmoid() * present[:, None])
        present = graphs["ppi"][1] | graphs["tf"][1]
        delta = self.fusion(torch.cat(branches, dim=-1)) * present[:, None]
        return self.head(sequence + delta).flatten()
