"""Additional graph operators for frozen PlantCAD2 window features."""

import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import APPNP, GINConv, PNAConv, SAGEConv

from run_plantcad2_graph_grid import ConcatHead
from train_backbone_comparison import PlantStyleQV, WindowAggregator, initialized


OPERATORS = ("sage1", "sage2", "gin1", "pna1", "appnp5")


def degree_histogram(edges, n_nodes):
    degrees = torch.bincount(edges[1], minlength=n_nodes)
    return torch.bincount(degrees).float()


class OperatorLayer(nn.Module):
    def __init__(self, name, width, degree):
        super().__init__()
        self.name = name
        if name == "sage":
            self.conv = SAGEConv(width, width, aggr="mean", root_weight=True)
        elif name == "gin":
            mlp = nn.Sequential(nn.Linear(width, width), nn.LayerNorm(width),
                                nn.GELU(), nn.Linear(width, width))
            self.conv = GINConv(mlp, train_eps=True)
        elif name == "pna":
            self.pre = nn.Linear(width, 128)
            self.conv = PNAConv(128, 128, aggregators=["mean", "max", "std"],
                                scalers=["identity", "amplification", "attenuation"],
                                deg=degree, towers=4, pre_layers=1, post_layers=1)
            self.post = nn.Linear(128, width)
        elif name == "appnp":
            self.pre = nn.Linear(width, width)
            self.conv = APPNP(K=5, alpha=0.1, dropout=0.0)
        else:
            raise ValueError(name)

    def forward(self, features, edges):
        if self.name == "pna":
            return self.post(self.conv(self.pre(features), edges))
        if self.name == "appnp":
            return self.conv(F.elu(self.pre(features)), edges)
        return self.conv(features, edges)


class OperatorStack(nn.Module):
    def __init__(self, operator, width, degree):
        super().__init__()
        if operator not in OPERATORS:
            raise ValueError(operator)
        name = operator.rstrip("0123456789")
        depth = 2 if operator == "sage2" else 1
        self.layers = nn.ModuleList([OperatorLayer(name, width, degree)
                                     for _ in range(depth)])

    def forward(self, features, edges):
        for layer in self.layers[:-1]:
            features = F.elu(layer(features, edges))
        return self.layers[-1](features, edges)


class PlantCAD2ExtraOperator(nn.Module):
    def __init__(self, input_dim, operator, fusion, dropout, seed, graphs, n_nodes):
        super().__init__()
        if operator not in OPERATORS or fusion not in ("qv", "concat"):
            raise ValueError((operator, fusion))
        self.aggregate = WindowAggregator(input_dim, seed=seed)
        if fusion == "qv":
            self.downstream = initialized(lambda: PlantStyleQV(512, 512, dropout),
                                          seed + 202)
            self.downstream.projection = nn.Identity()
        else:
            self.downstream = initialized(lambda: ConcatHead(512, dropout, "gcn"),
                                          seed + 202)
        degrees = {}
        if operator == "pna1":
            for relation in ("ppi", "tf"):
                source = graphs[relation]
                edges = source[0] if isinstance(source, tuple) else source
                degrees[relation] = degree_histogram(edges, n_nodes)
        self.downstream.convolutions = nn.ModuleDict({
            relation: initialized(
                lambda rel=relation: OperatorStack(
                    operator, 512, degrees.get(rel)),
                seed + 303 + i)
            for i, relation in enumerate(("ppi", "tf"))
        })

    def forward(self, windows, graphs):
        sequence = self.aggregate(windows["x"], windows["gene_index"],
                                  windows["region"], windows["n_genes"])
        return self.downstream(sequence, graphs, None).reshape(-1)
