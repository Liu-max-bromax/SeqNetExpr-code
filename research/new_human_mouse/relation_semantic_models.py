"""Graph variants that distinguish undirected PPI from directed TF regulation."""

import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import GCNConv, HGTConv, PNAConv, RGCNConv, SAGEConv
from torch_geometric.utils import softmax


VARIANTS = (
    "sequence", "parallel_gcn", "tf_attention", "ppi_to_tf_sage",
    "tf_ppi_parallel_sage", "tf_ppi_parallel_pna", "rgcn", "hgt",
)


class DirectedTFAttention(nn.Module):
    def __init__(self, width=512, heads=4):
        super().__init__()
        self.heads = heads
        self.part = width // heads
        self.query = nn.Linear(width, width, bias=False)
        self.key = nn.Linear(width, width, bias=False)
        self.value = nn.Linear(width, width, bias=False)
        self.out = nn.Linear(width, width)

    def forward(self, target_features, source_features, edge):
        source, target = edge
        n = target_features.size(0)
        q = self.query(target_features).view(n, self.heads, self.part)
        k = self.key(source_features).view(n, self.heads, self.part)
        v = self.value(source_features).view(n, self.heads, self.part)
        scores = (q[target] * k[source]).sum(-1) / (self.part ** 0.5)
        weights = softmax(scores.float(), target, num_nodes=n).to(v.dtype)
        messages = (weights.unsqueeze(-1) * v[source]).reshape(-1, self.heads * self.part)
        aggregate = torch.zeros_like(target_features, dtype=messages.dtype).index_add(0, target, messages)
        return self.out(aggregate)


class ScalarGate(nn.Module):
    def __init__(self, width=512):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(width * 2, 128), nn.GELU(), nn.Linear(128, 1))
        nn.init.constant_(self.net[-1].bias, -2.0)

    def forward(self, base, update, mask):
        weight = torch.sigmoid(self.net(torch.cat((base, update), dim=-1)))
        return base + weight * update * mask.unsqueeze(-1)


class PPIContext(nn.Module):
    def __init__(self, width, method, degree=None):
        super().__init__()
        if method == "sage":
            self.conv = SAGEConv(width, width)
        elif method == "pna":
            self.pre = nn.Linear(width, 128)
            self.conv = PNAConv(128, 128, aggregators=["mean", "max", "std"],
                                scalers=["identity", "amplification", "attenuation"],
                                deg=degree, towers=4, pre_layers=1, post_layers=1)
            self.post = nn.Linear(128, width)
        else:
            raise ValueError(method)

    def forward(self, x, edge):
        if hasattr(self, "pre"):
            return self.post(F.elu(self.conv(self.pre(x), edge))) - x
        return F.elu(self.conv(x, edge)) - x


class RelationSemanticRegressor(nn.Module):
    def __init__(self, input_dim, variant, ppi_edge=None, width=512, dropout=0.3):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(variant)
        self.variant = variant
        self.projection = nn.Sequential(nn.Linear(input_dim, width), nn.LayerNorm(width), nn.GELU())
        self.head = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Dropout(dropout),
                                  nn.Linear(width, width // 2), nn.GELU(), nn.Dropout(dropout),
                                  nn.Linear(width // 2, width // 4), nn.GELU(),
                                  nn.Linear(width // 4, 1))
        if variant == "parallel_gcn":
            self.ppi_conv = GCNConv(width, width)
            self.tf_conv = GCNConv(width, width)
            self.fusion = nn.Linear(width * 3, width)
        if variant in ("tf_attention", "ppi_to_tf_sage", "tf_ppi_parallel_sage", "tf_ppi_parallel_pna"):
            self.tf_attention = DirectedTFAttention(width)
            self.tf_gate = ScalarGate(width)
        if variant in ("ppi_to_tf_sage", "tf_ppi_parallel_sage", "tf_ppi_parallel_pna"):
            degree = None
            if variant == "tf_ppi_parallel_pna":
                if ppi_edge is None:
                    raise ValueError("PNA requires PPI edges for degree histogram")
                degrees = torch.bincount(ppi_edge[1], minlength=int(ppi_edge.max()) + 1)
                degree = torch.bincount(degrees).float()
            self.ppi_context = PPIContext(width, "pna" if degree is not None else "sage", degree)
            self.ppi_gate = ScalarGate(width)
        if variant == "rgcn":
            self.conv = RGCNConv(width, width, num_relations=2, num_bases=2)
        if variant == "hgt":
            metadata = (["gene"], [("gene", "ppi", "gene"), ("gene", "tf", "gene")])
            self.conv = HGTConv(width, width, metadata=metadata, heads=4)

    def forward(self, features, graphs):
        x = self.projection(features)
        if self.variant == "sequence":
            return self.head(x).reshape(-1)
        ppi, tf = graphs["ppi"], graphs["tf"]
        n = x.size(0)
        ppi_mask = torch.bincount(ppi[1], minlength=n).bool().to(x.dtype)
        tf_mask = torch.bincount(tf[1], minlength=n).bool().to(x.dtype)
        if self.variant == "parallel_gcn":
            a = F.elu(self.ppi_conv(x, ppi))
            b = F.elu(self.tf_conv(x, tf))
            x = x + self.fusion(torch.cat((x, a, b), dim=-1))
        elif self.variant == "tf_attention":
            x = self.tf_gate(x, self.tf_attention(x, x, tf), tf_mask)
        elif self.variant == "ppi_to_tf_sage":
            ppi_updated = self.ppi_gate(x, self.ppi_context(x, ppi), ppi_mask)
            x = self.tf_gate(x, self.tf_attention(x, ppi_updated, tf), tf_mask)
        elif self.variant in ("tf_ppi_parallel_sage", "tf_ppi_parallel_pna"):
            a = self.ppi_gate(x, self.ppi_context(x, ppi), ppi_mask)
            b = self.tf_gate(x, self.tf_attention(x, x, tf), tf_mask)
            x = x + (a - x) + (b - x)
        elif self.variant == "rgcn":
            edges = torch.cat((ppi, tf), dim=1)
            edge_type = torch.cat((torch.zeros(ppi.size(1), dtype=torch.long, device=x.device),
                                   torch.ones(tf.size(1), dtype=torch.long, device=x.device)))
            x = x + F.elu(self.conv(x, edges, edge_type))
        elif self.variant == "hgt":
            out = self.conv({"gene": x}, {("gene", "ppi", "gene"): ppi,
                                             ("gene", "tf", "gene"): tf})["gene"]
            x = x + F.elu(out)
        return self.head(x).reshape(-1)
