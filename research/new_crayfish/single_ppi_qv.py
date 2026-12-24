#!/usr/bin/env python3
"""Single-relation counterpart of the confirmed graph-Q/V, sequence-K HGNT."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import GATv2Conv


class SinglePPIQV(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 512, dropout: float = 0.3):
        super().__init__()
        if hidden_dim <= 0 or hidden_dim % 4:
            raise ValueError("hidden_dim must be a positive multiple of four")
        attention_dim = hidden_dim // 4
        self.projection = nn.Sequential(nn.Linear(input_dim, hidden_dim),
                                        nn.LayerNorm(hidden_dim), nn.GELU())
        self.convolution = GATv2Conv(hidden_dim, attention_dim, heads=4, concat=True,
                                     add_self_loops=True, dropout=0.0)
        self.query = nn.Linear(hidden_dim, attention_dim)
        self.key = nn.Linear(hidden_dim, attention_dim)
        self.value = nn.Linear(hidden_dim, hidden_dim)
        self.fusion_mlp = nn.Sequential(nn.Linear(hidden_dim, hidden_dim),
                                        nn.LayerNorm(hidden_dim), nn.GELU(),
                                        nn.Linear(hidden_dim, hidden_dim))
        self.head = nn.Sequential(nn.Linear(hidden_dim, 512), nn.GELU(), nn.Dropout(dropout),
                                  nn.Linear(512, 256), nn.GELU(), nn.Dropout(dropout),
                                  nn.Linear(256, 128), nn.GELU(), nn.Dropout(dropout),
                                  nn.Linear(128, 1))
        self.scale = math.sqrt(attention_dim)

    def forward(self, embeddings: torch.Tensor, graphs: dict, species=None) -> torch.Tensor:
        sequence = self.projection(embeddings)
        edge_index, _ = graphs["ppi"]
        present = torch.bincount(edge_index[1], minlength=len(sequence)).gt(0).unsqueeze(-1)
        graph = (F.elu(self.convolution(sequence, edge_index))
                 if edge_index.numel() else torch.zeros_like(sequence))
        gate = torch.sigmoid((self.query(graph) * self.key(sequence)).sum(-1, keepdim=True)
                             / self.scale)
        update = self.fusion_mlp(self.value(graph) * gate * present)
        return self.head(sequence + update * present).reshape(-1)
