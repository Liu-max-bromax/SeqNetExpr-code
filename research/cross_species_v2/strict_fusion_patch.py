"""Correct masked relation normalization for the strict HG-NT entry points."""

import torch
import torch.nn.functional as F


def corrected_forward(self, embeddings, graphs):
    sequence_features = self.seq_proj(embeddings)
    if not self.relations:
        return self.regressor(sequence_features)
    deltas, availability = [], []
    for relation in self.relations:
        edge_index, edge_weight = graphs[relation]
        delta, available = self.relation_delta(
            sequence_features, self.convs[relation], edge_index, edge_weight
        )
        deltas.append(delta)
        availability.append(available)
    delta_stack = torch.stack(deltas, dim=0)
    available_stack = torch.stack(availability, dim=0)
    if self.model_name == "strict_hgnt":
        base_weights = F.softmax(self.fusion_logits, dim=0).view(-1, 1, 1)
        masked_weights = base_weights * available_stack
    else:
        masked_weights = available_stack
    denominator = masked_weights.sum(dim=0).clamp_min(1e-8)
    graph_delta = (masked_weights * delta_stack).sum(dim=0) / denominator
    return self.regressor(sequence_features + graph_delta)


def apply_patch(module):
    module.StrictGraphRegressor.forward = corrected_forward
