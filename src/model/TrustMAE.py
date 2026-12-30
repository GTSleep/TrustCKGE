import torch
from torch import nn

from .trust_evidence import EVIDENCE_CHUNK_SIZE


class TrustMAE(nn.Module):
    """Relation-aware mean aggregation shared by verification and CAR."""

    def __init__(self, num_layers):
        super().__init__()
        self.num_layers = num_layers

    def forward(self, entities, relations, edge_index, edge_type, relation_weight=None):
        h, t = edge_index
        n_entities, n_relations = entities.size(0), relations.size(0)
        ent_count = t.bincount(minlength=n_entities) + 1
        if relation_weight is None:
            rel_count = edge_type.bincount(minlength=n_relations)
        else:
            rel_count = relations.new_zeros(n_relations).index_add_(0, edge_type, relation_weight)
        for _ in range(self.num_layers):
            # Adding the input once is a self-loop with a zero relation vector.
            ent_sum, rel_sum = entities.clone(), torch.zeros_like(relations)
            for start in range(0, h.numel(), EVIDENCE_CHUNK_SIZE):
                batch = slice(start, start + EVIDENCE_CHUNK_SIZE)
                source, target, relation = h[batch], t[batch], edge_type[batch]
                ent_sum.index_add_(0, target, entities[source] + relations[relation])
                difference = entities[target] - entities[source]
                if relation_weight is not None:
                    difference = difference * relation_weight[batch, None]
                rel_sum.index_add_(0, relation, difference)
            entities = (ent_sum / ent_count[:, None]).relu()
            if relation_weight is None:
                relations = rel_sum / rel_count.clamp_min(1)[:, None]
            else:
                # An unsupported relation reconstructs itself, contributing zero error.
                valid = rel_count[:, None] > 0
                average = rel_sum / torch.where(valid, rel_count[:, None], 1.0)
                relations = torch.where(valid, average, relations)
        return entities, relations
