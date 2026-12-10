import torch
from torch import nn

from .trust_evidence import EVIDENCE_CHUNK_SIZE


class TrustMAE(nn.Module):
    """Relation-aware mean aggregation shared by verification and CAR."""

    def __init__(self, num_layers):
        super().__init__()
        self.num_layers = num_layers

    def forward(self, entities, relations, edge_index, edge_type):
        h, t = edge_index
        n_entities, n_relations = entities.size(0), relations.size(0)
        ent_count = t.bincount(minlength=n_entities) + 1
        rel_count = edge_type.bincount(minlength=n_relations).clamp_min(1)
        for _ in range(self.num_layers):
            # Adding the input once is a self-loop with a zero relation vector.
            ent_sum, rel_sum = entities.clone(), torch.zeros_like(relations)
            for start in range(0, h.numel(), EVIDENCE_CHUNK_SIZE):
                batch = slice(start, start + EVIDENCE_CHUNK_SIZE)
                source, target, relation = h[batch], t[batch], edge_type[batch]
                ent_sum.index_add_(0, target, entities[source] + relations[relation])
                rel_sum.index_add_(0, relation, entities[target] - entities[source])
            entities = (ent_sum / ent_count[:, None]).relu()
            relations = rel_sum / rel_count[:, None]
        return entities, relations
