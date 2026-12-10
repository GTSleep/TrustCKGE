from collections import Counter, defaultdict

import torch
import torch.nn.functional as F


EVIDENCE_CHUNK_SIZE = 8192


def triple_tensor(facts, device):
    return torch.as_tensor(facts, dtype=torch.long, device=device).reshape(-1, 3)


def training_edges(triples):
    h, r, t = triples.T
    return torch.stack((torch.cat((h, t)), torch.cat((t, h)))), torch.cat((r, r + 1))


def local_context(triples, entities, relations):
    outgoing, incoming = torch.zeros_like(entities), torch.zeros_like(entities)
    for h, r, t in (chunk.T for chunk in triples.split(EVIDENCE_CHUNK_SIZE)):
        outgoing.index_add_(0, h, entities[t] - relations[r])
        incoming.index_add_(0, t, entities[h] + relations[r])
    h, _, t = triples.T
    n = entities.shape[0]
    return outgoing, incoming, h.bincount(minlength=n), t.bincount(minlength=n)


def local_score(triples, entities, relations, context, present):
    h, r, t = triples.T
    outgoing, incoming, head_degree, tail_degree = context
    head_estimate = entities[t] - relations[r]
    tail_estimate = entities[h] + relations[r]
    included = present[:, None]
    head_context = outgoing[h] - included * head_estimate
    tail_context = incoming[t] - included * tail_estimate
    head_valid = head_degree[h] > present.long()
    tail_valid = tail_degree[t] > present.long()
    # Cosine is invariant to scaling, so the leave-one-out sums equal their means here.
    head_cos = F.cosine_similarity(head_estimate, head_context)
    tail_cos = F.cosine_similarity(tail_estimate, tail_context)
    directions = head_valid.long() + tail_valid.long()
    cosine = (head_cos * head_valid + tail_cos * tail_valid) / directions.clamp_min(1)
    return ((1 + cosine) / 2).clamp(0, 1)


def residual(triples, entities, relations):
    h, r, t = triples.T
    return entities[h] + relations[r] - entities[t]


def gaussian_reference(triples, entities, relations):
    if not len(triples):
        return None
    total = entities.new_zeros(entities.shape[1])
    square_total = torch.zeros_like(total)
    for chunk in triples.split(EVIDENCE_CHUNK_SIZE):
        vectors = residual(chunk, entities, relations)
        total += vectors.sum(dim=0)
        square_total += vectors.square().sum(dim=0)
    mean = total / len(triples)
    variance = (square_total / len(triples) - mean.square()).clamp_min(1e-6)
    return mean, variance


def gaussian_score(vectors, reference):
    if reference is None:
        return vectors.new_full((len(vectors),), 0.5)
    mean, variance = reference
    nu = 1e-3
    kl = 0.5 * ((variance / nu).log() + (nu + (vectors - mean).square()) / variance - 1).mean(dim=1)
    return (-kl.clamp_min(0)).exp()


class StructuralEvidence:
    """Bounded path counts and cached two-hop Horn rule confidence."""

    def __init__(self, facts, history, path_length, path_budget, confidence):
        self.path_length, self.path_budget = path_length, path_budget
        self.outgoing = defaultdict(lambda: defaultdict(set))
        self.incoming = defaultdict(set)
        self.historical_edges = defaultdict(list)
        for h, r, t in facts:
            self.outgoing[h][t].add(r)
            self.incoming[t].add(h)
        for h, r, t in history:
            self.historical_edges[h].append((r, t))
        self.rules = self._mine_rules(history, confidence)
        self.rule_tails = {}
        self.scores = {}

    def _mine_rules(self, history, min_confidence):
        heads = defaultdict(set)
        for h, r, t in history:
            heads[h, t].add(r)
        bodies, support = Counter(), Counter()
        bounded = {h: edges[:64] for h, edges in self.historical_edges.items()}
        for head, first in bounded.items():
            for r1, mid in first:
                for r2, tail in bounded.get(mid, ()):
                    bodies[r1, r2] += 1
                    for relation in heads.get((head, tail), ()):
                        support[relation, r1, r2] += 1
        rules = defaultdict(list)
        for (relation, r1, r2), count in support.items():
            body_count = bodies[r1, r2]
            if body_count >= 20 and count / body_count >= min_confidence:
                rules[relation].append((r1, r2, count / body_count))
        return {r: sorted(rows, key=lambda row: (-row[2], row[0], row[1]))[:50]
                for r, rows in rules.items()}

    def _path_count(self, fact):
        head, _, tail = fact
        if head == tail:
            return 0
        if self.path_length == 2:
            first = self.outgoing.get(head, {})
            total = 0
            for mid in first.keys() & self.incoming.get(tail, set()):
                if mid not in (head, tail):
                    total += len(first[mid]) * len(self.outgoing[mid][tail])
                    if total >= self.path_budget:
                        return self.path_budget
            return total
        total = 0
        stack = [(head, frozenset({head}), 1)]
        while stack and total < self.path_budget:
            node, visited, count = stack.pop()
            for end, relations in self.outgoing.get(node, {}).items():
                if end in visited:
                    continue
                choices = len(relations) - int(
                    node == fact[0] and end == fact[2] and fact[1] in relations
                )
                if not choices:
                    continue
                if end == tail and len(visited) > 1:
                    total += count * choices
                    if total >= self.path_budget:
                        return self.path_budget
                elif end != tail and len(visited) < self.path_length:
                    stack.append((end, visited | {end}, count * choices))
        return total

    def _rule_scores(self, head, relation):
        key = head, relation
        if key not in self.rule_tails:
            scores = {}
            for r1, r2, confidence in self.rules.get(relation, ()):
                for rel, mid in self.historical_edges.get(head, ()):
                    if rel == r1:
                        for rel2, tail in self.historical_edges.get(mid, ()):
                            if rel2 == r2:
                                scores[tail] = max(scores.get(tail, 0.0), confidence)
            self.rule_tails[key] = scores
        return self.rule_tails[key]

    def score(self, fact, alpha):
        if fact not in self.scores:
            h, r, t = fact
            path = self._path_count(fact) / self.path_budget
            rule = self._rule_scores(h, r).get(t, 0.0)
            self.scores[fact] = path, rule
        path, rule = self.scores[fact]
        return alpha * path + (1 - alpha) * rule
