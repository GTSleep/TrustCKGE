from collections import defaultdict
from dataclasses import dataclass
from itertools import chain

import numpy as np
import torch

from ..utils import load_fact, training_edges, triple_tensor


@dataclass
class SnapShot:
    num_ent: int
    num_rel: int
    train_new: list
    train_all: list
    valid: list
    test: list
    sr2o_all: dict
    train_ent2rel: np.ndarray
    edge_index: torch.Tensor
    edge_type: torch.Tensor


class KnowledgeGraph:
    def __init__(self, args):
        self.args = args
        self.num_ent, self.num_rel = 0, 0
        self.entity2id, self.relation2id, self.id2relation = {}, {}, {}
        self.snapshots = {}
        self.load_data()

    def load_data(self):
        sr2o_all = defaultdict(set)
        train_all = []
        for ss_id in range(int(self.args.snapshot_num)):
            path = self.args.data_path + str(ss_id) + '/'
            train_facts = load_fact(path + 'train.txt')
            test_facts = load_fact(path + 'test.txt')
            valid_facts = load_fact(path + 'valid.txt')

            # Keep the original ID assignment and evaluation order.
            self.expand_entity_relation(chain(train_facts, valid_facts, test_facts))
            train = self.fact2id(train_facts)
            valid = self.fact2id(valid_facts, order=True)
            test = self.fact2id(test_facts, order=True)

            train_ent2rel = np.zeros((self.num_ent, self.num_rel))
            for h, r, t in train:
                train_ent2rel[h, r] += 1
                train_ent2rel[t, r + 1] += 1
            edge_index, edge_type = training_edges(triple_tensor(train, self.args.device))
            train_all = train_all + train

            # Only filtered evaluation uses held-out facts. Freeze the index at this snapshot.
            for h, r, t in chain(train, valid, test):
                sr2o_all[h, r].add(t)
                sr2o_all[t, r + 1].add(h)
            self.snapshots[ss_id] = SnapShot(
                num_ent=self.num_ent, num_rel=self.num_rel,
                train_new=train, train_all=train_all, valid=valid, test=test,
                sr2o_all={key: tails.copy() for key, tails in sr2o_all.items()},
                train_ent2rel=train_ent2rel, edge_index=edge_index, edge_type=edge_type,
            )

    def expand_entity_relation(self, facts):
        for h, r, t in facts:
            for entity in (h, t):
                if entity not in self.entity2id:
                    self.entity2id[entity] = self.num_ent
                    self.num_ent += 1
            if r not in self.relation2id:
                self.relation2id[r] = self.num_rel
                self.id2relation[self.num_rel] = r
                self.relation2id[r + '_inv'] = self.num_rel + 1
                self.id2relation[self.num_rel + 1] = r + '_inv'
                self.num_rel += 2

    def fact2id(self, facts, order=False):
        triples = [(self.entity2id[h], self.relation2id[r], self.entity2id[t]) for h, r, t in facts]
        if order:
            triples.sort(key=lambda triple: triple[1])
        return triples

