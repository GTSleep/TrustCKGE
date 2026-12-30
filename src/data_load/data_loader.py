import numpy as np
import torch
from torch.utils.data import Dataset


class TestDataset(Dataset):
    """Evaluate all forward queries, then all inverse queries, for the requested split."""

    def __init__(self, args, kg):
        self.args = args
        self.kg = kg

    def _split(self):
        if self.args.valid:
            snapshot = self.kg.snapshots[self.args.snapshot]
            return snapshot, snapshot.valid
        snapshot = self.kg.snapshots[self.args.snapshot_test]
        return snapshot, snapshot.test

    def __len__(self):
        _, facts = self._split()
        return 2 * len(facts)

    def __getitem__(self, idx):
        snapshot, facts = self._split()
        if idx < len(facts):
            h, r, t = facts[idx]
        else:
            t, r, h = facts[idx - len(facts)]
            r += 1
        label = torch.zeros(snapshot.num_ent, dtype=torch.bool)
        label[list(snapshot.sr2o_all[h, r])] = True
        return h, r, t, label


class TrainDatasetMarginLoss(Dataset):
    def __init__(self, args, kg):
        self.args = args
        snapshot = kg.snapshots[args.snapshot]
        self.facts = snapshot.train_new if args.train_new else snapshot.train_all
        self.num_ent = snapshot.num_ent

    def __len__(self):
        return 2 * len(self.facts)

    def __getitem__(self, idx):
        # Keep each inverse directly after its forward fact for seeded shuffling.
        h, r, t = self.facts[idx // 2]
        if idx % 2:
            h, r, t = t, r + 1, h
        facts, labels = self.corrupt((h, r, t))
        return torch.LongTensor(facts), torch.Tensor(labels)

    @staticmethod
    def collate_fn(data):
        facts, labels = zip(*data)
        triples = torch.cat(facts)
        return triples[:, 0], triples[:, 1], triples[:, 2], torch.cat(labels)

    def corrupt(self, fact):
        s, r, o = fact
        count = self.args.neg_ratio
        neg_s = np.random.randint(0, self.num_ent - 1, count)
        neg_o = np.random.randint(0, self.num_ent - 1, count)
        corrupt_tail = np.random.rand(count) > 0.5
        sub = np.where(corrupt_tail, s, neg_s)
        obj = np.where(corrupt_tail, neg_o, o)
        facts = [fact] + [(ns, r, no) for ns, no in zip(sub, obj)]
        return facts, [1] + [-1] * count


