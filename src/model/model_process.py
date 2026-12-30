import torch
from torch.utils.data import DataLoader

from ..data_load.data_loader import TestDataset, TrainDatasetMarginLoss


class TrainBatchProcessor:
    def __init__(self, args, kg):
        self.args = args
        self.data_loader = DataLoader(
            TrainDatasetMarginLoss(args, kg),
            shuffle=True,
            batch_size=int(args.batch_size),
            collate_fn=TrainDatasetMarginLoss.collate_fn,
            generator=torch.Generator().manual_seed(int(args.seed)),
            pin_memory=True,
        )

    def process_epoch(self, model, optimizer):
        model.train()
        total_loss = 0.0
        for batch in self.data_loader:
            optimizer.zero_grad()
            batch_loss = model.loss(*(value.to(self.args.device) for value in batch)).float()
            batch_loss.backward()
            optimizer.step()
            total_loss += batch_loss.item()
        return total_loss


class DevBatchProcessor:
    def __init__(self, args, kg):
        self.args = args
        self.data_loader = DataLoader(
            TestDataset(args, kg),
            batch_size=100,
            generator=torch.Generator().manual_seed(int(args.seed)),
            pin_memory=True,
        )

    @torch.no_grad()
    def process_epoch(self, model):
        model.eval()
        results = {}
        count = 0
        attention_all = 0
        for batch in self.data_loader:
            sub, rel, obj, label = (value.to(self.args.device) for value in batch)
            count += len(sub)
            if self.args.valid:
                pred = model.predict_Valid(sub, rel, stage='Valid')
            else:
                pred, attention = model.predict(sub, rel, obj, stage='Test')
                if self.args.visualization == 'True':
                    attention_all += attention

            # Filter other true answers, retaining the evaluated target.
            rows = torch.arange(len(sub), device=self.args.device)
            label[rows, obj] = False
            pred.masked_fill_(label, -10000000)
            ranks = 1 + torch.argsort(torch.argsort(pred, dim=1, descending=True), dim=1)[rows, obj]
            ranks = ranks.float()
            results['mr'] = ranks.sum().item() + results.get('mr', 0.0)
            results['mrr'] = (1.0 / ranks).sum().item() + results.get('mrr', 0.0)
            for k in range(1, 11):
                key = f'hits{k}'
                results[key] = (ranks <= k).sum().item() + results.get(key, 0.0)

        results = {key: round(value / count, 4) for key, value in results.items()}
        if self.args.visualization == 'True' and not self.args.valid:
            results['attention'] = attention_all / count
        return results
