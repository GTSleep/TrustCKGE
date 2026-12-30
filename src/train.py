from .model.model_process import DevBatchProcessor, TrainBatchProcessor


class Trainer:
    def __init__(self, args, kg, model, optimizer):
        self.args = args
        self.model = model
        self.optimizer = optimizer
        self.batch_count = 0
        self.train_processor = TrainBatchProcessor(args, kg)
        self.valid_processor = DevBatchProcessor(args, kg)

    def run_epoch(self):
        self.args.valid = True
        loss = self.train_processor.process_epoch(self.model, self.optimizer)
        self.batch_count += len(self.train_processor.data_loader)
        res = self.valid_processor.process_epoch(self.model)
        self.args.valid = False
        return loss, res


