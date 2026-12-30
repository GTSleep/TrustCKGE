from .model.model_process import DevBatchProcessor


class Tester:
    def __init__(self, args, kg, model):
        self.args = args
        self.model = model
        self.test_processor = DevBatchProcessor(args, kg)

    def test(self):
        self.args.valid = False
        return self.test_processor.process_epoch(self.model)
