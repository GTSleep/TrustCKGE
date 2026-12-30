from src.utils import *
import argparse
from src.train import *
from src.test import *
from src.config import *
from src.parse_args import args
from src.model.TrustCKGE import TransE as TrustCKGE_TransE
from src.trust_checkpoint import RUN_SETTINGS, require_evidence_version

from src.data_load.KnowledgeGraph import KnowledgeGraph
import shutil
import csv
from datetime import datetime
# os.environ['CUDA_LAUNCH_BLOCKING'] = '1'


class experiment():
    def __init__(self, args):
        if args.embedding_model != 'TransE':
            raise ValueError(
                f'Unsupported TrustCKGE backbone: {args.embedding_model!r}. '
                'Only TransE is implemented; the backbone name does not select another scorer.'
            )
        self.args = args

        '''1. prepare data file path, model saving path and log path'''
        self.prepare()

        '''2. load data'''

        self.kg = KnowledgeGraph(args)

        '''3. create model and optimizer'''
        self.model, self.fusion_optimizer = self.create_model()
        self.efficiency_records = []
        self.inference_records = []

        self.args.logger.info(self.args)

    def create_model(self):
        '''
        Initialize KG embedding model and optimizer.
        return: model, optimizer
        '''
        if self.args.CKGE_name != 'TrustCKGE':
            raise ValueError('This codebase now supports only CKGE_name=TrustCKGE.')
        model = TrustCKGE_TransE(self.args, self.kg)
        model.to(self.args.device)
        optimizer = torch.optim.Adam((model.w_s, model.w_g), lr=float(self.args.learning_rate))
        return model, optimizer

    def _snapshot_trainer(self):
        # Only embedding gradients are cleared and applied at each batch.
        self.fusion_optimizer.zero_grad(set_to_none=True)
        embeddings = (p for p in self.model.parameters()
                      if p.requires_grad and p is not self.model.w_s and p is not self.model.w_g)
        optimizer = torch.optim.Adam(embeddings, lr=self.args.learning_rate, weight_decay=self.args.l2)
        return Trainer(self.args, self.kg, self.model, optimizer)

    def _finish_snapshot(self, trainer):
        path = os.path.join(self.args.save_path, f'{self.args.snapshot}model_best.tar')
        checkpoint = self.load_checkpoint(path)
        params = [p for p in (self.model.w_s, self.model.w_g) if p.grad is not None]
        if not params or not trainer.batch_count:
            return
        for p in params:
            p.grad.div_(trainer.batch_count)
        self.fusion_optimizer.step()
        self.fusion_optimizer.zero_grad(set_to_none=True)
        checkpoint['state_dict'] = self.model.state_dict()
        torch.save(checkpoint, path)

    def _profile_enabled(self):
        return str(getattr(self.args, 'profile_efficiency', 'True')) == 'True'

    def _cuda_profile_enabled(self):
        return self._profile_enabled() and torch.cuda.is_available() and self.args.device.type == 'cuda'

    def _cuda_synchronize(self):
        if self._cuda_profile_enabled():
            torch.cuda.synchronize(self.args.device)

    def _reset_cuda_peak_memory(self):
        if self._cuda_profile_enabled():
            torch.cuda.reset_peak_memory_stats(self.args.device)

    def _cuda_memory_stats_mb(self):
        if not self._cuda_profile_enabled():
            return {
                'alloc_mb': 0.0,
                'reserved_mb': 0.0,
                'peak_alloc_mb': 0.0,
                'peak_reserved_mb': 0.0,
            }
        return {
            'alloc_mb': torch.cuda.memory_allocated(self.args.device) / 1024 / 1024,
            'reserved_mb': torch.cuda.memory_reserved(self.args.device) / 1024 / 1024,
            'peak_alloc_mb': torch.cuda.max_memory_allocated(self.args.device) / 1024 / 1024,
            'peak_reserved_mb': torch.cuda.max_memory_reserved(self.args.device) / 1024 / 1024,
        }

    def _model_profile(self):
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        total_params = sum(p.numel() for p in self.model.parameters())
        param_size = sum(p.numel() * p.element_size() for p in self.model.parameters())
        buffer_size = sum(b.numel() * b.element_size() for b in self.model.buffers())
        return {
            'trainable_params': trainable_params,
            'total_params': total_params,
            'model_size_mb': (param_size + buffer_size) / 1024 / 1024,
        }

    def _format_params(self, value):
        if value >= 1000000:
            return '{:.2f}M'.format(value / 1000000)
        if value >= 1000:
            return '{:.2f}K'.format(value / 1000)
        return str(value)

    def _format_duration(self, seconds):
        minutes, seconds = divmod(int(seconds), 60)
        hours, minutes = divmod(minutes, 60)
        if hours > 0:
            return '{}h,{}m,{}s'.format(hours, minutes, seconds)
        return '{}m,{}s'.format(minutes, seconds)

    def _write_efficiency_csv(self, summary, details):
        summary_path = os.path.join(self.args.save_path, 'efficiency_metrics.csv')
        detail_path = os.path.join(self.args.save_path, 'efficiency_detail.csv')
        with open(summary_path, 'w', newline='', encoding='utf-8') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(summary.keys()))
            writer.writeheader()
            writer.writerow(summary)
        if details:
            detail_fields = [
                'phase', 'snapshot', 'test_snapshot', 'time_sec',
                'alloc_mb', 'reserved_mb', 'peak_alloc_mb', 'peak_reserved_mb',
            ]
            with open(detail_path, 'w', newline='', encoding='utf-8') as handle:
                writer = csv.DictWriter(handle, fieldnames=detail_fields)
                writer.writeheader()
                for row in details:
                    writer.writerow({field: row.get(field, '') for field in detail_fields})
        self.args.logger.info('Efficiency metrics saved to {}'.format(summary_path))
        self.args.logger.info('Efficiency detail saved to {}'.format(detail_path))

    def _log_efficiency_summary(self, training_times):
        if not self._profile_enabled():
            return
        model_profile = self._model_profile()
        all_records = self.efficiency_records + self.inference_records
        peak_alloc = max([row.get('peak_alloc_mb', 0.0) for row in all_records] + [0.0])
        peak_reserved = max([row.get('peak_reserved_mb', 0.0) for row in all_records] + [0.0])
        current_mem = self._cuda_memory_stats_mb()
        total_training_time = sum(training_times)
        total_inference_time = sum(row.get('time_sec', 0.0) for row in self.inference_records)

        method = '{}-{}'.format(self.args.embedding_model, self.args.CKGE_name)
        summary = {
            'Method': method,
            '#Params': model_profile['total_params'],
            '#Params (Formatted)': self._format_params(model_profile['total_params']),
            'Total Params': model_profile['total_params'],
            'Trainable Params': model_profile['trainable_params'],
            'Total Model Size (MB)': round(model_profile['model_size_mb'], 4),
            'Train time (s)': round(total_training_time, 4),
            'Training_Time': self._format_duration(total_training_time),
            'Inference time (s)': round(total_inference_time, 6),
            'Inference_Time': self._format_duration(total_inference_time),
            'Peak GPU (MB)': round(peak_alloc, 4),
            'Peak Reserved GPU (MB)': round(peak_reserved, 4),
            'GPU Mem Alloc/Res (MB)': '{:.4f}/{:.4f}'.format(
                current_mem['alloc_mb'], current_mem['reserved_mb']
            ),
        }

        log_msg = (
            '#Params: {}, '
            'Total Model Size: {:.2f} MB, '
            'Peak GPU: {:.2f} MB, '
            'GPU Mem (Alloc/Res): {:.2f} / {:.2f} MB '
            'Training_Time: {} '
            'Inference_Time: {}'
        ).format(
            self._format_params(model_profile['total_params']),
            model_profile['model_size_mb'],
            peak_alloc,
            current_mem['alloc_mb'],
            current_mem['reserved_mb'],
            self._format_duration(total_training_time),
            self._format_duration(total_inference_time),
        )
        self.args.logger.info(log_msg)
        self._write_efficiency_csv(summary, all_records)

    def _train_epochs(self, trainer):
        self.args.logger.info('Start training =============================')
        self.best_valid = float('-inf')
        self.stop_epoch = 0
        for epoch in range(int(self.args.epoch_num)):
            self.args.epoch = epoch
            _, valid_res = trainer.run_epoch()
            if self.best_valid < valid_res[self.args.valid_metrics]:
                self.best_valid = valid_res[self.args.valid_metrics]
                self.stop_epoch = max(0, self.stop_epoch - 5)
                self.save_model(is_best=True)
            else:
                self.stop_epoch += 1
                if self.stop_epoch >= self.args.patience:
                    self.args.logger.info(
                        'Early Stopping! Snapshot:%s Epoch: %s Best Results: %s',
                        self.args.snapshot, epoch, round(self.best_valid * 100, 3),
                    )
                    break
            self.args.logger.info(
                'Snapshot:%s\tEpoch:%s\tMRR:%s\tHits@10:%s\tBest:%s',
                self.args.snapshot, epoch, round(valid_res['mrr'] * 100, 3),
                round(valid_res['hits10'] * 100, 3), round(self.best_valid * 100, 3),
            )

    def init_train(self):
        self._cuda_synchronize()
        start_time = time.time()
        trainer = self._snapshot_trainer()
        self._train_epochs(trainer)
        self._cuda_synchronize()
        end_time = time.time()
        
        self._finish_snapshot(trainer)
        if self.args.Parameter_cut == 'True':
            self.model.store_gcn_embedding()
        self.log_trust_metrics()
        training_time = end_time - start_time
        return training_time
    
    @torch.no_grad()
    def _forward_transfer_mrr(self):
        # Test normally sees the expanded table only after combine(), at the end of training.
        model = self.model
        history = model.ent_embeddings_list
        was_training, was_valid = model.training, self.args.valid
        cut = self.args.Parameter_cut == 'True'
        model.ent_embeddings_list = torch.nn.ParameterList([*history, model.expand_ent_embeddings])
        if cut:
            # The new table still contains all entities before parameter pruning.
            model.valid_vectors.append(slice(None))
            model.unvalid_vectors.append([])
            model.unvalid_to_oldIndex.append([])
        try:
            return self.test()['mrr']
        finally:
            model.ent_embeddings_list = history
            if cut:
                model.valid_vectors.pop()
                model.unvalid_vectors.pop()
                model.unvalid_to_oldIndex.pop()
            model.train(was_training)
            self.args.valid = was_valid

    def expand_train(self, ss_id):
        self.model.init_expanded_parameters()
        self.model.isolate_parameters()
        before_mrr = self._forward_transfer_mrr()
        self._reset_cuda_peak_memory()
        trainer = self._snapshot_trainer()
        self._cuda_synchronize()
        start_time = time.time()
        self._train_epochs(trainer)
        self._cuda_synchronize()
        end_time = time.time()
        training_time = end_time - start_time

        self._finish_snapshot(trainer)
        self.log_trust_metrics()
        
        if self.args.Parameter_cut == 'True':
            self.model.store_gcn_embedding()
            self.model.parameter_cut()

        self.model.combine()
        return training_time, before_mrr
    
    def test(self):
        tester = Tester(self.args, self.kg, self.model)
        res = tester.test()
        return res

    def log_trust_metrics(self):
        if self.args.CKGE_name != 'TrustCKGE':
            return
        if not hasattr(self.model, 'evaluate_trust_metrics'):
            return
        metrics = self.model.evaluate_trust_metrics()
        self.args.logger.info(
            'TrustCKGE Metrics Snapshot:%s\t%s', self.args.snapshot, metrics,
            extra={'file_only': True},
        )

    def prepare(self):
        '''
        set the log path, the model saving path and device
        :return: None
        '''
        if not os.path.exists(args.save_path):
            os.mkdir(args.save_path)
        '''set data path'''
        self.args.data_path = args.data_path + args.dataset + '/'
        self.args.save_path = args.save_path + args.dataset + '-' + args.embedding_model + '-' + args.CKGE_name + '-' + args.loss_name

        '''add logging implement to model path for ablation_study'''
        if self.args.CKGE_name == 'TrustCKGE':
            if self.args.using_reconstruct_loss == 'False':
                self.args.save_path = self.args.save_path + '-WO_reconstructloss'
            if self.args.using_finetune == 'False':
                self.args.save_path = self.args.save_path + '-WO_finetune'
            if self.args.ablation_wo_sku == 'True':
                self.args.save_path = self.args.save_path + '-WO_SKU'
            if self.args.ablation_wo_mcv == 'True':
                self.args.save_path = self.args.save_path + '-WO_MCV'
            if self.args.ablation_wo_ca_mae == 'True':
                self.args.save_path = self.args.save_path + '-WO_CA_MAE'
            if self.args.trust_scu_topk > 0:
                self.args.save_path += f'-SCU_TopK{self.args.trust_scu_topk}'
        os.makedirs(args.save_path, exist_ok=True)
        allowed = {'0model_best.tar'} if self.args.Pass_snapshot0 == 'True' else set()
        existing = set(os.listdir(args.save_path)) - allowed
        if any(name.endswith('.tar') for name in existing):
            raise FileExistsError(f'Checkpoints already exist in {args.save_path}. Choose a new -save_path.')
        log_dir = os.path.join(args.log_path, datetime.now().strftime('%Y%m%d'))
        if self.args.CKGE_name == 'TrustCKGE' and self.args.trust_scu_topk > 0:
            log_dir = os.path.join(log_dir, f'k{self.args.trust_scu_topk}')
        os.makedirs(log_dir, exist_ok=True)
        self.args.log_path = os.path.join(
            log_dir, f'{args.dataset}-{args.embedding_model}-{args.CKGE_name}-{args.loss_name}',
        )

        '''add logging implement to log path for ablation_study'''
        if self.args.using_reconstruct_loss == 'False':
            self.args.log_path = self.args.log_path + '-WO_reconstructloss'
        if self.args.using_finetune == 'False':
            self.args.log_path = self.args.log_path + '-WO_finetune'
        if self.args.CKGE_name == 'TrustCKGE':
            if self.args.ablation_wo_sku == 'True':
                self.args.log_path = self.args.log_path + '-WO_SKU'
            if self.args.ablation_wo_mcv == 'True':
                self.args.log_path = self.args.log_path + '-WO_MCV'
            if self.args.ablation_wo_ca_mae == 'True':
                self.args.log_path = self.args.log_path + '-WO_CA_MAE'

        '''add additional note to log name'''
        if self.args.note != '':
            self.args.log_path = self.args.log_path + self.args.note

        '''set logger'''
        logger = logging.getLogger()
        formatter = logging.Formatter('%(asctime)s %(levelname)-8s: %(message)s')
        console_formatter = logging.Formatter('%(asctime)-8s: %(message)s')
        logging_file_name = args.log_path + '.log'
        file_handler = logging.FileHandler(logging_file_name)
        file_handler.setFormatter(formatter)
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.formatter = console_formatter
        console_handler.addFilter(lambda record: not getattr(record, 'file_only', False))
        logger.addHandler(file_handler)
        logger.addHandler(console_handler)
        logger.setLevel(logging.INFO)
        self.args.logger = logger

        '''set device'''
        torch.cuda.set_device(int(args.gpu))
        _ = torch.tensor([1]).cuda()
        self.args.device = _.device

    def next_snapshot_setting(self):
        '''
        Prepare for next snapshot
        '''
        self.model.switch_snapshot()

    def continual_learning(self):
        '''
        The training process on all snapshots.
        :return:
        '''
        '''prepare'''
        report_results = PrettyTable()
        report_results.field_names = [
            'Snapshot', 'Time', 'Whole_MRR', 'Whole_Hits@1', 'Whole_Hits@3', 'Whole_Hits@10',
        ]
        snapshot_metrics = []
        test_results = []
        training_times = []
        before_mrr, first_mrr = [], []
        metric_columns = {'mrr': 'MRR', 'hits1': 'Hits@1', 'hits3': 'Hits@3',
                          'hits5': 'Hits@5', 'hits10': 'Hits@10'}

        '''training process'''
        for ss_id in range(int(self.args.snapshot_num)):
                
            self.args.snapshot = ss_id  # the training snapshot
            self.args.snapshot_test = ss_id

            '''training'''
            self._reset_cuda_peak_memory()
            if ss_id == 0:
                if self.args.Pass_snapshot0 == 'True':
                    best_checkpoint = os.path.join(self.args.save_path, str(ss_id) + 'model_best.tar')
                    self.load_checkpoint(best_checkpoint)
                    training_time = 0
                else:
                    training_time = self.init_train()
            else:
                training_time, pre_train_mrr = self.expand_train(ss_id)
                before_mrr.append(pre_train_mrr)
            train_mem = self._cuda_memory_stats_mb()
            self.efficiency_records.append({
                'phase': 'train',
                'snapshot': ss_id,
                'test_snapshot': '',
                'time_sec': training_time,
                **train_mem,
            })

            '''prepare result table'''
            test_res = PrettyTable()
            test_res.field_names = [f'Snapshot:{ss_id}', *metric_columns.values()]

            self.model.embedding_to_detach(ss_id)
            torch.cuda.empty_cache()
            '''post processing'''
            # self.model.snapshot_post_processing()

            '''evaluation'''
            reses = []
            for test_ss_id in range(ss_id+1):
                self.args.snapshot_test = test_ss_id  # the testing snapshot
                self._reset_cuda_peak_memory()
                self._cuda_synchronize()
                inference_start = time.time()
                res = self.test()
                self._cuda_synchronize()
                inference_time = time.time() - inference_start
                infer_mem = self._cuda_memory_stats_mb()
                self.inference_records.append({
                    'phase': 'inference',
                    'snapshot': ss_id,
                    'test_snapshot': test_ss_id,
                    'time_sec': inference_time,
                    **infer_mem,
                })
                test_res.add_row([test_ss_id, *(round(res[key], 4) for key in metric_columns)])
                reses.append(res)

            if ss_id == 4 and self.args.visualization == 'True':
                for index in range(ss_id+1):
                    self.args.logger.info('TestSet:{}\tatt_0:{}\tatt_1:{}\tatt_2:{}\tatt_3:{}\tatt_4:{}\t'.format(index, round(reses[index]['attention'][0].item(), 3), round(reses[index]['attention'][1].item(), 3), round(reses[index]['attention'][2].item(), 3), round(reses[index]['attention'][3].item(), 3), round(reses[index]['attention'][4].item(), 3)))

            '''record all results'''
            self.args.logger.info('\n%s', test_res)
            test_results.append(str(test_res))

            '''record report results'''
            whole_mrr, whole_hits1, whole_hits3, whole_hits10 = self.get_report_result(reses)
            current = reses[-1]
            first_mrr.append(current['mrr'])
            snapshot_metrics.append((ss_id, whole_mrr, whole_hits10, current['mrr'], current['hits10']))
            report_results.add_row([
                ss_id, training_time,
                *(round(score, 3) for score in (whole_mrr, whole_hits1, whole_hits3, whole_hits10)),
            ])
            training_times.append(training_time)

            '''prepare next snapshot'''
            if self.args.snapshot < int(self.args.snapshot_num) - 1:
                self.next_snapshot_setting()
        self.args.logger.info('Final Result:\n[%s]', ', '.join(test_results))
        self.args.logger.info('Report Result:\n%s', report_results)
        self.args.logger.info('Sum_Training_Time:%s', sum(training_times))
        self.args.logger.info('Every_Training_Time:%s', training_times)
        if before_mrr:
            self._log_transfer_metrics(before_mrr, first_mrr[:-1], [res['mrr'] for res in reses[:-1]])
        else:
            self.args.logger.info('Forward transfer: N/A Backward transfer: N/A')
            self.args.logger.info('Forgetting Rate (FR): N/A')
            self.args.logger.info('Retention Rate (RR): N/A')
        self._log_efficiency_summary(training_times)
        all_num = 0
        unvalid_num = 0
        if self.args.Parameter_cut == 'True':
            for ss_id in range(int(self.args.snapshot_num)):
                all_num += self.kg.snapshots[ss_id].num_ent
                unvalid_num += len(self.model.unvalid_vectors[ss_id])
        
                self.args.logger.info('threshold:{}, preview:{}, after:{}, ratio:{}'.format(self.args.threshold,all_num,all_num - unvalid_num,round((all_num - unvalid_num)/all_num, 3)))

        self._write_snapshot_metrics(snapshot_metrics)

    def _log_transfer_metrics(self, before_mrr, first_mrr, final_mrr):
        # FWT excludes the first snapshot; BWT, FR and RR exclude the last.
        count = len(before_mrr)
        fwt = sum(before_mrr) / count
        bwt = round(sum(last - first for first, last in zip(first_mrr, final_mrr)) / count, 4)
        rr = sum(last / first if first else 0.0 for first, last in zip(first_mrr, final_mrr)) / count
        self.args.logger.info('Forward transfer: %.4f Backward transfer: %.4f', fwt, bwt or 0.0)
        self.args.logger.info('Forgetting Rate (FR): %.4f', -bwt or 0.0)
        self.args.logger.info('Retention Rate (RR): %.4f', rr)

    def _write_snapshot_metrics(self, metrics):
        metadata = [
            self.args.dataset, self.args.seed, int(self.model._trust_unlearning_weight() > 0),
            int(not self.model._ablation_wo_mcv()),
            int(self.args.using_reconstruct_loss == 'True' and not self.model._ablation_wo_ca_mae()),
            ','.join(self.model.EVIDENCE_CHANNELS),
            self.args.trust_scu_topk,
        ]
        path = os.path.join(self.args.save_path, 'snapshot_metrics.csv')
        with open(path + '.tmp', 'w', newline='', encoding='utf-8') as handle:
            writer = csv.writer(handle)
            writer.writerow([
                'dataset', 'seed', 'scu', 'mcv', 'car', 'evidence_channels', 'trust_scu_topk', 'snapshot',
                'whole_mrr', 'whole_hits10',
                'current_mrr', 'current_hits10',
            ])
            writer.writerows([*metadata, *row] for row in metrics)
        os.replace(path + '.tmp', path)
        self.args.logger.info('Snapshot metrics saved to {}'.format(path))

    def get_report_result(self, results):
        '''
        Get report results of the final model: mrr, hits@1, hits@3, hits@10
        :param results: Evaluation results dict: {mrr: hits@k}
        :return: mrr, hits@1, hits@3, hits@10
        '''
        mrrs, hits1s, hits3s, hits10s, num_test = [], [], [], [], []
        for idx, result in enumerate(results):
            mrrs.append(result['mrr'])
            hits1s.append(result['hits1'])
            hits3s.append(result['hits3'])
            hits10s.append(result['hits10'])
            num_test.append(len(self.kg.snapshots[idx].test))
        whole_mrr = sum([mrr * num_test[i] for i, mrr in enumerate(mrrs)]) / sum(num_test)
        whole_hits1 = sum([hits1 * num_test[i] for i, hits1 in enumerate(hits1s)]) / sum(num_test)
        whole_hits3 = sum([hits3 * num_test[i] for i, hits3 in enumerate(hits3s)]) / sum(num_test)
        whole_hits10 = sum([hits10 * num_test[i] for i, hits10 in enumerate(hits10s)]) / sum(num_test)
        return whole_mrr, whole_hits1, whole_hits3, whole_hits10

    def save_model(self, is_best=False):
        '''
        Save trained model.
        :param is_best: If True, save it as the best model.
        After training on each snapshot, we will use the best model to evaluate.
        '''
        checkpoint_dict = dict()
        checkpoint_dict['state_dict'] = self.model.state_dict()
        checkpoint_dict['trust_settings'] = {name: getattr(self.args, name) for name in RUN_SETTINGS}
        checkpoint_dict['suppressed_facts'] = sorted(self.model.suppressed_facts)
        checkpoint_dict['epoch_id'] = self.args.epoch
        out_tar = os.path.join(self.args.save_path, str(self.args.snapshot) + 'checkpoint-{}.tar'.format(self.args.epoch))
        torch.save(checkpoint_dict, out_tar)
        if is_best:
            best_path = os.path.join(self.args.save_path, str(self.args.snapshot) + 'model_best.tar')
            shutil.copyfile(out_tar, best_path)
            os.remove(out_tar)

    def load_checkpoint(self, input_file):
        if os.path.isfile(input_file):
            logging.info('=> loading checkpoint \'{}\''.format(input_file))
            checkpoint = torch.load(input_file, map_location=self.args.device, weights_only=True)
            state = checkpoint['state_dict']
            require_evidence_version(state, f'Checkpoint {input_file}')
            self.model.load_state_dict(state, strict=False)
            self.model.suppressed_facts = set(checkpoint.get('suppressed_facts', ()))
            return checkpoint
        else:
            logging.info('=> no checkpoint found at \'{}\''.format(input_file))

# Press the green button in the gutter to run the script.
if __name__ == '__main__':
    same_seeds(int(args.seed))
    config(args)
    E = experiment(args)
    E.continual_learning()
