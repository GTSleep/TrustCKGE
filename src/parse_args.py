import argparse

from src.config import DEFAULT_RECONSTRUCT_WEIGHT

parser = argparse.ArgumentParser(description='Parser For Arguments',
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)

# training control
parser.add_argument('-snapshot_num', dest='snapshot_num', default=5, help='The snapshot number of the dataset')
parser.add_argument('-dataset', dest='dataset', default='FB-Conflict', help='dataset name')
parser.add_argument('-gpu', dest='gpu', default=0)
parser.add_argument('-loss_name', dest='loss_name', default='Margin', help='Margin: pairwise margin loss')
parser.add_argument('-train_new', dest='train_new', default=True, help='True: Training on new facts; False: Training on all seen facts')
parser.add_argument('-skip_previous', dest='skip_previous', default='False', help='Allow re-training and snapshot_only models skip previous training')

# model setting
parser.add_argument('-CKGE_name', dest='CKGE_name', default='TrustCKGE')
parser.add_argument('-optimizer_name', dest='optimizer_name', default='Adam')
parser.add_argument('-embedding_model', dest='embedding_model', default='TransE')
parser.add_argument('-epoch_num', dest='epoch_num', default=200, help='max epoch num')
parser.add_argument('-margin', dest='margin', default=8.0, help='The margin of MarginLoss')
parser.add_argument('-batch_size', dest='batch_size', default=2048, help='Mini-batch size')
parser.add_argument('-learning_rate', type=float, default=0.0001)
parser.add_argument('-emb_dim', type=int, default=200, help='embedding dimension')
parser.add_argument('-l2', dest='l2', default=0.0, help='optimizer l2')
parser.add_argument('-neg_ratio', dest='neg_ratio', default=10, help='the ratio of negative/positive facts')
parser.add_argument('-patience', dest='patience', default=3, help='early stop step')
parser.add_argument('-reconstruct_weight', type=float, default=DEFAULT_RECONSTRUCT_WEIGHT,
                    help='CAR loss weight')
parser.add_argument('-using_reconstruct_loss', dest='using_reconstruct_loss', default='True')
parser.add_argument('-using_finetune', dest='using_finetune', default='True')

# others
parser.add_argument('-save_path', dest='save_path', default='./checkpoint/')
parser.add_argument('-data_path', dest='data_path', default='./data/')
parser.add_argument('-log_path', dest='log_path', default='./logs/')
parser.add_argument('-num_layer', type=int, default=1, help='Relation-aware GCN layers')
parser.add_argument('-num_workers', dest='num_workers', default=1)
parser.add_argument('-valid_metrics', dest='valid_metrics', default='mrr')
parser.add_argument('-valid', dest='valid', default=True, help='indicator of test or valid')
parser.add_argument('-note', dest='note', default='', help='The note of log file name')
parser.add_argument('-seed', dest='seed', default=55, help='random seed, 11 22 33 44 55 for our experiments')


parser.add_argument('-switch_cpu_gpu', dest='switch_cpu_gpu', default='False')
parser.add_argument('-visualization', dest='visualization', default='False')
parser.add_argument('-wo_adaptive', dest='wo_adaptive', default='False')
parser.add_argument('-Pass_snapshot0', dest='Pass_snapshot0', default='False', help='')
parser.add_argument('-Parameter_cut', dest='Parameter_cut', default='False', help='')
parser.add_argument('-threshold', dest='threshold', default=1.0, help='')
parser.add_argument('-trust_unlearn_weight', type=float, default=0.05, help='SCU loss weight')
parser.add_argument('-trust_threshold', '-trust_tau', type=float, default=0.45,
                    help='Minimum trust for the preferred fact (tau)')
parser.add_argument('-trust_delta', type=float, default=0.1, help='Minimum absolute trust gap for suppression')
parser.add_argument('-trust_unlearn_margin', type=float, default=0.3, help='SCU distance-ranking margin')
parser.add_argument('-trust_struct_alpha', type=float, default=0.5, help='Structural weight for path evidence')
parser.add_argument('-trust_global_beta', type=float, default=0.5, help='Global weight for the current reference')
parser.add_argument('-trust_path_length', type=int, default=2, help='Maximum alternative path length')
parser.add_argument('-trust_path_budget', type=int, default=10, help='Path count at which structural path support saturates')
parser.add_argument('-trust_rule_confidence', type=float, default=0.7, help='Minimum empirical Horn-rule confidence')
parser.add_argument('-trust_scu_topk', type=int, default=8,
                    help='SCU pair budget per anchor and query side after verification (0: unlimited)')
parser.add_argument('-ablation_wo_sku', dest='ablation_wo_sku', default='False', help='Ablation: remove selective knowledge unlearning')
parser.add_argument('-ablation_wo_mcv', dest='ablation_wo_mcv', default='False', help='Ablation: replace multi-scale conflict verification with snapshot-order heuristic')
parser.add_argument('-ablation_wo_ca_mae', dest='ablation_wo_ca_mae', default='False', help='Ablation: use standard MAE reconstruction over all edges')
parser.add_argument('-profile_efficiency', dest='profile_efficiency', default='True', help='Log parameters, model size, time, and CUDA memory for efficiency comparison')
args = parser.parse_args()
for name in ('trust_threshold', 'trust_delta', 'trust_struct_alpha', 'trust_global_beta', 'trust_rule_confidence'):
    if not 0 <= getattr(args, name) <= 1:
        parser.error(f'-{name} must be in [0, 1]')
if args.trust_scu_topk < 0:
    parser.error('-trust_scu_topk must be non-negative')
if args.trust_path_length < 2 or args.trust_path_budget < 1 or args.num_layer < 1:
    parser.error('Path length must be >= 2, and path budget and GCN depth must be >= 1')
