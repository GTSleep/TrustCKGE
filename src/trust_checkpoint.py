"""TrustCKGE checkpoint metadata shared by training and case export."""

EVIDENCE_VERSION = 3
CASE_SETTINGS = (
    'emb_dim', 'num_layer', 'trust_threshold', 'trust_delta', 'trust_struct_alpha',
    'trust_global_beta', 'trust_path_length', 'trust_path_budget', 'trust_rule_confidence',
    'ablation_wo_mcv',
)
RUN_SETTINGS = (
    *CASE_SETTINGS, 'learning_rate', 'batch_size', 'seed', 'margin',
    'trust_unlearn_margin', 'reconstruct_weight', 'trust_unlearn_weight', 'trust_scu_topk',
)


def require_evidence_version(state_dict, source):
    version = state_dict.get('trust_evidence_version')
    if version is None or version.item() != EVIDENCE_VERSION:
        raise ValueError(
            f'{source} uses a different evidence protocol. Retrain with the current TrustCKGE model.'
        )
