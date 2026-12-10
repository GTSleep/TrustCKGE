from itertools import islice

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..trust_checkpoint import EVIDENCE_VERSION
from .BaseModel import BaseModel
from .TrustMAE import TrustMAE
from .conflict_candidates import QueryMatchedConflicts
from .trust_evidence import (
    StructuralEvidence, gaussian_reference, gaussian_score, local_context, local_score,
    residual, training_edges, triple_tensor,
)


class TrustCKGE(BaseModel):
    """Continual TransE with conflict verification, suppression, and reconstruction."""

    EVIDENCE_CHANNELS = ('local', 'struct', 'global')

    def __init__(self, args, kg):
        super().__init__(args, kg)
        self.gcn = TrustMAE(args.num_layer)
        self.register_buffer('old_data_rel_embeddings', self.rel_embeddings.new_empty((0, args.emb_dim)))
        self.register_buffer('trust_evidence_version', torch.tensor(EVIDENCE_VERSION))
        self.suppressed_facts = set()
        self._conflicts = None
        self._structural_index = None
        self._verification_context = None
        self._historical_reference = None

    @torch.no_grad()
    def switch_snapshot(self):
        current = self.kg.snapshots[self.args.snapshot]
        upcoming = self.kg.snapshots[self.args.snapshot + 1]
        self.old_data_rel_embeddings = self.rel_embeddings.detach().clone()
        relations = self.expand_rel_embedding_size().detach()
        relations[:current.num_rel] = self.rel_embeddings
        if upcoming.num_rel > current.num_rel:
            entities = self.expand_ent_embedding_size()
            previous, _ = self.embedding('switch')
            entities[:current.num_ent] = previous
            _, reconstructed = self.gcn(entities, relations, upcoming.edge_index, upcoming.edge_type)
            relations[current.num_rel:] = reconstructed[current.num_rel:]
        self.rel_embeddings = nn.Parameter(relations)

    @torch.no_grad()
    def store_gcn_embedding(self):
        snapshot = self.kg.snapshots[self.args.snapshot]
        entities, relations = self.embedding('Train')
        encoded, _ = self.gcn(entities, relations, snapshot.edge_index, snapshot.edge_type)
        self.register_buffer(f'gcn_ent_{self.args.snapshot}_embeddings', encoded)

    def parameter_cut(self):
        with torch.no_grad():
            num_ent = self.kg.snapshots[self.args.snapshot - 1].num_ent
            temp_num_ent = self.kg.snapshots[0].num_ent
            current_gcn_embedding = getattr(self, 'gcn_ent_{}_embeddings'.format(str(self.args.snapshot))).clone()
            norm_B = torch.norm(current_gcn_embedding[:num_ent], p=2, dim=1).detach()
            nonzero_maskB = norm_B > 0
            norm_B = torch.where(nonzero_maskB, norm_B, torch.tensor(1.0))

            all_cosine = None
            gcn_ent_0_embeddings = getattr(self, 'gcn_ent_{}_embeddings'.format(str(0)))
            dot_product = (current_gcn_embedding[:temp_num_ent] * gcn_ent_0_embeddings).sum(dim=1).detach()
            norm_A = torch.norm(gcn_ent_0_embeddings, p=2, dim=1).detach()
            temp_norm_B = norm_B[:temp_num_ent]
            cosine_sim = dot_product / (norm_A * temp_norm_B)
            if all_cosine is None:
                cosine_sim = torch.unsqueeze(cosine_sim, dim=1)
                all_cosine = torch.cat((cosine_sim, torch.zeros(num_ent - temp_num_ent, 1).to(self.args.device)), dim=0)

            for index in range(1, self.args.snapshot):
                gcn_ent_embeddings = getattr(self, 'gcn_ent_{}_embeddings'.format(str(index))).clone()
                mask = np.ones(gcn_ent_embeddings.shape[0], dtype=bool)
                mask[self.valid_vectors[index]] = False
                gcn_ent_embeddings[mask] = 0

                temp_num_ent = self.kg.snapshots[index].num_ent
                dot_product = (current_gcn_embedding[:temp_num_ent] * gcn_ent_embeddings).sum(dim=1).detach()
                norm_A = torch.norm(gcn_ent_embeddings, p=2, dim=1).detach()
                nonzero_maskA = norm_A > 0
                norm_A = torch.where(nonzero_maskA, norm_A, torch.tensor(1.0))
                temp_norm_B = norm_B[:temp_num_ent]
                cosine_sim = dot_product / (norm_A * temp_norm_B)

                if all_cosine is not None:
                    cosine_sim = torch.unsqueeze(cosine_sim, dim=1)
                    cosine_sim = torch.cat((cosine_sim, torch.zeros(num_ent - temp_num_ent, 1).to(self.args.device)), dim=0)
                    all_cosine = torch.cat((all_cosine, cosine_sim), dim=1)

            all_cosine = all_cosine.cpu().numpy()
            value = np.amax(all_cosine, axis=1)
            max_indice = np.argmax(all_cosine, axis=1)
            threshold = float(self.args.threshold)
            valid_vectors = np.where(value < threshold)[0].tolist()
            unvalid_vectors = np.where(value >= threshold)[0].tolist()
            unvalid_to_oldIndex = max_indice[unvalid_vectors].tolist()

            additional_indices = list(np.arange(num_ent, self.kg.snapshots[self.args.snapshot].num_ent))
            self.valid_vectors.append(valid_vectors + additional_indices)
            self.unvalid_vectors.append(unvalid_vectors)
            self.unvalid_to_oldIndex.append(unvalid_to_oldIndex)

            cut_expand_ent_embeddings = self.expand_ent_embeddings[self.valid_vectors[self.args.snapshot]]
            self.expand_ent_embeddings = nn.Parameter(cut_expand_ent_embeddings)

    def _historical_reference_triples(self, snapshot):
        return self.kg.snapshots[snapshot - 1].train_all if snapshot > 0 else ()

    def conflict_discovery(self):
        snapshot = int(self.args.snapshot)
        if self._conflicts is None or self._conflicts[0] != snapshot:
            self._conflicts = snapshot, QueryMatchedConflicts(
                self._historical_reference_triples(snapshot),
                self.kg.snapshots[snapshot].train_new,
            )
            self._structural_index = None
            self._verification_context = None
            self._historical_reference = None
        return self._conflicts[1]

    def _encoded_embeddings(self, triples, entities, relations):
        entities, relations = self.gcn(entities, relations, *training_edges(triples))
        return self.norm_ent(entities), self.norm_rel(relations)

    def _get_verification_context(self, conflicts):
        # Refresh current references and neighborhood aggregates once per training epoch.
        key = (self.training, getattr(self.args, 'epoch', None))
        if self._verification_context is not None and self._verification_context[0] == key:
            return self._verification_context[1]

        snapshot = self.kg.snapshots[self.args.snapshot]
        facts = triple_tensor(conflicts.facts, self.args.device)
        entities, relations = self._encoded_embeddings(facts, *self.embedding('Train'))
        context = local_context(facts, entities, relations)
        current = triple_tensor(tuple(dict.fromkeys(map(tuple, snapshot.train_new))), self.args.device)
        current_reference = gaussian_reference(current, entities, relations)
        if conflicts.historical and self._historical_reference is None:
            history = triple_tensor(tuple(conflicts.historical), self.args.device)
            previous_ent, _ = self.embedding('switch')
            previous_rel = self.old_data_rel_embeddings
            historical_embeddings = self._encoded_embeddings(history, previous_ent, previous_rel)
            self._historical_reference = gaussian_reference(history, *historical_embeddings)

        bundle = entities, relations, context, current_reference
        self._verification_context = key, bundle
        return bundle

    @torch.no_grad()
    def multi_scale_verification(self, triples):
        if len(triples) == 0:
            empty = self.rel_embeddings.new_empty(0)
            return empty, dict.fromkeys(self.EVIDENCE_CHANNELS, empty)

        conflicts = self.conflict_discovery()
        entities, relations, context, current_ref = self._get_verification_context(conflicts)
        if self._structural_index is None:
            self._structural_index = StructuralEvidence(
                conflicts.facts, conflicts.historical,
                int(getattr(self.args, 'trust_path_length', 2)),
                int(getattr(self.args, 'trust_path_budget', 10)),
                float(getattr(self.args, 'trust_rule_confidence', 0.7)),
            )
        facts = list(map(tuple, triples))
        tensor = triple_tensor(facts, entities.device)
        present = torch.tensor(
            [fact in conflicts.historical or fact in conflicts.fresh for fact in facts],
            device=entities.device,
        )
        local = local_score(tensor, entities, relations, context, present)
        alpha = float(getattr(self.args, 'trust_struct_alpha', 0.5))
        structural = local.new_tensor([self._structural_index.score(fact, alpha) for fact in facts])
        vectors = residual(tensor, entities, relations)
        global_score = gaussian_score(vectors, current_ref)
        if self._historical_reference is not None:
            beta = float(getattr(self.args, 'trust_global_beta', 0.5))
            history_score = gaussian_score(vectors, self._historical_reference)
            global_score = beta * global_score + (1 - beta) * history_score
        evidence = dict(zip(self.EVIDENCE_CHANNELS, (local, structural, global_score)))
        return (local + structural + global_score) / 3, evidence

    def _conflict_triples(self, candidates):
        return [item['old'] for item in candidates], [item['new'] for item in candidates]

    def _verify_conflict_batch(self, candidates, score_cache=None):
        if self._ablation_wo_mcv():
            return self._snapshot_order_conflict_batch(candidates)

        old_triples, new_triples = self._conflict_triples(candidates)
        if score_cache is None:
            triples = list(dict.fromkeys(old_triples + new_triples))
            ids = {triple: idx for idx, triple in enumerate(triples)}
            trust, scales = self.multi_scale_verification(triples)
        else:
            ids, trust, scales, _ = score_cache
        old_ids = torch.tensor([ids[triple] for triple in old_triples], dtype=torch.long, device=trust.device)
        new_ids = torch.tensor([ids[triple] for triple in new_triples], dtype=torch.long, device=trust.device)
        old_trust, new_trust = trust[old_ids], trust[new_ids]
        evidence = {name: values[old_ids] for name, values in scales.items()}
        new_evidence = {name: values[new_ids] for name, values in scales.items()}
        masks = self._trust_action_masks(old_trust, new_trust)
        return {
            'old_triples': old_triples,
            'new_triples': new_triples,
            'old_trust': old_trust,
            'new_trust': new_trust,
            'evidence': evidence,
            'new_evidence': new_evidence,
            'masks': masks,
        }

    def _snapshot_order_conflict_batch(self, candidates):
        old_triples, new_triples = self._conflict_triples(candidates)
        num = len(candidates)
        unlearn_old_mask = self._historical_alternative_mask(candidates, self.args.device)
        old_trust = torch.where(unlearn_old_mask, 0.0, 0.5).double()
        new_trust = torch.where(unlearn_old_mask, 1.0, 0.5).double()
        evidence = dict.fromkeys(self.EVIDENCE_CHANNELS, old_trust)
        new_evidence = dict.fromkeys(self.EVIDENCE_CHANNELS, new_trust)
        unlearn_new_mask = torch.zeros(num, dtype=torch.bool, device=self.args.device)
        retain_mask = ~unlearn_old_mask
        return {
            'old_triples': old_triples,
            'new_triples': new_triples,
            'old_trust': old_trust,
            'new_trust': new_trust,
            'evidence': evidence,
            'new_evidence': new_evidence,
            'masks': (retain_mask, unlearn_old_mask, unlearn_new_mask),
        }

    @torch.no_grad()
    def _prepare_conflict_batch(self, anchors):
        conflicts = self.conflict_discovery()
        groups = conflicts.groups_for(anchors)
        if not groups:
            return None
        k = (self._trust_scu_topk() or None) if self._trust_unlearning_weight() else 0
        if self._ablation_wo_mcv():
            candidates, removed, _ = conflicts.topk_historical_alternatives(groups, k)
            score_cache = None
        else:
            facts = list(dict.fromkeys(fact for _, _, alternatives in groups for fact in alternatives))
            ids = {fact: idx for idx, fact in enumerate(facts)}
            trust, evidence = self.multi_scale_verification(facts)
            trust_by_fact = dict(zip(facts, trust.tolist()))
            candidates, removed, _ = conflicts.topk_unlearnable(
                groups, trust_by_fact, self._trust_threshold(), self._trust_delta(), k,
            )
            score_cache = ids, trust, evidence, None
        self.suppressed_facts.update(removed)
        batch = self._verify_conflict_batch(candidates, score_cache)
        batch['removed_triples'] = removed
        batch['historical'] = self._historical_alternative_mask(candidates, self.args.device)
        return batch

    def _active_conflict_pairs(self, conflicts, groups, score_cache):
        if self._ablation_wo_mcv():
            return conflicts.iter_historical_alternatives(groups)
        ids, trust, _, _ = score_cache
        values = trust.tolist()
        trust_by_fact = {fact: values[idx] for fact, idx in ids.items()}
        return conflicts.iter_unlearnable(groups, trust_by_fact, self._trust_threshold(), self._trust_delta())

    @torch.no_grad()
    def _candidate_summary(self, conflicts, groups, score_cache):
        old_counts, new_counts = conflicts.pair_multiplicities(groups)
        count = sum(new_counts.values())
        cross = sum(weight for fact, weight in old_counts.items() if fact in conflicts.historical)
        summary = {'candidates': count, 'cross_snapshot_candidates': cross}
        if count == 0:
            return summary
        names = ('trust', *self.EVIDENCE_CHANNELS)
        if self._ablation_wo_mcv():
            same = 0.5 * (count - cross)
            means = ([same / count] * len(names), [(same + cross) / count] * len(names))
        else:
            ids, trust, evidence, _ = score_cache
            values = torch.stack([trust, *[evidence[name] for name in self.EVIDENCE_CHANNELS]], dim=1)
            means = []
            for weights in (old_counts, new_counts):
                index = torch.tensor([ids[fact] for fact in weights], dtype=torch.long, device=trust.device)
                multiplicity = trust.new_tensor(list(weights.values()))
                means.append(((multiplicity / count) @ values[index]).tolist())
        for prefix, row in zip(('', 'new_'), means):
            summary.update({prefix + name + '_mean': value for name, value in zip(names, row)})
        return summary

    def selective_unlearning_loss(self, batch):
        _, alternative_loses, anchor_loses = batch['masks']
        active = alternative_loses | anchor_loses
        alternative, anchor = self._pair_distances(batch, active)
        alternative_loses = alternative_loses[active]
        difference = torch.where(alternative_loses, anchor - alternative, alternative - anchor)
        penalties = F.softplus(difference + self._trust_unlearning_margin())
        old_fact_loses = alternative_loses & batch['historical'][active]
        loss = penalties.new_zeros(())
        if old_fact_loses.any():
            loss = loss + penalties[old_fact_loses].mean()
        if (~old_fact_loses).any():
            loss = loss + penalties[~old_fact_loses].mean()
        return loss

    def _conflict_aware_mae_edges(self, edge_index, edge_type, conflict_batch=None):
        if conflict_batch is None or self._ablation_wo_ca_mae() or edge_type.numel() == 0:
            return edge_index, edge_type

        removed_triples = conflict_batch['removed_triples']
        if not removed_triples:
            return edge_index, edge_type

        keep_forward = [tuple(fact) not in removed_triples
                        for fact in self.kg.snapshots[self.args.snapshot].train_new]
        keep_forward = torch.tensor(keep_forward, dtype=torch.bool, device=edge_type.device)
        keep_mask = torch.cat([keep_forward, keep_forward], dim=0)
        return edge_index[:, keep_mask], edge_type[keep_mask]

    def _triple_distance(self, triples):
        ent_embeddings, rel_embeddings = self.embedding('Train')
        h = torch.index_select(ent_embeddings, 0, triples[:, 0])
        r = torch.index_select(rel_embeddings, 0, triples[:, 1])
        t = torch.index_select(ent_embeddings, 0, triples[:, 2])
        return self.score_fun(h, r, t)

    def _pair_distances(self, batch, mask, score_cache=None):
        indices = mask.nonzero(as_tuple=True)[0].tolist()
        old = [batch['old_triples'][idx] for idx in indices]
        new = [batch['new_triples'][idx] for idx in indices]
        if score_cache is None:
            if not indices:
                empty = self.rel_embeddings.new_empty(0)
                return empty, empty
            triples = list(dict.fromkeys(old + new))
            ids = {triple: idx for idx, triple in enumerate(triples)}
            distances = self._triple_distance(torch.tensor(triples, dtype=torch.long, device=self.args.device))
        else:
            ids, _, _, distances = score_cache
        old_ids = torch.tensor([ids[triple] for triple in old], dtype=torch.long, device=distances.device)
        new_ids = torch.tensor([ids[triple] for triple in new], dtype=torch.long, device=distances.device)
        return distances[old_ids], distances[new_ids]

    @staticmethod
    def _unlearned_triples(batch):
        removed = set()
        for side, mask in zip(('old', 'new'), batch['masks'][1:]):
            triples = batch[side + '_triples']
            removed.update(triples[idx] for idx in mask.nonzero(as_tuple=True)[0].tolist())
        return removed

    @staticmethod
    def _historical_alternative_mask(candidates, device):
        return torch.tensor([item['alternative_is_historical'] for item in candidates],
                            dtype=torch.bool, device=device)

    def _trust_action_masks(self, old_trust, new_trust):
        tau, delta = self._trust_threshold(), self._trust_delta()
        gap = new_trust - old_trust
        alternative_loses = (new_trust > tau) & (gap > delta)
        anchor_loses = (old_trust > tau) & (-gap > delta) & (new_trust < tau)
        return ~(alternative_loses | anchor_loses), alternative_loses, anchor_loses

    def _trust_threshold(self):
        return float(getattr(self.args, 'trust_threshold', 0.45))

    def _trust_delta(self):
        return float(getattr(self.args, 'trust_delta', 0.1))

    def _trust_scu_topk(self):
        k = int(getattr(self.args, 'trust_scu_topk', 0))
        if k < 0:
            raise ValueError('SCU Top-k must be non-negative')
        return k

    def _trust_unlearning_weight(self):
        if self._ablation_wo_sku():
            return 0.0
        return float(getattr(self.args, 'trust_unlearn_weight', 0.05))

    def _trust_unlearning_margin(self):
        return float(getattr(self.args, 'trust_unlearn_margin', 0.3))


    def _ablation_wo_sku(self):
        return getattr(self.args, 'ablation_wo_sku', 'False') == 'True'

    def _ablation_wo_mcv(self):
        return getattr(self.args, 'ablation_wo_mcv', 'False') == 'True'

    def _ablation_wo_ca_mae(self):
        return getattr(self.args, 'ablation_wo_ca_mae', 'False') == 'True'


    def verify_case_candidate(self, candidate):
        '''
        Public case-analysis API.

        The returned evidence/trust/masks are exactly those used by the
        selective unlearning decision for one old-new conflict candidate.
        '''
        old, new = tuple(candidate['old']), tuple(candidate['new'])
        matched = self.conflict_discovery().candidate_for(old, new)
        item = matched if matched is not None else {'old': old, 'new': new, 'alternative_is_historical': False}
        batch = self._verify_conflict_batch([item])
        if matched is None:
            no_action = torch.zeros_like(batch['old_trust'], dtype=torch.bool)
            batch['masks'] = ~no_action, no_action, no_action
        batch['candidates'] = [item]
        batch['in_candidate_set'] = matched is not None
        return batch

    def case_tail_ranking(self, head_id, relation_id, tail_ids, topk=3):
        '''
        Rank selected tail candidates for a case query (h, r, ?).

        Returns the same prediction scores as link prediction evaluation:
        higher score means better rank.
        '''
        num_ent = self.kg.snapshots[self.args.snapshot].num_ent
        device = self.args.device
        sub = torch.LongTensor([head_id]).to(device)
        rel = torch.LongTensor([relation_id]).to(device)
        with torch.no_grad():
            scores = self.predict_Valid(sub, rel, stage='Valid')[0].detach().cpu()

        top_indices = torch.argsort(scores, descending=True)[:topk].tolist()
        targets = dict()
        for tail_id in tail_ids:
            if tail_id < 0 or tail_id >= num_ent:
                targets[int(tail_id)] = {
                    'rank': None,
                    'score': None,
                    'available': False,
                }
                continue
            score = float(scores[tail_id].item())
            rank = int((scores > score).sum().item()) + 1
            targets[int(tail_id)] = {
                'rank': rank,
                'score': score,
                'available': True,
            }
        return {
            'targets': targets,
            'topk': top_indices,
        }

    def explain_conflicts(self, max_items=20):
        candidates = self.conflict_discovery()
        if len(candidates) == 0:
            return []
        selected = candidates[:max_items]
        with torch.no_grad():
            batch = self._verify_conflict_batch(selected)
            old_trust, new_trust = batch['old_trust'], batch['new_trust']
            evidence, new_evidence = batch['evidence'], batch['new_evidence']
            _, unlearn_old_mask, unlearn_new_mask = batch['masks']
            old_trust_values = old_trust.detach().cpu().tolist()
            new_trust_values = new_trust.detach().cpu().tolist()
            local = evidence['local'].detach().cpu().tolist()
            struct = evidence['struct'].detach().cpu().tolist()
            global_score = evidence['global'].detach().cpu().tolist()
            new_local = new_evidence['local'].detach().cpu().tolist()
            new_struct = new_evidence['struct'].detach().cpu().tolist()
            new_global = new_evidence['global'].detach().cpu().tolist()
            unlearn_old_values = unlearn_old_mask.detach().cpu().tolist()
            unlearn_new_values = unlearn_new_mask.detach().cpu().tolist()

        explanations = []
        for idx, item in enumerate(selected):
            action = 'retain'
            if unlearn_old_values[idx]:
                action = 'unlearn_old' if item['alternative_is_historical'] else 'unlearn_new'
            elif unlearn_new_values[idx]:
                action = 'unlearn_new'
            explanations.append({
                'old': item['old'],
                'new': item['new'],
                'constraint': item['constraint'],
                'alternative_is_historical': item['alternative_is_historical'],
                'old_trust': old_trust_values[idx],
                'new_trust': new_trust_values[idx],
                'action': action,
                'local': local[idx],
                'struct': struct[idx],
                'global': global_score[idx],
                'new_local': new_local[idx],
                'new_struct': new_struct[idx],
                'new_global': new_global[idx],
                'unlearn': action in ['unlearn_old', 'unlearn_new'],
            })
        return explanations

    @torch.no_grad()
    def evaluate_trust_metrics(self):
        self._verification_context = None
        candidates = self.conflict_discovery()
        count = len(candidates)
        metrics = dict.fromkeys(('cross_snapshot_candidates', 'unlearn_old', 'unlearn_new'), 0)
        removed = set()
        agreements = 0
        if count:
            chunk_size = 16384
            groups = candidates.groups_for(candidates.fresh)
            score_cache = self._snapshot_conflict_scores(candidates.facts, chunk_size)
            metrics.update(self._candidate_summary(candidates, groups, score_cache))
            iterator = self._active_conflict_pairs(candidates, groups, score_cache)
            while True:
                chunk = list(islice(iterator, chunk_size))
                if not chunk:
                    break
                batch = self._verify_conflict_batch(chunk, score_cache)
                _, unlearn_old, unlearn_new = batch['masks']
                active = unlearn_old | unlearn_new
                d_old, d_new = self._pair_distances(batch, active, score_cache)
                old_loses = unlearn_old[active]
                agreement = torch.where(old_loses, d_new < d_old, d_old < d_new)
                agreements += int(agreement.sum().item())
                removed.update(self._unlearned_triples(batch))
                historical = self._historical_alternative_mask(chunk, active.device)
                old_count = int((unlearn_old & historical).sum().item())
                metrics['unlearn_old'] += old_count
                metrics['unlearn_new'] += int(active.sum().item()) - old_count
        unlearn = metrics['unlearn_old'] + metrics['unlearn_new']
        metrics.update({
            'candidates': count,
            'within_snapshot_candidates': count - metrics['cross_snapshot_candidates'],
            'retain': count - unlearn,
            'unlearn': unlearn,
            'unlearn_rank_agreement': round(agreements / unlearn, 4) if unlearn else None,
            'history_retention': round(self._history_retention_score(removed), 4),
        })
        metrics.update({key: round(value, 4) for key, value in metrics.items() if key.endswith('_mean')})
        return metrics

    def _snapshot_conflict_scores(self, facts, chunk_size):
        ids = {triple: idx for idx, triple in enumerate(facts)}
        trust_chunks, distance_chunks = [], []
        evidence_chunks = {name: [] for name in self.EVIDENCE_CHANNELS}
        for start in range(0, len(facts), chunk_size):
            chunk = facts[start:start + chunk_size]
            if not self._ablation_wo_mcv():
                trust, evidence = self.multi_scale_verification(chunk)
                trust_chunks.append(trust)
                for name, values in evidence.items():
                    evidence_chunks[name].append(values)
            triples = torch.tensor(chunk, dtype=torch.long, device=self.args.device)
            distance_chunks.append(self._triple_distance(triples))
        trust = torch.cat(trust_chunks) if trust_chunks else None
        evidence = {name: torch.cat(parts) for name, parts in evidence_chunks.items() if parts}
        return ids, trust, evidence, torch.cat(distance_chunks)

    def _history_retention_score(self, excluded_triples):
        triples = [item for item in self.conflict_discovery().historical
                   if item not in excluded_triples]
        if len(triples) == 0:
            return 0.0
        max_sample = 4096
        if max_sample > 0 and len(triples) > max_sample:
            triples = triples[-max_sample:]

        true_tensor = torch.LongTensor(triples).to(self.args.device)
        neg_tensor = true_tensor.clone()
        num_ent = self.kg.snapshots[self.args.snapshot].num_ent
        neg_tensor[:, 2] = (neg_tensor[:, 2] + 1) % max(num_ent, 1)

        with torch.no_grad():
            true_distance = self._triple_distance(true_tensor)
            neg_distance = self._triple_distance(neg_tensor)
            return (true_distance < neg_distance).double().mean().item()


class TransE(TrustCKGE):
    def car_loss(self, conflict_batch=None):
        snapshot = self.kg.snapshots[self.args.snapshot]
        edges = self._conflict_aware_mae_edges(snapshot.edge_index, snapshot.edge_type, conflict_batch)
        entities, relations = self.embedding('Train')
        entity_recon, relation_recon = self.gcn(entities, relations, *edges)
        return (
            (entity_recon - entities).square().sum(dim=1).mean()
            + (relation_recon - relations).square().sum(dim=1).mean()
        )

    def link_prediction_loss(self, head, rel, tail, label):
        triples = torch.stack((head, rel, tail), dim=1)
        distances = self._triple_distance(triples)
        positives = distances[label > 0]
        negatives = distances[label < 0].reshape(-1, self.args.neg_ratio)
        margin = float(self.args.margin)
        return (positives[:, None] - negatives + margin).relu().mean(dim=1).sum()

    def loss(self, head, rel, tail, label):
        loss = self.link_prediction_loss(head, rel, tail, label)
        use_car = self.args.using_reconstruct_loss == 'True' and float(self.args.reconstruct_weight) > 0
        scu_weight = self._trust_unlearning_weight()
        conflict_batch = None
        if (use_car and not self._ablation_wo_ca_mae()) or scu_weight > 0:
            # Inverse positives are used for link prediction but do not anchor candidate pairs.
            forward = (rel.remainder(2) == 0) & (label > 0)
            anchors = torch.stack((head[forward], rel[forward], tail[forward]), dim=1).tolist()
            conflict_batch = self._prepare_conflict_batch(anchors)
        if use_car:
            loss = loss + float(self.args.reconstruct_weight) * self.car_loss(conflict_batch)
        if scu_weight > 0 and conflict_batch is not None:
            loss = loss + scu_weight * self.selective_unlearning_loss(conflict_batch)
        return loss
