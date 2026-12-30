import numpy as np
import torch
from torch import Tensor, nn
from torch.nn.init import xavier_normal_


class BaseModel(nn.Module):
    def __init__(self, args, kg):
        super().__init__()
        self.args = args
        self.kg = kg
        first = kg.snapshots[0]
        self.ent_embeddings_list = nn.ParameterList([self._new_embeddings(first.num_ent)])
        self.expand_ent_embeddings = None
        self.rel_embeddings = self._new_embeddings(first.num_rel)
        if args.Parameter_cut == 'True':
            self.valid_vectors = [list(range(first.num_ent))]
            self.unvalid_vectors = [[]]
            self.unvalid_to_oldIndex = [[]]

    def _new_embeddings(self, count):
        weights = torch.empty(count, self.args.emb_dim, device=self.args.device, dtype=torch.double)
        return nn.Parameter(xavier_normal_(weights))

    @torch.no_grad()
    def init_expanded_parameters(self):
        current = self.args.snapshot
        old_count = self.kg.snapshots[current - 1].num_ent
        self.expand_ent_embeddings = self._new_embeddings(self.kg.snapshots[current].num_ent)
        previous, _ = self.embedding('switch')
        self.expand_ent_embeddings[:old_count] = previous[:old_count]

    def isolate_parameters(self):
        for item in self.ent_embeddings_list:
            item.requires_grad_(False)

    def combine(self):
        if self.expand_ent_embeddings is not None:
            self.ent_embeddings_list.append(self.expand_ent_embeddings)
            self.expand_ent_embeddings = None

    def embedding_to_detach(self, ss_id):
        self.ent_embeddings_list[ss_id].requires_grad_(False)

    def embedding(self, stage):
        if stage in ('Train', 'Valid'):
            entities = self.expand_ent_embeddings
            if entities is None:
                entities = self.ent_embeddings_list[0]
            return entities, self.rel_embeddings

        if stage == 'switch':
            if self.args.Parameter_cut != 'True' or self.args.snapshot == 0:
                return self.ent_embeddings_list[-1], self.rel_embeddings
            # The upcoming snapshot has no stored table until combine().
            count = self.kg.snapshots[self.args.snapshot].num_ent
            entities = self.rel_embeddings.new_zeros(count, self.args.emb_dim)
            for indices, table in zip(self.valid_vectors, self.ent_embeddings_list):
                entities[indices] = table.detach()
            return entities, self.rel_embeddings

        if stage == 'Test':
            if self.args.Parameter_cut != 'True':
                return self.ent_embeddings_list, self.rel_embeddings
            tables = [self.ent_embeddings_list[0].detach()]
            for index in range(1, self.args.snapshot + 1):
                table = self.ent_embeddings_list[index]
                count = self.kg.snapshots[index].num_ent
                entities = table.new_zeros(count, self.args.emb_dim)
                entities[self.valid_vectors[index]] = table
                missing = np.asarray(self.unvalid_vectors[index], dtype=np.int64)
                sources = np.asarray(self.unvalid_to_oldIndex[index])
                for previous in range(index):
                    rows = missing[sources == previous]
                    entities[rows] = tables[previous][rows]
                tables.append(entities)
            return tables, self.rel_embeddings

    def score_fun(self, s, r, o):
        '''
        score function f(s, r, o) = L1-norm(s + r - o)
        :param h:
        :param r:
        :param t:
        :return:
        '''
        s = self.norm_ent(s)
        r = self.norm_rel(r)
        o = self.norm_ent(o)
        return torch.norm(s + r - o, 1, -1)

    def predict(self, sub, rel, obj, stage='Valid'):
        '''
        Scores all candidate facts for evaluation
        :param head: subject entity id
        :param rel: relation id
        :param obj: object entity id
        :return: scores of all candidate facts
        '''

        snapshot = self.args.snapshot_test if stage == 'Test' else self.args.snapshot
        num_ent = self.kg.snapshots[snapshot].num_ent
        ent_embeddings_list, rel_embeddings = self.embedding('Test')
        r = torch.index_select(rel_embeddings, 0, rel)
        r_norm = self.norm_rel(r)
        norm_matrix2 = torch.norm(r, dim=1).unsqueeze(1)
        sub_cpu = sub.detach().cpu().numpy()
        attentions = []
        for idx, item in enumerate(ent_embeddings_list):
            sub_mask = (sub >= 0) & (sub < item.shape[0])
            obj_mask = (obj >= 0) & (obj < item.shape[0])

            train_ent2rel = self.kg.snapshots[idx].train_ent2rel

            if num_ent > train_ent2rel.shape[0]:
                train_ent2rel = np.concatenate((train_ent2rel,np.zeros((num_ent - train_ent2rel.shape[0],train_ent2rel.shape[1]))),axis = 0)
            else:
                train_ent2rel = train_ent2rel[:num_ent]

            sub_r_index = Tensor(train_ent2rel[sub_cpu,:]).to(self.args.device)
            if sub_r_index.shape[1] < rel_embeddings.shape[0]:
                sub_r_index = torch.cat([sub_r_index,torch.zeros(sub_r_index.shape[0],rel_embeddings.shape[0] - sub_r_index.shape[1]).to(self.args.device)],dim = 1)

            sub_r_embedding = sub_r_index.unsqueeze(2) * rel_embeddings
            norm_matrix1 = torch.norm(sub_r_embedding,dim=2)
            attention = torch.einsum('brd,bd->br',sub_r_embedding,r)

            nonzero_mask1 = norm_matrix1 > 0
            norm_matrix1 = torch.where(nonzero_mask1,norm_matrix1,torch.tensor(1.0))
            cos_attention = attention/(norm_matrix1 * norm_matrix2)
            relation_mask = (sub_r_index > 0).to(cos_attention.dtype)
            relation_count = relation_mask.sum(dim=1).clamp(min=1.0)
            attention = (cos_attention * relation_mask).sum(dim=1) / relation_count

            attention[~sub_mask] = 0
            attention[~obj_mask] = 0
            attentions.append(attention)

        attention_all = torch.stack(attentions, dim=1).softmax(dim=-1)
        if self.args.wo_adaptive == 'True':
            attention_all = torch.ones_like(attention_all) / attention_all.size(-1)

        score_all = None
        with torch.no_grad():
            for idx, item in enumerate(ent_embeddings_list):
                sub_mask = (sub >= 0) & (sub < item.shape[0])
                obj_mask = (obj >= 0) & (obj < item.shape[0])
                item = item[:num_ent]
                if item.shape[0] < num_ent:
                    item = torch.cat([item, item.new_zeros(num_ent - item.shape[0], self.args.emb_dim)])
                s = self.norm_ent(torch.index_select(item, 0, sub))
                o_all = self.norm_ent(item)
                pred_o = s + r_norm

                score = 9.0 - torch.norm(pred_o.unsqueeze(1) - o_all, p=1, dim=2)
                score[~sub_mask] = 0
                score[~obj_mask] = 0
                weighted = score * attention_all[:, idx].unsqueeze(1)
                if score_all is None:
                    score_all = weighted
                else:
                    score_all += weighted
            return score_all, torch.sum(attention_all, dim=0)

    def predict_Valid(self, sub, rel,stage='Valid'):
        num_ent = self.kg.snapshots[self.args.snapshot].num_ent
        ent_embeddings, rel_embeddings = self.embedding('Valid')

        s = torch.index_select(ent_embeddings, 0, sub)
        o_all = ent_embeddings[:num_ent]
        r = torch.index_select(rel_embeddings, 0, rel)
        s = self.norm_ent(s)
        r = self.norm_rel(r)
        o_all = self.norm_ent(o_all)
        '''s + r - o'''
        pred_o = s + r

        score = 9.0 - torch.norm(pred_o.unsqueeze(1) - o_all, p=1, dim=2)
        score = torch.sigmoid(score)

        return score

    def norm_rel(self, r):
        return nn.functional.normalize(r, 2, -1)

    def norm_ent(self, e):
        return nn.functional.normalize(e, 2, -1)
