from src.utils import *
from torch import Tensor

class BaseModel(nn.Module):
    def __init__(self, args, kg):
        super(BaseModel, self).__init__()
        self.args = args
        self.kg = kg  # information of snapshot sequence, self.kg.snapshots[i] is the i-th snapshot
        self.LeakyReLU = nn.LeakyReLU(0.2)

        self.ent_embeddings_list = nn.ParameterList()
        self.ent_embeddings_list.append(nn.Parameter(Tensor(self.kg.snapshots[0].num_ent, self.args.emb_dim).to(self.args.device).double()))
        
        self.expand_ent_embeddings = None
        
        self.rel_embeddings = nn.Parameter(Tensor(self.kg.snapshots[0].num_rel, self.args.emb_dim).to(self.args.device).double())
        xavier_normal_(self.ent_embeddings_list[0])
        xavier_normal_(self.rel_embeddings)
        if self.args.Parameter_cut == 'True':
            self.valid_vectors = []

            self.valid_vectors.append(list(range(0,self.kg.snapshots[0].num_ent)))
            
            self.unvalid_vectors = []

            self.unvalid_vectors.append(list())
            
            self.unvalid_to_oldIndex = []

            self.unvalid_to_oldIndex.append(list())

            self.recontruct_vectors = []

        '''loss function'''
        self.margin_loss_func = nn.MarginRankingLoss(margin=float(self.args.margin), reduction="sum")#.to(self.args.device)  #
    
    def init_expanded_parameters(self):
        self.expand_ent_embeddings = nn.Parameter(Tensor(self.kg.snapshots[self.args.snapshot].num_ent,self.args.emb_dim).to(self.args.device).double())
        xavier_normal_(self.expand_ent_embeddings)

        new_ent_embeddings = self.expand_ent_embeddings.data

        last_ent_embeddings,_ = self.embedding('switch')

        new_ent_embeddings[:self.kg.snapshots[self.args.snapshot - 1].num_ent] = last_ent_embeddings[:self.kg.snapshots[self.args.snapshot - 1].num_ent].data
        self.expand_ent_embeddings = nn.Parameter(new_ent_embeddings)
    
    def reinit_param(self):
        '''
        Re-initialize all model parameters
        '''
        for n, p in self.named_parameters():
            if p.requires_grad:
                xavier_normal_(p)

    def expand_embedding_size(self):
        '''
        Initialize entity and relation embeddings for next snapshot
        '''
        ent_embeddings = nn.Embedding(self.kg.snapshots[self.args.snapshot + 1].num_ent, self.args.emb_dim).to(
            self.args.device).double()
        rel_embeddings = nn.Embedding(self.kg.snapshots[self.args.snapshot + 1].num_rel, self.args.emb_dim).to(
            self.args.device).double()
        xavier_normal_(ent_embeddings.weight)
        xavier_normal_(rel_embeddings.weight)
        return deepcopy(ent_embeddings), deepcopy(rel_embeddings)

    def store_old_parameters(self):
        '''
        Store the learned model after training on a snapshot
        '''
        for name, param in self.named_parameters():
            name = name.replace('.', '_')
            if param.requires_grad:
                value = param.data
                self.register_buffer('old_data_{}'.format(name), value.clone().detach())

    def initialize_old_data(self):
        '''
        Initialize the storage of old parameters
        '''
        for n, p in self.named_parameters():
            if p.requires_grad:
                n = n.replace('.', '_')
                self.register_buffer('old_data_{}'.format(n), p.data.clone())

    def isolate_parameters(self):
        for item in self.ent_embeddings_list:
            item.requires_grad = False
            
    def combine(self):
        if self.expand_ent_embeddings is not None:
            self.ent_embeddings_list.append(self.expand_ent_embeddings)
            self.expand_ent_embeddings = None
            # for name, param in self.named_parameters():
            #     name_ = name.replace('.', '_')
            #     if 'ent_embeddings' in name_:
            #         value = param.data
            #         self.register_buffer('old_weight_{}'.format(name_), value)
            #         # self.register_buffer('old_data_{}'.format(name_), torch.tensor([[]]))
            
    def embedding_to_detach(self,ss_id):
        self.ent_embeddings_list[ss_id].requires_grad = False
        self.ent_embeddings_list[ss_id].detach()
    
    def expand_rel_embedding_size(self):
        '''
        Initialize relation embeddings for next snapshot
        '''
        rel_embeddings = nn.Parameter(Tensor(self.kg.snapshots[self.args.snapshot + 1].num_rel, self.args.emb_dim)).to(self.args.device).double()
        xavier_normal_(rel_embeddings)
        return rel_embeddings.clone()
    
    def expand_ent_embedding_size(self):
        '''
        Initialize entity embeddings for next snapshot
        '''
        ent_embeddings = Tensor(self.kg.snapshots[self.args.snapshot + 1].num_ent, self.args.emb_dim).to(self.args.device).double()
        xavier_normal_(ent_embeddings)
        return ent_embeddings.clone()
    
    def embedding(self, stage=None):
        '''
        :param stage: Train / Valid / Test
        :return: entity and relation embeddings
        '''
        if stage == 'Train':
            # store gcn_embedding
            if self.expand_ent_embeddings is not None:
                # snapshot > 0
                return self.expand_ent_embeddings,self.rel_embeddings
            else:
                # snapshot = 0
                return self.ent_embeddings_list[0],self.rel_embeddings
        elif stage == 'switch':
            if self.args.Parameter_cut == 'True' and self.args.snapshot > 0:

                last_ent_embeddings = torch.cat([self.ent_embeddings_list[0].data,torch.zeros(self.kg.snapshots[self.args.snapshot].num_ent - self.ent_embeddings_list[0].shape[0],self.args.emb_dim).to(self.args.device).double()])
                for index in range(1,self.args.snapshot+1):
                    try:
                        indice = self.valid_vectors[index]
                        last_ent_embeddings[indice] = self.ent_embeddings_list[index].data
                    except:
                        print("except\n")
                return last_ent_embeddings,self.rel_embeddings
            else:
                return self.ent_embeddings_list[-1],self.rel_embeddings
        elif stage == 'Valid':
            if self.expand_ent_embeddings is not None:
                # snapshot > 0
                return self.expand_ent_embeddings,self.rel_embeddings
            else:
                # snapshot = 0
                return self.ent_embeddings_list[0],self.rel_embeddings
        elif stage == 'Test':
            if self.args.Parameter_cut == "True":
                last_ent_embeddings_list = []
                last_ent_embeddings_list.append(self.ent_embeddings_list[0].data)
                for index in range(1,self.args.snapshot + 1):
                    indice = self.valid_vectors[index]
                    temp_ent_embedding = torch.cat([self.ent_embeddings_list[index],torch.zeros(self.kg.snapshots[index].num_ent - self.ent_embeddings_list[index].shape[0],self.args.emb_dim).double().to(self.args.device)])
                    temp_ent_embedding[indice] = self.ent_embeddings_list[index]
                    unindice = np.array(self.unvalid_vectors[index])
                    unvalid_to_oldIndex = self.unvalid_to_oldIndex[index]
                    if len(unindice) != 0:
                        for i in range(0,index):
                            mask = (np.array(unvalid_to_oldIndex) == i)
                            test = list(unindice[mask])

                            temp_ent_embedding[unindice[mask]] = last_ent_embeddings_list[i][unindice[mask]]
                    last_ent_embeddings_list.append(temp_ent_embedding)
                return last_ent_embeddings_list,self.rel_embeddings
            else:
                return self.ent_embeddings_list,self.rel_embeddings
    
    def new_loss(self, head, rel, tail=None, label=None):
        '''
        :param head: subject entity
        :param rel: relation
        :param tail: object entity
        :param label: positive or negative facts
        :return: loss of new facts
        '''
        return self.margin_loss(head, rel, tail, label)/head.size(0)


    def margin_loss(self, head, rel, tail, label=None):
        '''
        Pair Wise Margin loss: L1-norm(s + r - o)
        :param head:
        :param rel:
        :param tail:
        :param label:
        :return:
        '''
        ent_embeddings, rel_embeddings = self.embedding('Train')

        s = torch.index_select(ent_embeddings, 0, head)
        r = torch.index_select(rel_embeddings, 0, rel)
        o = torch.index_select(ent_embeddings, 0, tail)
        score = self.score_fun(s, r, o)
        p_score, n_score = self.split_pn_score(score, label)
        y = torch.Tensor([-1]).to(self.args.device)
        loss = self.margin_loss_func(p_score, n_score, y)
        return loss

    def split_pn_score(self, score, label):
        '''
        Get the scores of positive and negative facts
        :param score: scores of all facts
        :param label: positive facts: 1, negative facts: -1
        :return:
        '''
        p_score = score[torch.where(label>0)]
        n_score = (score[torch.where(label<0)]).reshape(-1, self.args.neg_ratio).mean(dim=1)
        return p_score, n_score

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
        :param stage: object entity id
        :return: scores of all candidate facts
        '''

        '''get entity and relation embeddings'''
        if stage != 'Test':
            num_ent = self.kg.snapshots[self.args.snapshot].num_ent
        else:
            num_ent = self.kg.snapshots[self.args.snapshot_test].num_ent
        
        stage = 'Test'
        ent_embeddings_list, rel_embeddings = self.embedding(stage)
        
        score_all = None
        sub_mask_all = None
        obj_mask_all = None
        r = torch.index_select(rel_embeddings, 0, rel)
        r_norm = self.norm_rel(r)
        
        attention_all = None
        idx = 0
        
        index_module = 0
        for t in range(len(ent_embeddings_list)):
            item = ent_embeddings_list[index_module]
            index_module += 1
            sub_mask = (sub >= 0) & (sub < item.shape[0])
            obj_mask = (obj >= 0) & (obj < item.shape[0])
            
            
            train_ent2rel = self.kg.snapshots[idx].train_ent2rel
            
            if num_ent > train_ent2rel.shape[0]:
                train_ent2rel = np.concatenate((train_ent2rel,np.zeros((num_ent - train_ent2rel.shape[0],train_ent2rel.shape[1]))),axis = 0)
            else:
                train_ent2rel = train_ent2rel[:num_ent]

            sub_cpu = sub.cpu().detach().numpy()
            sub_r_index = Tensor(train_ent2rel[sub_cpu,:]).to(self.args.device)
            if sub_r_index.shape[1] < rel_embeddings.shape[0]:
                sub_r_index = torch.cat([sub_r_index,torch.zeros(sub_r_index.shape[0],rel_embeddings.shape[0] - sub_r_index.shape[1]).to(self.args.device)],dim = 1)

            idx = idx + 1

            sub_r_embedding = sub_r_index.unsqueeze(2) * rel_embeddings
            norm_matrix1 = torch.norm(sub_r_embedding,dim=2)
            attention = torch.einsum('brd,bd->br',sub_r_embedding,r)
            # attention = self.LeakyReLU(attention) 

            nonzero_mask1 = norm_matrix1 > 0
            norm_matrix1 = torch.where(nonzero_mask1,norm_matrix1,torch.tensor(1.0))
            norm_matrix2 = torch.norm(r,dim=1).unsqueeze(1)
            cos_attention = attention/(norm_matrix1 * norm_matrix2)
            relation_mask = (sub_r_index > 0).to(cos_attention.dtype)
            relation_count = relation_mask.sum(dim=1).clamp(min=1.0)
            attention = (cos_attention * relation_mask).sum(dim=1) / relation_count

            attention[~sub_mask] = 0
            attention[~obj_mask] = 0
            if attention_all is None:
                attention_all = attention.unsqueeze(1)
            else:
                attention_all = torch.cat([attention_all,attention.unsqueeze(1)],dim = 1)
        
        
        attention_all = nn.Softmax(dim = -1)(attention_all)
        if self.args.wo_adaptive == 'True':
            attention_all = torch.ones_like(attention_all) / attention_all.size(-1)
                        
        index_module = 0
        with torch.no_grad():
            for t in range(len(self.ent_embeddings_list)):
                item = ent_embeddings_list[index_module]
                sub_mask = (sub >= 0) & (sub < item.shape[0])
                obj_mask = (obj >= 0) & (obj < item.shape[0])
                item = item[:num_ent]
                item = torch.cat([item,torch.zeros(num_ent - item.shape[0],self.args.emb_dim).to(self.args.device)],dim=0)
                s = torch.index_select(item, 0, sub)
                
                o_all = item[:num_ent]
                s = self.norm_ent(s)
                
                o_all = self.norm_ent(o_all)

                pred_o = s + r_norm

                score = 9.0 - torch.norm(pred_o.unsqueeze(1) - o_all, p=1, dim=2)
                score[~sub_mask] = 0
                score[~obj_mask] = 0
                if score_all is None:
                    score_all = score * attention_all[:,index_module].unsqueeze(1)
                else:
                    score_all += score * attention_all[:,index_module].unsqueeze(1)
                    
                index_module += 1
            return score_all, torch.sum(attention_all, dim=0)

    def predict_Valid(self, sub, rel,stage='Valid'):
        num_ent = self.kg.snapshots[self.args.snapshot].num_ent
        stage='Valid'
        ent_embeddings, rel_embeddings = self.embedding(stage)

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

    def find_triples(self, index, head_entity_id):
        train_facts = self.kg.snapshots[index].train_new
        output_triples = []
        for (s,r,o) in train_facts:
            if head_entity_id.item() == s or head_entity_id.item() == o:
                output_triples.append((self.kg.entity_id2name[s],self.kg.id2relation[r],self.kg.entity_id2name[o]))
        
        return output_triples
