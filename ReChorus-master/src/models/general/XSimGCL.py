
# -*- coding: UTF-8 -*-
# XSimGCL implementation for ReChorus.
# Reference: Official SELFRec XSimGCL implementation.

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.BaseModel import GeneralModel
from models.general.LightGCN import LightGCNBase
from models.general.LightGCN import selfrec_l2_reg_loss
from models.general.LightGCN import pairwise_bpr_loss


class XSimGCL(GeneralModel):

    reader = 'BaseReader'
    runner = 'BaseRunner'

    extra_log_args = [
        'emb_size', 'n_layers', 'eps',
        'cl_rate', 'temperature', 'layer_cl'
    ]

    @staticmethod
    def parse_model_args(parser):

        parser.add_argument('--emb_size', type=int, default=64)
        parser.add_argument('--n_layers', type=int, default=3)
        parser.add_argument('--eps', type=float, default=0.2)
        parser.add_argument('--cl_rate', type=float, default=0.2)
        parser.add_argument('--temperature', type=float, default=0.15)
        parser.add_argument('--layer_cl', type=int, default=1)

        return GeneralModel.parse_model_args(parser)

    def __init__(self, args, corpus):

        super().__init__(args, corpus)

        self.emb_size = args.emb_size
        self.n_layers = args.n_layers
        self.eps = args.eps
        self.cl_rate = args.cl_rate
        self.temperature = args.temperature
        self.layer_cl = args.layer_cl
        self.reg = args.l2

        if self.n_layers < 1:
            raise ValueError('n_layers must be >= 1')

        if not 1 <= self.layer_cl <= self.n_layers:
            raise ValueError(
                'layer_cl must be between 1 and n_layers'
            )

        if self.eps < 0 or self.cl_rate < 0:
            raise ValueError(
                'eps and cl_rate must be non-negative'
            )

        if self.temperature <= 0:
            raise ValueError('temperature must be positive')

        norm_adj = LightGCNBase.build_adjmat(
            corpus.n_users,
            corpus.n_items,
            corpus.train_clicked_set
        )

        self.encoder = XSimGCLEncoder(
            user_count=corpus.n_users,
            item_count=corpus.n_items,
            emb_size=self.emb_size,
            norm_adj=norm_adj,
            n_layers=self.n_layers,
            eps=self.eps,
            layer_cl=self.layer_cl
        )

    def customize_parameters(self):
        # Explicit L2 regularization is implemented in loss().
        return [{
            'params': [
                p for p in self.parameters()
                if p.requires_grad
            ],
            'weight_decay': 0.0
        }]

    def forward(self, feed_dict):

        users = feed_dict['user_id'].long()
        items = feed_dict['item_id'].long()

        # XSimGCL:
        # perturbed representation for training,
        # clean representation for evaluation.
        user_all, item_all, user_cl, item_cl = self.encoder(
            perturbed=self.training
        )

        user_emb = user_all[users]
        item_emb = item_all[items]

        prediction = (
            user_emb.unsqueeze(1) * item_emb
        ).sum(dim=-1)

        out_dict = {
            'prediction': prediction
        }

        if self.training:

            pos_items = feed_dict['pos_item_id'].long()

            unique_users = torch.unique(users)
            unique_items = torch.unique(pos_items)

            out_dict.update({

                # Final-layer recommendation representation.
                'user_view1':
                    user_all[unique_users],

                # Selected intermediate-layer representation.
                'user_view2':
                    user_cl[unique_users],

                'item_view1':
                    item_all[unique_items],

                'item_view2':
                    item_cl[unique_items],

                # SELFRec-style recommendation regularization.
                'reg_user_emb': user_emb,

                'reg_pos_item_emb': item_all[pos_items]

            })

        return out_dict

    def info_nce(self, view1, view2):

        view1 = F.normalize(
            view1,
            p=2,
            dim=1
        )

        view2 = F.normalize(
            view2,
            p=2,
            dim=1
        )

        logits = torch.matmul(
            view1,
            view2.transpose(0, 1)
        ) / self.temperature

        labels = torch.arange(
            view1.size(0),
            device=view1.device
        )

        return F.cross_entropy(
            logits,
            labels
        )

    def loss(self, out_dict):

        rec_loss = pairwise_bpr_loss(
            out_dict['prediction']
        )

        batch_size = out_dict['reg_user_emb'].shape[0]

        reg_loss = selfrec_l2_reg_loss(
            self.reg,
            out_dict['reg_user_emb'],
            out_dict['reg_pos_item_emb']
        ) / batch_size

        user_cl_loss = self.info_nce(
            out_dict['user_view1'],
            out_dict['user_view2']
        )

        item_cl_loss = self.info_nce(
            out_dict['item_view1'],
            out_dict['item_view2']
        )

        cl_loss = user_cl_loss + item_cl_loss

        return rec_loss + reg_loss + self.cl_rate * cl_loss

    class Dataset(GeneralModel.Dataset):

        def _get_feed_dict(self, index):

            feed_dict = super()._get_feed_dict(index)

            feed_dict['pos_item_id'] = np.int64(
                self.data['item_id'][index]
            )

            return feed_dict


class XSimGCLEncoder(nn.Module):

    def __init__(
        self,
        user_count,
        item_count,
        emb_size,
        norm_adj,
        n_layers=3,
        eps=0.2,
        layer_cl=1
    ):
        super().__init__()

        self.user_count = user_count
        self.item_count = item_count
        self.emb_size = emb_size
        self.n_layers = n_layers
        self.eps = eps
        self.layer_cl = layer_cl

        self.embedding_dict = nn.ParameterDict({

            'user_emb': nn.Parameter(
                nn.init.xavier_uniform_(
                    torch.empty(user_count, emb_size)
                )
            ),

            'item_emb': nn.Parameter(
                nn.init.xavier_uniform_(
                    torch.empty(item_count, emb_size)
                )
            )

        })

        coo = norm_adj.tocoo()

        indices = torch.from_numpy(
            np.vstack(
                (coo.row, coo.col)
            ).astype(np.int64)
        )

        values = torch.from_numpy(
            coo.data.astype(np.float32)
        )

        sparse_adj = torch.sparse_coo_tensor(
            indices,
            values,
            coo.shape,
            dtype=torch.float32
        ).coalesce()

        self.register_buffer(
            'sparse_norm_adj',
            sparse_adj
        )

    def forward(self, perturbed=False):

        ego_embeddings = torch.cat(
            [
                self.embedding_dict['user_emb'],
                self.embedding_dict['item_emb']
            ],
            dim=0
        )

        # XSimGCL aggregates E(1), ..., E(L).
        # E(0) is excluded from recommendation aggregation.
        all_embeddings = []

        all_embeddings_cl = ego_embeddings

        for k in range(self.n_layers):

            ego_embeddings = torch.sparse.mm(
                self.sparse_norm_adj,
                ego_embeddings
            )

            if perturbed:

                random_noise = torch.rand_like(
                    ego_embeddings
                )

                random_noise = F.normalize(
                    random_noise,
                    p=2,
                    dim=-1
                )

                ego_embeddings = (
                    ego_embeddings
                    + torch.sign(ego_embeddings)
                    * random_noise
                    * self.eps
                )

            all_embeddings.append(ego_embeddings)

            if k == self.layer_cl - 1:
                all_embeddings_cl = ego_embeddings

        final_embeddings = torch.stack(
            all_embeddings,
            dim=1
        ).mean(dim=1)

        user_all, item_all = torch.split(
            final_embeddings,
            [
                self.user_count,
                self.item_count
            ],
            dim=0
        )

        user_cl, item_cl = torch.split(
            all_embeddings_cl,
            [
                self.user_count,
                self.item_count
            ],
            dim=0
        )

        return (
            user_all,
            item_all,
            user_cl,
            item_cl
        )
