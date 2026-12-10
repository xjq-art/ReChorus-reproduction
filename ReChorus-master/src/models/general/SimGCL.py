
# -*- coding: UTF-8 -*-
# SimGCL implementation for ReChorus.
# Reference: Official SELFRec SimGCL implementation.

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.BaseModel import GeneralModel
from models.general.LightGCN import LightGCNBase
from models.general.LightGCN import selfrec_l2_reg_loss
from models.general.LightGCN import pairwise_bpr_loss


class SimGCL(GeneralModel):

    reader = 'BaseReader'
    runner = 'BaseRunner'

    extra_log_args = [
        'emb_size', 'n_layers', 'eps',
        'cl_rate', 'temperature'
    ]

    @staticmethod
    def parse_model_args(parser):

        parser.add_argument('--emb_size', type=int, default=64)
        parser.add_argument('--n_layers', type=int, default=3)
        parser.add_argument('--eps', type=float, default=0.1)
        parser.add_argument('--cl_rate', type=float, default=0.5)
        parser.add_argument('--temperature', type=float, default=0.2)

        return GeneralModel.parse_model_args(parser)

    def __init__(self, args, corpus):
        super().__init__(args, corpus)

        self.emb_size = args.emb_size
        self.n_layers = args.n_layers
        self.eps = args.eps
        self.cl_rate = args.cl_rate
        self.temperature = args.temperature
        self.reg = args.l2

        if self.n_layers < 1:
            raise ValueError('n_layers must be >= 1')

        if self.eps < 0 or self.cl_rate < 0:
            raise ValueError('eps and cl_rate must be non-negative')

        if self.temperature <= 0:
            raise ValueError('temperature must be positive')

        norm_adj = LightGCNBase.build_adjmat(
            corpus.n_users,
            corpus.n_items,
            corpus.train_clicked_set
        )

        self.encoder = SimGCLEncoder(
            user_count=corpus.n_users,
            item_count=corpus.n_items,
            emb_size=self.emb_size,
            norm_adj=norm_adj,
            n_layers=self.n_layers,
            eps=self.eps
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

        # Clean recommendation representation.
        user_all, item_all = self.encoder(
            perturbed=False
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

            # Two independent perturbed graph views.
            user_view1, item_view1 = self.encoder(
                perturbed=True
            )

            user_view2, item_view2 = self.encoder(
                perturbed=True
            )

            out_dict.update({

                'user_view1':
                    user_view1[unique_users],

                'user_view2':
                    user_view2[unique_users],

                'item_view1':
                    item_view1[unique_items],

                'item_view2':
                    item_view2[unique_items],

                # SELFRec-style regularization uses
                # recommendation representations.
                'reg_user_emb': user_emb,

                'reg_pos_item_emb': item_all[pos_items]

            })

        return out_dict

    def info_nce(self, view1, view2):

        view1 = F.normalize(view1, p=2, dim=1)
        view2 = F.normalize(view2, p=2, dim=1)

        logits = torch.matmul(
            view1,
            view2.transpose(0, 1)
        ) / self.temperature

        labels = torch.arange(
            view1.size(0),
            device=view1.device
        )

        # Equivalent to SELFRec InfoNCE.
        return F.cross_entropy(logits, labels)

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


class SimGCLEncoder(nn.Module):

    def __init__(
        self,
        user_count,
        item_count,
        emb_size,
        norm_adj,
        n_layers=3,
        eps=0.1
    ):
        super().__init__()

        self.user_count = user_count
        self.item_count = item_count
        self.emb_size = emb_size
        self.n_layers = n_layers
        self.eps = eps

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

        # SimGCL aggregates E(1), ..., E(L).
        # E(0) is excluded.
        all_embeddings = []

        for _ in range(self.n_layers):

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

        return user_all, item_all
