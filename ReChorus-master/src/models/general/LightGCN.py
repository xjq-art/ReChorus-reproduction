
# -*- coding: UTF-8 -*-
# LightGCN implementation for ReChorus.
# Reference: Official SELFRec LightGCN implementation.
# Sparse adjacency construction for large datasets.

import numpy as np
import torch
import torch.nn as nn
import scipy.sparse as sp

from models.BaseModel import GeneralModel
from models.BaseImpressionModel import ImpressionModel


def selfrec_l2_reg_loss(reg, *embeddings):
    """SELFRec-style L2 regularization."""
    emb_loss = 0.0

    for emb in embeddings:
        emb_loss = emb_loss + torch.norm(
            emb, p=2
        ) / emb.shape[0]

    return reg * emb_loss


def pairwise_bpr_loss(predictions):
    """Pairwise BPR loss, supporting one or more negative items."""

    pos_pred = predictions[:, 0:1]
    neg_pred = predictions[:, 1:]

    if neg_pred.size(1) == 0:
        raise ValueError(
            "BPR requires at least one negative item."
        )

    return -torch.log(
        1e-5 + torch.sigmoid(pos_pred - neg_pred)
    ).mean()


class LightGCNBase(object):

    @staticmethod
    def parse_model_args(parser):
        parser.add_argument(
            '--emb_size',
            type=int,
            default=64
        )

        parser.add_argument(
            '--n_layers',
            type=int,
            default=3
        )

        return parser

    @staticmethod
    def build_adjmat(
        user_count,
        item_count,
        train_mat,
        selfloop_flag=False
    ):

        # --------------------------------------------------
        # 1. Construct sparse user-item interaction matrix.
        # --------------------------------------------------

        rows = []
        cols = []

        for user, items in train_mat.items():

            for item in items:
                rows.append(user)
                cols.append(item)

        rows = np.asarray(rows, dtype=np.int64)
        cols = np.asarray(cols, dtype=np.int64)

        data = np.ones(
            len(rows),
            dtype=np.float32
        )

        R = sp.coo_matrix(
            (data, (rows, cols)),
            shape=(user_count, item_count),
            dtype=np.float32
        ).tocsr()

        # Ensure binary interaction values.
        R.sum_duplicates()

        if R.nnz > 0:
            R.data[:] = 1.0

        # --------------------------------------------------
        # 2. Construct bipartite adjacency matrix.
        #
        #       [ 0   R   ]
        #   A = [         ]
        #       [ R.T  0  ]
        #
        # IMPORTANT:
        # Use sparse block construction.
        # Never use LIL slice assignment here.
        # --------------------------------------------------

        adj_mat = sp.bmat(
            [
                [None, R],
                [R.T, None]
            ],
            format='csr',
            dtype=np.float32
        )

        # --------------------------------------------------
        # 3. Optional self-loop.
        # --------------------------------------------------

        if selfloop_flag:

            adj_mat = adj_mat + sp.eye(
                user_count + item_count,
                dtype=np.float32,
                format='csr'
            )

        # --------------------------------------------------
        # 4. Symmetric normalization:
        #
        #    D^(-1/2) * A * D^(-1/2)
        # --------------------------------------------------

        rowsum = np.asarray(
            adj_mat.sum(axis=1)
        ).flatten()

        d_inv_sqrt = np.power(
            rowsum + 1e-10,
            -0.5
        )

        d_inv_sqrt[np.isinf(d_inv_sqrt)] = 0.0

        d_mat_inv_sqrt = sp.diags(
            d_inv_sqrt,
            format='csr'
        )

        norm_adj_mat = (
            d_mat_inv_sqrt
            @ adj_mat
            @ d_mat_inv_sqrt
        )

        return norm_adj_mat.tocsr()

    def _base_init(self, args, corpus):

        self.emb_size = args.emb_size
        self.n_layers = args.n_layers

        self.norm_adj = self.build_adjmat(
            corpus.n_users,
            corpus.n_items,
            corpus.train_clicked_set
        )

        self._base_define_params()

        self.apply(self.init_weights)

    def _base_define_params(self):

        self.encoder = LGCNEncoder(
            self.user_num,
            self.item_num,
            self.emb_size,
            self.norm_adj,
            self.n_layers
        )

    def forward(self, feed_dict):

        self.check_list = []

        users = feed_dict['user_id'].long()
        items = feed_dict['item_id'].long()

        user_emb, item_emb = self.encoder(
            users,
            items
        )

        prediction = (
            user_emb.unsqueeze(1) * item_emb
        ).sum(dim=-1)

        return {
            'prediction': prediction.view(
                feed_dict['batch_size'],
                -1
            )
        }


class LightGCN(GeneralModel, LightGCNBase):

    reader = 'BaseReader'
    runner = 'BaseRunner'

    extra_log_args = [
        'emb_size',
        'n_layers',
        'batch_size'
    ]

    @staticmethod
    def parse_model_args(parser):

        parser = LightGCNBase.parse_model_args(parser)

        return GeneralModel.parse_model_args(parser)

    def __init__(self, args, corpus):

        GeneralModel.__init__(
            self,
            args,
            corpus
        )

        self.reg = args.l2

        self._base_init(
            args,
            corpus
        )

    def customize_parameters(self):

        # Explicit regularization is implemented in loss().
        return [{
            'params': [
                p for p in self.parameters()
                if p.requires_grad
            ],
            'weight_decay': 0.0
        }]

    def forward(self, feed_dict):

        out_dict = LightGCNBase.forward(
            self,
            feed_dict
        )

        if self.training:

            users = feed_dict['user_id'].long()
            items = feed_dict['item_id'].long()
            pos_items = feed_dict['pos_item_id'].long()

            # Recover negative items after candidate shuffling.
            neg_mask = (
                items != pos_items.unsqueeze(1)
            )

            neg_items = items[neg_mask].reshape(
                items.shape[0],
                -1
            )

            embedding_dict = self.encoder.embedding_dict

            out_dict.update({

                'reg_user_emb':
                    embedding_dict['user_emb'][users],

                'reg_pos_item_emb':
                    embedding_dict['item_emb'][pos_items],

                'reg_neg_item_emb':
                    embedding_dict['item_emb'][neg_items]

            })

        return out_dict

    def loss(self, out_dict):

        rec_loss = pairwise_bpr_loss(
            out_dict['prediction']
        )

        user_emb = out_dict['reg_user_emb']
        pos_emb = out_dict['reg_pos_item_emb']
        neg_emb = out_dict['reg_neg_item_emb']

        batch_size = user_emb.shape[0]

        reg_loss = selfrec_l2_reg_loss(
            self.reg,
            user_emb,
            pos_emb,
            neg_emb
        ) / batch_size

        return rec_loss + reg_loss

    class Dataset(GeneralModel.Dataset):

        def _get_feed_dict(self, index):

            feed_dict = super()._get_feed_dict(index)

            feed_dict['pos_item_id'] = np.int64(
                self.data['item_id'][index]
            )

            return feed_dict


class LightGCNImpression(
    ImpressionModel,
    LightGCNBase
):

    reader = 'ImpressionReader'
    runner = 'ImpressionRunner'

    extra_log_args = [
        'emb_size',
        'n_layers',
        'batch_size'
    ]

    @staticmethod
    def parse_model_args(parser):

        parser = LightGCNBase.parse_model_args(parser)

        return ImpressionModel.parse_model_args(parser)

    def __init__(self, args, corpus):

        ImpressionModel.__init__(
            self,
            args,
            corpus
        )

        self._base_init(
            args,
            corpus
        )

    def forward(self, feed_dict):

        return LightGCNBase.forward(
            self,
            feed_dict
        )


class LGCNEncoder(nn.Module):

    def __init__(
        self,
        user_count,
        item_count,
        emb_size,
        norm_adj,
        n_layers=3
    ):

        super().__init__()

        self.user_count = user_count
        self.item_count = item_count
        self.emb_size = emb_size

        self.layers = [emb_size] * n_layers

        # --------------------------------------------------
        # Trainable user/item embeddings.
        # --------------------------------------------------

        self.embedding_dict = nn.ParameterDict({

            'user_emb': nn.Parameter(
                nn.init.xavier_uniform_(
                    torch.empty(
                        user_count,
                        emb_size
                    )
                )
            ),

            'item_emb': nn.Parameter(
                nn.init.xavier_uniform_(
                    torch.empty(
                        item_count,
                        emb_size
                    )
                )
            )

        })

        # --------------------------------------------------
        # Convert scipy sparse matrix to torch sparse tensor.
        # --------------------------------------------------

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

    def forward(self, users, items):

        # Initial embeddings E(0).
        ego_embeddings = torch.cat(
            [
                self.embedding_dict['user_emb'],
                self.embedding_dict['item_emb']
            ],
            dim=0
        )

        # LightGCN aggregates E(0), E(1), ..., E(L).
        all_embeddings = [
            ego_embeddings
        ]

        # Graph propagation.
        for _ in self.layers:

            ego_embeddings = torch.sparse.mm(
                self.sparse_norm_adj,
                ego_embeddings
            )

            all_embeddings.append(
                ego_embeddings
            )

        # Mean aggregation.
        final_embeddings = torch.stack(
            all_embeddings,
            dim=1
        ).mean(dim=1)

        # Split user/item representations.
        user_all, item_all = torch.split(
            final_embeddings,
            [
                self.user_count,
                self.item_count
            ],
            dim=0
        )

        return (
            user_all[users],
            item_all[items]
        )
