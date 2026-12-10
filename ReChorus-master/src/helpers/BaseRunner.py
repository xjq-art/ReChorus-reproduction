# -*- coding: UTF-8 -*-

import os
import gc
import torch
import logging
import numpy as np

from time import time
from tqdm import tqdm
from torch.utils.data import DataLoader
from typing import Dict, List

from utils import utils
from models.BaseModel import BaseModel


class BaseRunner(object):

    @staticmethod
    def parse_runner_args(parser):

        parser.add_argument('--epoch', type=int, default=200)
        parser.add_argument('--check_epoch', type=int, default=1)
        parser.add_argument('--test_epoch', type=int, default=-1)
        parser.add_argument('--early_stop', type=int, default=10)

        parser.add_argument(
            '--eval_interval',
            type=int,
            default=5,
            help='Evaluate every N training epochs.'
        )

        parser.add_argument('--lr', type=float, default=1e-3)
        parser.add_argument('--l2', type=float, default=0)

        parser.add_argument('--batch_size', type=int, default=256)
        parser.add_argument('--eval_batch_size', type=int, default=256)

        parser.add_argument('--optimizer', type=str, default='Adam')
        parser.add_argument('--num_workers', type=int, default=5)
        parser.add_argument('--pin_memory', type=int, default=0)

        parser.add_argument('--topk', type=str, default='5,10,20,50')
        parser.add_argument('--metric', type=str, default='NDCG,HR')
        parser.add_argument('--main_metric', type=str, default='')

        return parser

    @staticmethod
    def evaluate_method(
        predictions: np.ndarray,
        topk: list,
        metrics: list
    ) -> Dict[str, float]:

        evaluations = dict()

        gt_rank = (
            predictions >= predictions[:, 0].reshape(-1, 1)
        ).sum(axis=-1)

        for k in topk:

            hit = gt_rank <= k

            for metric in metrics:

                key = '{}@{}'.format(metric, k)

                if metric == 'HR':

                    evaluations[key] = hit.mean()

                elif metric == 'NDCG':

                    evaluations[key] = (
                        hit / np.log2(gt_rank + 1)
                    ).mean()

                else:

                    raise ValueError(
                        'Undefined evaluation metric: {}'.format(metric)
                    )

        return evaluations

    def __init__(self, args):

        self.train_models = args.train

        self.epoch = args.epoch
        self.check_epoch = args.check_epoch
        self.test_epoch = args.test_epoch
        self.early_stop = args.early_stop

        self.eval_interval = max(
            1, args.eval_interval
        )

        self.learning_rate = args.lr
        self.batch_size = args.batch_size
        self.eval_batch_size = args.eval_batch_size

        self.l2 = args.l2
        self.optimizer_name = args.optimizer

        self.num_workers = args.num_workers
        self.pin_memory = args.pin_memory

        self.topk = [
            int(x) for x in args.topk.split(',')
        ]

        self.metrics = [
            m.strip().upper()
            for m in args.metric.split(',')
        ]

        self.main_metric = (
            '{}@{}'.format(
                self.metrics[0],
                self.topk[0]
            )
            if not len(args.main_metric)
            else args.main_metric
        )

        self.main_topk = (
            int(self.main_metric.split('@')[1])
            if '@' in self.main_metric
            else 0
        )

        self.time = None

        self.log_path = os.path.dirname(
            args.log_file
        )

        self.save_appendix = (
            args.log_file.split('/')[-1].split('.')[0]
        )

    def _check_time(self, start=False):

        if self.time is None or start:

            self.time = [time()] * 2

            return self.time[0]

        tmp_time = self.time[1]

        self.time[1] = time()

        return self.time[1] - tmp_time

    def _build_optimizer(self, model):

        logging.info(
            'Optimizer: ' + self.optimizer_name
        )

        optimizer_class = getattr(
            torch.optim,
            self.optimizer_name
        )

        optimizer = optimizer_class(
            model.customize_parameters(),
            lr=self.learning_rate,
            weight_decay=self.l2
        )

        return optimizer

    # =========================================================
    # Training
    # =========================================================

    def train(
        self,
        data_dict: Dict[str, BaseModel.Dataset]
    ):

        model = data_dict['train'].model

        main_metric_results = []
        dev_results = []
        evaluated_epochs = []

        best_metric = -float('inf')
        best_epoch = 0
        best_result = None

        self._check_time(start=True)

        try:

            for epoch in range(1, self.epoch + 1):

                self._check_time()

                gc.collect()

                if torch.cuda.is_available():

                    torch.cuda.empty_cache()

                # Train one epoch.
                loss = self.fit(
                    data_dict['train'],
                    epoch=epoch
                )

                if np.isnan(loss):

                    logging.info(
                        'Loss is NaN. Stop training at %d.',
                        epoch
                    )

                    break

                training_time = self._check_time()

                if (
                    len(model.check_list) > 0
                    and self.check_epoch > 0
                    and (epoch - 1) % self.check_epoch == 0
                ):

                    utils.check(model.check_list)

                logging_str = (
                    'Epoch {:<5} loss={:<.4f} [{:<3.1f} s]'
                    .format(
                        epoch,
                        loss,
                        training_time
                    )
                )

                # Evaluate at epoch 1, every eval_interval,
                # and the final epoch.
                need_eval = (
                    epoch == 1
                    or epoch % self.eval_interval == 0
                    or epoch == self.epoch
                )

                if need_eval:

                    dev_result = self.evaluate(
                        data_dict['dev'],
                        [self.main_topk],
                        self.metrics
                    )

                    current_metric = dev_result[
                        self.main_metric
                    ]

                    dev_results.append(dev_result)

                    main_metric_results.append(
                        current_metric
                    )

                    evaluated_epochs.append(epoch)

                    logging_str += (
                        '    dev=({})'
                        .format(
                            utils.format_metric(dev_result)
                        )
                    )

                    if (
                        current_metric >= best_metric
                        or (
                            hasattr(model, 'stage')
                            and model.stage == 1
                        )
                    ):

                        best_metric = current_metric

                        best_epoch = epoch

                        best_result = dev_result

                        model.save_model()

                        logging_str += ' *'

                else:

                    logging_str += '    (dev skipped)'

                # Optional test evaluation.
                if (
                    self.test_epoch > 0
                    and (epoch - 1) % self.test_epoch == 0
                ):

                    test_result = self.evaluate(
                        data_dict['test'],
                        self.topk[:1],
                        self.metrics
                    )

                    logging_str += (
                        ' test=({})'
                        .format(
                            utils.format_metric(test_result)
                        )
                    )

                if need_eval:

                    testing_time = self._check_time()

                    logging_str += (
                        ' [{:<.1f} s]'
                        .format(testing_time)
                    )

                logging.info(logging_str)

                # Early stopping based on actual epochs,
                # not the number of evaluation calls.
                if (
                    need_eval
                    and self.early_stop > 0
                    and best_epoch > 0
                    and epoch - best_epoch >= self.early_stop
                ):

                    logging.info(
                        'Early stop at %d based on dev result.',
                        epoch
                    )

                    break

        except KeyboardInterrupt:

            logging.info('Early stop manually')

            exit_here = input(
                'Exit completely without evaluation? '
                '(y/n) (default n):'
            )

            if exit_here.lower().startswith('y'):

                logging.info(
                    os.linesep
                    + '-' * 45
                    + ' END: '
                    + utils.get_time()
                    + ' '
                    + '-' * 45
                )

                exit(1)

        if best_result is None:

            raise RuntimeError(
                'Training ended before a valid '
                'validation result was obtained.'
            )

        logging.info(
            os.linesep
            + 'Best Iter(dev)={:>5}\t dev=({}) [{:<.1f} s]'
            .format(
                best_epoch,
                utils.format_metric(best_result),
                time() - self.time[0]
            )
        )

        model.load_model()

    # =========================================================
    # Original training process
    # =========================================================

    def fit(
        self,
        dataset: BaseModel.Dataset,
        epoch=-1
    ) -> float:

        model = dataset.model

        if model.optimizer is None:

            model.optimizer = self._build_optimizer(
                model
            )

        dataset.actions_before_epoch()

        model.train()

        loss_lst = []

        dl = DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            collate_fn=dataset.collate_batch,
            pin_memory=self.pin_memory
        )

        for batch in tqdm(
            dl,
            leave=False,
            desc='Epoch {:<3}'.format(epoch),
            ncols=100,
            mininterval=1
        ):

            batch = utils.batch_to_gpu(
                batch,
                model.device
            )

            item_ids = batch['item_id']

            # Shuffle candidate items.
            indices = torch.argsort(
                torch.rand(*item_ids.shape),
                dim=-1
            )

            row_indices = torch.arange(
                item_ids.shape[0]
            ).unsqueeze(-1)

            batch['item_id'] = item_ids[
                row_indices,
                indices
            ]

            model.optimizer.zero_grad()

            out_dict = model(batch)

            prediction = out_dict['prediction']

            # Restore the original candidate order.
            if len(prediction.shape) == 2:

                restored_prediction = torch.zeros(
                    *prediction.shape
                ).to(prediction.device)

                restored_prediction[
                    row_indices,
                    indices
                ] = prediction

                out_dict['prediction'] = (
                    restored_prediction
                )

            loss = model.loss(out_dict)

            loss.backward()

            model.optimizer.step()

            loss_lst.append(
                loss.detach().cpu().item()
            )

        return np.mean(loss_lst).item()

    def eval_termination(
        self,
        criterion: List[float]
    ) -> bool:

        if (
            len(criterion) > self.early_stop
            and utils.non_increasing(
                criterion[-self.early_stop:]
            )
        ):

            return True

        elif (
            len(criterion)
            - criterion.index(max(criterion))
            > self.early_stop
        ):

            return True

        return False

    # =========================================================
    # Fast graph embedding extraction
    # =========================================================

    @torch.no_grad()
    def _get_graph_embeddings(self, model):

        model_name = model.__class__.__name__

        encoder = model.encoder

        # LightGCN
        if model_name == 'LightGCN':

            ego_embeddings = torch.cat(
                [
                    encoder.embedding_dict['user_emb'],
                    encoder.embedding_dict['item_emb']
                ],
                dim=0
            )

            all_embeddings = [
                ego_embeddings
            ]

            for _ in encoder.layers:

                ego_embeddings = torch.sparse.mm(
                    encoder.sparse_norm_adj,
                    ego_embeddings
                )

                all_embeddings.append(
                    ego_embeddings
                )

            final_embeddings = torch.stack(
                all_embeddings,
                dim=1
            ).mean(dim=1)

            user_all, item_all = torch.split(
                final_embeddings,
                [
                    encoder.user_count,
                    encoder.item_count
                ],
                dim=0
            )

            return user_all, item_all

        # SimGCL
        elif model_name == 'SimGCL':

            user_all, item_all = encoder(
                perturbed=False
            )

            return user_all, item_all

        # XSimGCL
        elif model_name == 'XSimGCL':

            user_all, item_all, _, _ = encoder(
                perturbed=False
            )

            return user_all, item_all

        else:

            raise ValueError(
                'Unsupported fast evaluation model: '
                + model_name
            )

    # =========================================================
    # Metric accumulation
    # =========================================================

    @staticmethod
    def _init_metric_sums(topks, metrics):

        return {
            '{}@{}'.format(metric, k): 0.0
            for k in topks
            for metric in metrics
        }

    @staticmethod
    def _accumulate_metrics(
        metric_sums,
        ranks,
        topks,
        metrics
    ):

        ranks = ranks.astype(np.int64)

        for k in topks:

            hits = ranks <= k

            for metric in metrics:

                key = '{}@{}'.format(metric, k)

                if metric == 'HR':

                    metric_sums[key] += float(
                        hits.sum()
                    )

                elif metric == 'NDCG':

                    metric_sums[key] += float(
                        (
                            hits
                            / np.log2(ranks + 1)
                        ).sum()
                    )

                else:

                    raise ValueError(
                        'Undefined evaluation metric: '
                        + metric
                    )

    # =========================================================
    # Fast full-ranking evaluation
    # =========================================================

    @torch.no_grad()
    def _evaluate_graph_fast(
        self,
        dataset,
        topks,
        metrics
    ):

        model = dataset.model

        model.eval()

        device = model.device

        # Only one graph propagation per evaluation.
        user_all, item_all = (
            self._get_graph_embeddings(model)
        )

        user_ids = np.asarray(
            dataset.data['user_id'],
            dtype=np.int64
        )

        target_ids = np.asarray(
            dataset.data['item_id'],
            dtype=np.int64
        )

        total_count = len(user_ids)

        if total_count == 0:

            raise ValueError(
                'Evaluation dataset is empty.'
            )

        metric_sums = self._init_metric_sums(
            topks,
            metrics
        )

        train_clicked = (
            dataset.corpus.train_clicked_set
        )

        residual_clicked = (
            dataset.corpus.residual_clicked_set
        )

        item_count = item_all.shape[0]

        # Cache clicked item IDs for each user.
        clicked_cache = {}

        # Group evaluation interactions by user.
        # Each user's full item scores are computed once.
        order = np.argsort(
            user_ids,
            kind='stable'
        )

        sorted_users = user_ids[order]
        sorted_targets = target_ids[order]

        unique_users, starts, counts = np.unique(
            sorted_users,
            return_index=True,
            return_counts=True
        )

        batch_size = self.eval_batch_size

        progress = tqdm(
            range(
                0,
                len(unique_users),
                batch_size
            ),
            leave=False,
            ncols=100,
            mininterval=1,
            desc='Evaluate fast'
        )

        for start in progress:

            end = min(
                start + batch_size,
                len(unique_users)
            )

            batch_users = unique_users[
                start:end
            ]

            batch_user_tensor = torch.as_tensor(
                batch_users,
                dtype=torch.long,
                device=device
            )

            # Matrix multiplication:
            # [batch_users, embedding_dim]
            # x [embedding_dim, item_count]
            scores = torch.matmul(
                user_all[batch_user_tensor],
                item_all.transpose(0, 1)
            )

            # Save all positive target scores
            # before masking clicked items.
            target_rows = []
            batch_targets = []

            for local_row, global_row in enumerate(
                range(start, end)
            ):

                left = starts[global_row]

                right = (
                    left + counts[global_row]
                )

                targets = sorted_targets[
                    left:right
                ]

                target_rows.extend(
                    [local_row] * len(targets)
                )

                batch_targets.extend(
                    targets.tolist()
                )

            target_rows_tensor = torch.as_tensor(
                target_rows,
                dtype=torch.long,
                device=device
            )

            target_items_tensor = torch.as_tensor(
                batch_targets,
                dtype=torch.long,
                device=device
            )

            positive_scores = scores[
                target_rows_tensor,
                target_items_tensor
            ].clone()

            # Exclude padding item 0.
            scores[:, 0] = -torch.inf

            mask_rows = []
            mask_cols = []

            for row, user in enumerate(
                batch_users
            ):

                user = int(user)

                if user not in clicked_cache:

                    clicked = (
                        set(
                            train_clicked.get(
                                user, set()
                            )
                        )
                        |
                        set(
                            residual_clicked.get(
                                user, set()
                            )
                        )
                    )

                    clicked_cache[user] = [
                        int(item)
                        for item in clicked
                        if 0 < item < item_count
                    ]

                clicked_items = (
                    clicked_cache[user]
                )

                mask_rows.extend(
                    [row] * len(clicked_items)
                )

                mask_cols.extend(
                    clicked_items
                )

            if len(mask_rows) > 0:

                mask_rows_tensor = torch.as_tensor(
                    mask_rows,
                    dtype=torch.long,
                    device=device
                )

                mask_cols_tensor = torch.as_tensor(
                    mask_cols,
                    dtype=torch.long,
                    device=device
                )

                scores[
                    mask_rows_tensor,
                    mask_cols_tensor
                ] = -torch.inf

            # Compute ranks in small chunks.
            # This avoids a huge interaction-item matrix.
            rank_chunk_size = min(
                batch_size,
                128
            )

            for rank_start in range(
                0,
                len(batch_targets),
                rank_chunk_size
            ):

                rank_end = min(
                    rank_start + rank_chunk_size,
                    len(batch_targets)
                )

                rows = target_rows_tensor[
                    rank_start:rank_end
                ]

                items = target_items_tensor[
                    rank_start:rank_end
                ]

                pos = positive_scores[
                    rank_start:rank_end
                ]

                candidate_scores = scores[
                    rows
                ]

                # Remove the target itself from
                # the negative candidate set.
                candidate_scores[
                    torch.arange(
                        len(rows),
                        device=device
                    ),
                    items
                ] = -torch.inf

                # Preserve the original pessimistic
                # tie-handling rule (>=).
                ranks = (
                    candidate_scores
                    >= pos.unsqueeze(1)
                ).sum(dim=1) + 1

                ranks = (
                    ranks.cpu().numpy()
                )

                self._accumulate_metrics(
                    metric_sums,
                    ranks,
                    topks,
                    metrics
                )

                del candidate_scores
                del ranks

            del scores
            del positive_scores

        results = {
            key: value / total_count
            for key, value
            in metric_sums.items()
        }

        del user_all
        del item_all

        return results

    # =========================================================
    # Standard batch evaluation
    # =========================================================

    @torch.no_grad()
    def _evaluate_batch(
        self,
        dataset,
        topks,
        metrics
    ):

        model = dataset.model

        model.eval()

        metric_sums = self._init_metric_sums(
            topks,
            metrics
        )

        total_count = 0

        dl = DataLoader(
            dataset,
            batch_size=self.eval_batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            collate_fn=dataset.collate_batch,
            pin_memory=self.pin_memory
        )

        for batch in tqdm(
            dl,
            leave=False,
            ncols=100,
            mininterval=1,
            desc='Evaluate'
        ):

            batch_users = (
                batch['user_id']
                .cpu()
                .numpy()
            )

            batch_items = (
                batch['item_id']
                .cpu()
                .numpy()
            )

            batch = utils.batch_to_gpu(
                batch,
                model.device
            )

            if hasattr(model, 'inference'):

                prediction = model.inference(
                    batch
                )['prediction']

            else:

                prediction = model(
                    batch
                )['prediction']

            predictions = (
                prediction.detach()
                .cpu()
                .numpy()
            )

            if model.test_all:

                for row, user in enumerate(
                    batch_users
                ):

                    user = int(user)

                    clicked = (
                        set(
                            dataset.corpus
                            .train_clicked_set
                            .get(user, set())
                        )
                        |
                        set(
                            dataset.corpus
                            .residual_clicked_set
                            .get(user, set())
                        )
                    )

                    target = batch_items[row, 0]

                    mask = np.isin(
                        batch_items[row],
                        list(clicked)
                    )

                    mask |= (
                        batch_items[row] == 0
                    )

                    mask |= (
                        batch_items[row] == target
                    )

                    mask[0] = False

                    predictions[row, mask] = -np.inf

            ranks = (
                predictions
                >= predictions[:, 0].reshape(-1, 1)
            ).sum(axis=-1)

            self._accumulate_metrics(
                metric_sums,
                ranks,
                topks,
                metrics
            )

            total_count += len(predictions)

            del predictions
            del prediction

        if total_count == 0:

            raise ValueError(
                'Evaluation dataset is empty.'
            )

        return {
            key: value / total_count
            for key, value
            in metric_sums.items()
        }

    # =========================================================
    # Unified evaluation interface
    # =========================================================

    def evaluate(
        self,
        dataset: BaseModel.Dataset,
        topks: list,
        metrics: list
    ) -> Dict[str, float]:

        model = dataset.model

        supported_models = {
            'LightGCN',
            'SimGCL',
            'XSimGCL'
        }

        if (
            model.test_all
            and model.__class__.__name__
            in supported_models
        ):

            return self._evaluate_graph_fast(
                dataset,
                topks,
                metrics
            )

        return self._evaluate_batch(
            dataset,
            topks,
            metrics
        )

    # =========================================================
    # Original prediction interface
    # =========================================================

    @torch.no_grad()
    def predict(
        self,
        dataset: BaseModel.Dataset,
        save_prediction: bool = False
    ) -> np.ndarray:

        model = dataset.model

        model.eval()

        predictions = []

        dl = DataLoader(
            dataset,
            batch_size=self.eval_batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            collate_fn=dataset.collate_batch,
            pin_memory=self.pin_memory
        )

        for batch in tqdm(
            dl,
            leave=False,
            ncols=100,
            mininterval=1,
            desc='Predict'
        ):

            batch_users = (
                batch['user_id']
                .cpu()
                .numpy()
            )

            batch_items = (
                batch['item_id']
                .cpu()
                .numpy()
            )

            batch = utils.batch_to_gpu(
                batch,
                model.device
            )

            if hasattr(model, 'inference'):

                prediction = model.inference(
                    batch
                )['prediction']

            else:

                prediction = model(
                    batch
                )['prediction']

            batch_predictions = (
                prediction.detach()
                .cpu()
                .numpy()
            )

            if model.test_all:

                for row, user in enumerate(
                    batch_users
                ):

                    user = int(user)

                    clicked = (
                        set(
                            dataset.corpus
                            .train_clicked_set
                            .get(user, set())
                        )
                        |
                        set(
                            dataset.corpus
                            .residual_clicked_set
                            .get(user, set())
                        )
                    )

                    target = batch_items[row, 0]

                    mask = np.isin(
                        batch_items[row],
                        list(clicked)
                    )

                    mask |= (
                        batch_items[row] == 0
                    )

                    mask |= (
                        batch_items[row] == target
                    )

                    mask[0] = False

                    batch_predictions[
                        row, mask
                    ] = -np.inf

            predictions.append(
                batch_predictions
            )

        return np.concatenate(
            predictions,
            axis=0
        )

    def print_res(
        self,
        dataset: BaseModel.Dataset
    ) -> str:

        result_dict = self.evaluate(
            dataset,
            self.topk,
            self.metrics
        )

        return (
            '('
            + utils.format_metric(result_dict)
            + ')'
        )