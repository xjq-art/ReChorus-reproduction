#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build ReChorus-format Yelp2018 / iFashion splits from the official raw files.

Input  (downloaded from https://github.com/wujcan/SGL-TensorFlow/tree/main/dataset):
    _SELFRec_data_source/Yelp2018/raw/yelp2018.{train,test}
    _SELFRec_data_source/iFashion/raw/ifashion.{train,test}
Output:
    data/Yelp2018/{train,dev,test}.csv
    data/iFashion/{train,dev,test}.csv

Split recipe (verified byte-for-byte against the released CSVs):
    * Official train/test split, IDs shifted by +1 (ReChorus reserves 0).
    * dev: RNG = numpy.random.default_rng(2024); perm = RNG.permutation(N); take the
      first k = round(0.125 * N) rows in that order, skipping rows of users that
      have only ONE interaction in official train.  All other rows form train.
      (For Yelp2018 every user has >= 16 interactions, so no row is skipped;
       for iFashion 7,637 single-interaction users stay in train.)
    * train/dev are stably sorted by user_id (raw order within a user is kept);
      the `time` column is renumbered 1..n inside each output file.
    * test keeps the raw order (already grouped by user) and gets time 1..N.

Usage (from the ReChorus root directory):
    python data/prepare_yelp_ifashion.py
    python data/prepare_yelp_ifashion.py --datasets Yelp2018
"""
import argparse
import os

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_NAMES = {
    "Yelp2018": "yelp2018",
    "iFashion": "ifashion",
}
SEED = 2024
DEV_FRAC = 0.125


def read_raw(path):
    data = np.loadtxt(path, delimiter=",", dtype=np.int64)
    if data.ndim == 1:
        data = data.reshape(1, -1)
    return data


def make_frame(rows, indices):
    """rows[indices] sorted stably by user_id, renumbered +1, with time 1..n."""
    indices = np.asarray(indices, dtype=np.int64)
    sub = rows[indices]
    order = np.lexsort((indices, sub[:, 0]))
    sub = sub[order]
    out = np.empty((len(sub), 3), dtype=np.int64)
    out[:, 0] = sub[:, 0] + 1
    out[:, 1] = sub[:, 1] + 1
    out[:, 2] = np.arange(1, len(sub) + 1)
    return out


def write_csv(path, arr):
    np.savetxt(
        path,
        arr,
        fmt="%d",
        delimiter="\t",
        header="user_id\titem_id\ttime",
        comments="",
    )


def prepare(dataset, raw_root, out_root):
    raw_name = RAW_NAMES[dataset]
    raw_dir = os.path.join(raw_root, dataset, "raw")
    train_raw = read_raw(os.path.join(raw_dir, raw_name + ".train"))
    test_raw = read_raw(os.path.join(raw_dir, raw_name + ".test"))

    n_rows = len(train_raw)
    k = int(round(n_rows * DEV_FRAC))
    users, counts = np.unique(train_raw[:, 0], return_counts=True)
    user_n = dict(zip(users.tolist(), counts.tolist()))

    rng = np.random.default_rng(SEED)
    perm = rng.permutation(n_rows)
    dev_idx = []
    for idx in perm:
        if user_n[int(train_raw[idx, 0])] > 1:
            dev_idx.append(int(idx))
            if len(dev_idx) == k:
                break
    if len(dev_idx) != k:
        raise RuntimeError(
            "Need %d dev rows but only %d eligible rows exist" % (k, len(dev_idx))
        )

    mask = np.ones(n_rows, dtype=bool)
    mask[np.asarray(dev_idx, dtype=np.int64)] = False
    dev = make_frame(train_raw, dev_idx)
    train = make_frame(train_raw, np.where(mask)[0])
    test = make_frame(test_raw, np.arange(len(test_raw)))

    out_dir = os.path.join(out_root, dataset)
    os.makedirs(out_dir, exist_ok=True)
    for name, arr in (("train", train), ("dev", dev), ("test", test)):
        write_csv(os.path.join(out_dir, name + ".csv"), arr)
        print("%s %-5s rows=%d" % (dataset, name, len(arr)))

    print(
        "%s: users=%d items=%d | dev=%d (%.3f%% of official train), skipped single-interaction rows"
        % (
            dataset,
            int(train_raw[:, 0].max()) + 1,
            int(max(train_raw[:, 1].max(), test_raw[:, 1].max())) + 1,
            len(dev),
            100.0 * len(dev) / n_rows,
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=list(RAW_NAMES),
        choices=list(RAW_NAMES),
        help="datasets to prepare (default: both)",
    )
    parser.add_argument(
        "--raw-root",
        default=os.path.join(REPO_ROOT, "_SELFRec_data_source"),
        help="directory containing <dataset>/raw/<name>.{train,test}",
    )
    parser.add_argument(
        "--output-root",
        default=os.path.join(REPO_ROOT, "data"),
        help="parent directory of the dataset folders",
    )
    args = parser.parse_args()
    for dataset in args.datasets:
        prepare(dataset, args.raw_root, args.output_root)


if __name__ == "__main__":
    main()
