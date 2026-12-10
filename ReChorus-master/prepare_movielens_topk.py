
# -*- coding: utf-8 -*-
"""
MovieLens-1M preprocessing for ReChorus Top-K Recommendation.

Processing:
1. Positive interaction: rating >= 4
2. Iterative 5-core filtering
3. Temporal 80/10/10 split
4. Filter unseen users/items in dev/test
5. Remap user/item IDs from 1
6. Generate 99 negative items for dev/test
7. Export ReChorus-compatible TSV files
"""

import os
from datetime import datetime

import numpy as np
import pandas as pd


# ============================================================
# 1. Configuration
# ============================================================

RAW_DIR = "./ml-1m"
OUTPUT_DIR = "./data/MovieLens_1M"

RANDOM_SEED = 0
NEG_ITEMS = 99

RATINGS_FILE = os.path.join(RAW_DIR, "ratings.dat")


# ============================================================
# 2. Load original ratings
# ============================================================

print("=" * 60)
print("Step 1: Loading MovieLens-1M")

if not os.path.exists(RATINGS_FILE):
    raise FileNotFoundError(RATINGS_FILE)

ratings = pd.read_csv(
    RATINGS_FILE,
    sep="::",
    engine="python",
    names=["original_user_id", "original_item_id",
           "rating", "time"],
    dtype={
        "original_user_id": str,
        "original_item_id": str
    }
)

ratings["label"] = (
    ratings["rating"] >= 4
).astype(np.int64)

print("Original ratings:", len(ratings))
print("Original users:",
      ratings["original_user_id"].nunique())
print("Original items:",
      ratings["original_item_id"].nunique())

print("Positive interactions:",
      int(ratings["label"].sum()))


# ============================================================
# 3. Iterative 5-core filtering
# ============================================================

print("\nStep 2: Iterative 5-core filtering")

data = ratings.copy()

while True:

    positive = data[data["label"] == 1]

    user_freq = positive.groupby(
        "original_user_id"
    ).size()

    item_freq = positive.groupby(
        "original_item_id"
    ).size()

    selected_users = set(
        user_freq[user_freq >= 5].index
    )

    selected_items = set(
        item_freq[item_freq >= 5].index
    )

    filtered = data[
        data["original_user_id"].isin(selected_users)
        &
        data["original_item_id"].isin(selected_items)
    ].copy()

    print(
        "Interactions:", len(filtered),
        "Users:", len(selected_users),
        "Items:", len(selected_items)
    )

    if len(filtered) == len(data):
        data = filtered
        break

    data = filtered

    if len(data) == 0:
        raise RuntimeError("5-core filtering produced empty data.")


print("5-core filtering completed.")

# Only positive interactions are used for Top-K.
interaction_pos = data[
    data["label"] == 1
].copy()


# ============================================================
# 4. Extract temporal features
# ============================================================

print("\nStep 3: Extracting temporal features")

interaction_pos["timestamp"] = [
    datetime.fromtimestamp(int(t))
    for t in interaction_pos["time"]
]

interaction_pos["hour"] = (
    interaction_pos["timestamp"].apply(
        lambda x: x.hour
    )
)

interaction_pos["weekday"] = (
    interaction_pos["timestamp"].apply(
        lambda x: x.weekday()
    )
)

interaction_pos["date"] = (
    interaction_pos["timestamp"].apply(
        lambda x: x.date()
    )
)

def get_time_range(hour):

    if 5 <= hour <= 8:
        return 0
    if 8 < hour < 11:
        return 1
    if 11 <= hour <= 12:
        return 2
    if 12 < hour <= 15:
        return 3
    if 15 < hour <= 17:
        return 4
    if 18 <= hour <= 19:
        return 5
    if 19 < hour <= 21:
        return 6
    if hour > 21:
        return 7

    return 8


interaction_pos["period"] = (
    interaction_pos["hour"].apply(
        get_time_range
    )
)

min_date = interaction_pos["date"].min()

interaction_pos["day"] = (
    interaction_pos["date"].apply(
        lambda x: (x - min_date).days
    )
)

interaction_pos.rename(
    columns={
        "hour": "c_hour_c",
        "weekday": "c_weekday_c",
        "period": "c_period_c",
        "day": "c_day_f"
    },
    inplace=True
)


# ============================================================
# 5. Temporal train/dev/test split
# ============================================================

print("\nStep 4: Temporal dataset splitting")

max_day = interaction_pos["c_day_f"].max()

split_time1 = int(max_day * 0.8)
split_time2 = int(max_day * 0.9)

train = interaction_pos[
    interaction_pos["c_day_f"] <= split_time1
].copy()

val_test = interaction_pos[
    interaction_pos["c_day_f"] > split_time1
].copy()

val_test.sort_values(
    by="time",
    inplace=True
)

val = val_test[
    val_test["c_day_f"] <= split_time2
].copy()

test = val_test[
    val_test["c_day_f"] > split_time2
].copy()


# ============================================================
# 6. Remove unseen users and items
# ============================================================

print("\nStep 5: Filtering unseen users/items")

train_users = set(
    train["original_user_id"].unique()
)

train_items = set(
    train["original_item_id"].unique()
)

val_sel = val[
    val["original_user_id"].isin(train_users)
    &
    val["original_item_id"].isin(train_items)
].copy()

test_sel = test[
    test["original_user_id"].isin(train_users)
    &
    test["original_item_id"].isin(train_items)
].copy()


# ============================================================
# 7. Remap user/item IDs
# ============================================================

print("\nStep 6: Remapping IDs")

all_df = pd.concat(
    [train, val_sel, test_sel],
    ignore_index=True
)

user_ids = sorted(
    all_df["original_user_id"].unique()
)

item_ids = sorted(
    all_df["original_item_id"].unique()
)

user2newid = {
    old_id: new_id
    for new_id, old_id in enumerate(user_ids, 1)
}

item2newid = {
    old_id: new_id
    for new_id, old_id in enumerate(item_ids, 1)
}

for df in [train, val_sel, test_sel]:

    df["user_id"] = (
        df["original_user_id"].map(user2newid)
    )

    df["item_id"] = (
        df["original_item_id"].map(item2newid)
    )

all_df["user_id"] = (
    all_df["original_user_id"].map(user2newid)
)

all_df["item_id"] = (
    all_df["original_item_id"].map(item2newid)
)


# ============================================================
# 8. Generate negative samples
# ============================================================

print("\nStep 7: Generating negative samples")

clicked_item_set = {}

for user_id, seq_df in all_df.groupby("user_id"):

    clicked_item_set[user_id] = set(
        seq_df["item_id"].tolist()
    )

all_items = all_df["item_id"].unique()


def generate_negative(
    data_df,
    all_items,
    clicked_item_set,
    random_seed,
    neg_item_num=99
):

    np.random.seed(random_seed)

    neg_items = np.random.choice(
        all_items,
        (len(data_df), neg_item_num)
    )

    for i, uid in enumerate(
        data_df["user_id"].values
    ):

        user_clicked = clicked_item_set[uid]

        for j in range(neg_item_num):

            while (
                neg_items[i, j] in user_clicked
                or neg_items[i, j] in set(
                    neg_items[i, :j]
                )
            ):

                neg_items[i, j] = np.random.choice(
                    all_items
                )

    return neg_items.tolist()


val_sel["neg_items"] = generate_negative(
    val_sel,
    all_items,
    clicked_item_set,
    random_seed=1,
    neg_item_num=NEG_ITEMS
)

test_sel["neg_items"] = generate_negative(
    test_sel,
    all_items,
    clicked_item_set,
    random_seed=2,
    neg_item_num=NEG_ITEMS
)


# ============================================================
# 9. Sort and export ReChorus datasets
# ============================================================

print("\nStep 8: Exporting datasets")

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)

select_columns = [
    "user_id",
    "item_id",
    "time",
    "c_hour_c",
    "c_weekday_c",
    "c_period_c",
    "c_day_f"
]

for df in [train, val_sel, test_sel]:

    df.sort_values(
        by=["user_id", "time"],
        inplace=True
    )

train[select_columns].to_csv(
    os.path.join(OUTPUT_DIR, "train.csv"),
    sep="\t",
    index=False
)

val_sel[
    select_columns + ["neg_items"]
].to_csv(
    os.path.join(OUTPUT_DIR, "dev.csv"),
    sep="\t",
    index=False
)

test_sel[
    select_columns + ["neg_items"]
].to_csv(
    os.path.join(OUTPUT_DIR, "test.csv"),
    sep="\t",
    index=False
)


# ============================================================
# 10. Final statistics and validation
# ============================================================

print("\n" + "=" * 60)
print("MovieLens-1M preprocessing completed!")
print("=" * 60)

print("Users:", len(user2newid))
print("Items:", len(item2newid))

print("Train interactions:", len(train))
print("Dev interactions:", len(val_sel))
print("Test interactions:", len(test_sel))

print("Train users:", train["user_id"].nunique())
print("Dev users:", val_sel["user_id"].nunique())
print("Test users:", test_sel["user_id"].nunique())

print("Negative samples per dev record:", NEG_ITEMS)
print("Negative samples per test record:", NEG_ITEMS)

assert train["user_id"].min() == 1
assert train["item_id"].min() == 1

assert max(all_items) < len(item2newid) + 1

assert all(
    len(x) == NEG_ITEMS
    for x in val_sel["neg_items"]
)

assert all(
    len(x) == NEG_ITEMS
    for x in test_sel["neg_items"]
)

assert all(
    len(set(x)) == NEG_ITEMS
    for x in val_sel["neg_items"]
)

assert all(
    len(set(x)) == NEG_ITEMS
    for x in test_sel["neg_items"]
)

for df in [val_sel, test_sel]:

    for uid, negatives in zip(
        df["user_id"],
        df["neg_items"]
    ):

        assert not (
            set(negatives)
            & clicked_item_set[uid]
        )

print("\nAll validation checks passed.")
print("Output directory:", OUTPUT_DIR)
print("=" * 60)

