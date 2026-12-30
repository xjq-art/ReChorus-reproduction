# iFashion (ReChorus 格式)

## 数据来源
- 官方预处理数据（SGL / SELFRec 仓库，XSimGCL 论文使用）：
  https://github.com/wujcan/SGL-TensorFlow/tree/main/dataset
- 原始下载文件位于 `_SELFRec_data_source/iFashion/raw/`：`ifashion.train`、`ifashion.test`

## 格式说明
- `train.csv` / `dev.csv` / `test.csv`：制表符分隔，列 `user_id`, `item_id`, `time`
- 原始 ID 从 0 开始，已整体 +1（ReChorus 约定 0 保留给 NaN）
- 原始数据无时间戳，`time` 列为递增序号（仅占位，LightGCN/SimGCL/XSimGCL 不使用时序信息）

## 划分
- 官方原始划分：train 80% / test 20%
- 本目录（调参用）：用固定随机种子 2024（`numpy.random.default_rng`）从官方 train 中全局抽取 12.5% 作为 dev：
  对全部训练交互做一次随机排列，按排列顺序取前 `round(0.125×N)` 条，跳过仅有 1 条交互的用户
  （这些交互留在 train）；其余为 train。每个用户的 dev 条数由随机抽样决定（均值约 12.5%，可为 0），
  整体约为 train 70% / dev 10% / test 20%。
- 生成脚本：`data/prepare_yelp_ifashion.py`；已验证其输出与本目录 CSV 逐字节一致。
- 本仓库未提供 `iFashion_full/` 目录；如需按论文“合并 train+dev 重新训练”的设置，可自行合并本目录
  train.csv 与 dev.csv（此时应关闭早停或固定训练轮数）。本报告实验均以 dev 早停，未使用该设置。

## 统计
- #users (0-based raw max): 300,000
- #items (0-based raw max): 81,614
- train: 1,098,516 rows | users=297,982 | items=78,900
- dev:    156,931 rows | users=113,045 | items=37,938
- test:   352,366 rows | users=268,847 | items=48,483
- train_full (train+dev): 1,255,447 rows | users=300,000 | items=81,614

## 复现命令示例（在 src/ 目录下执行）
```bash
python main.py --model_name XSimGCL --dataset iFashion \
  --emb_size 64 --n_layers 3 --batch_size 2048 --lr 1e-3 --l2 1e-4 \
  --cl_rate 0.2 --eps 0.1 --temperature 0.15 --layer_cl 1 \
  --test_all 1 --metric NDCG,HR --topk 20 --epoch 200 --early_stop 20 --gpu 0
```
