# iFashion (ReChorus 格式)

## 数据来源
- 官方预处理数据（SGL / SELFRec 仓库，XSimGCL 论文使用）：
  https://github.com/wujcan/SGL-TensorFlow/tree/main/dataset
- 本目录 `raw/` 下保留原始下载文件：`ifashion.train`、`ifashion.test`

## 格式说明
- `train.csv` / `dev.csv` / `test.csv`：制表符分隔，列 `user_id`, `item_id`, `time`
- 原始 ID 从 0 开始，已整体 +1（ReChorus 约定 0 保留给 NaN）
- 原始数据无时间戳，`time` 列为递增序号（仅占位，LightGCN/SimGCL/XSimGCL 不使用时序信息）

## 划分
- 官方原始划分：train 80% / test 20%
- 本目录（调参用）：在每个用户内部从官方 train 中随机抽 12.5% 作为 dev，
  整体约为 train 70% / dev 10% / test 20%，随机种子 2024
- 同级目录 `iFashion_full/`：train = 官方 train（即本目录 train+dev），dev 同本目录，test 同本目录。
  用于按论文做法「调好参后合并 train+dev 训练，再在 test 上报告最终结果」；
  使用该目录时必须关闭早停、固定 epoch 数，避免 dev 与 train 重叠造成泄漏。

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
