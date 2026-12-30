# MovieLens_1M（ReChorus Top-K 划分）

- 来源：GroupLens MovieLens-1M；原始文件位于项目根目录 `ml-1m/`
  （`ratings.dat`、`movies.dat`、`users.dat`、`README`）。
- 预处理脚本：项目根目录 `prepare_movielens_topk.py`
  （rating >= 4、迭代 5-core 过滤、按时间 80/10/10 划分 train/dev/test、
  dev/test 各采样 99 个负样本、`RANDOM_SEED=0`）。
- 已核对：在独立目录中对 `ml-1m/` 运行该脚本，生成的 `train.csv`、`dev.csv`、`test.csv`
  与本目录文件逐字节一致（训练集 568,761 行，dev 2,562 行，test 2,874 行）。
- 该数据集为补充实验数据；训练日志见 `log/<模型名>/` 中文件名含 `MovieLens_1M` 的日志，
  完整超参数见日志开头。
