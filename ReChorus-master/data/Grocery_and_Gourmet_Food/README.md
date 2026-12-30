# Grocery_and_Gourmet_Food（ReChorus 内置 Top-K 数据集）

- 来源：Amazon 5-core（Grocery_and_Gourmet_Food 类目），其预处理版本随 ReChorus 提供；
  可参考 `data/README.md` 中的 Amazon 数据链接与格式说明。
- 本目录包含 `train.csv`、`dev.csv`、`test.csv`、`item_meta.csv`（若从完整仓库克隆）。
- 该数据集为补充实验数据（报告主实验使用 Yelp2018 与 iFashion）；训练日志见 `log/<模型名>/`
  中文件名含 `Grocery_and_Gourmet_Food` 的日志。
- dev/test 带有采样负样本，运行时不要设置 `--test_all 1`；完整参数（`lr`、`l2`、`batch_size`、
  `eps`、`cl_rate`、`temperature`、`layer_cl` 等）见对应日志文件开头的 Arguments 表。
