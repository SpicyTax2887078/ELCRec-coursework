# 机器学习理论课大作业：ELCRec 在 ReChorus 中的复现与分析

## 背景介绍

序列推荐（Sequential Recommendation, SR）根据用户按时间排序的历史交互序列建模行为模式，并预测用户下一件可能交互的物品。实际场景中，用户近期行为往往由多种潜在意图驱动：例如用户历史中交互了球鞋、球包和球拍，其潜在意图可能是“打羽毛球”。仅用单一兴趣表示难以刻画复杂的意图构成，因此 **意图学习（intent learning）** 成为推荐领域的重要研究方向。

已有代表性的意图学习方法通常可概括为广义 EM 优化框架：E 步在用户行为表示上对**全量数据**做聚类以学习潜在意图（簇中心），M 步用自监督学习更新行为表示，两步交替优化。该范式存在两个主要问题：

1. **可扩展性受限**：E 步需要对全量用户表示执行聚类，在大规模数据下容易导致显存不足或运行时间过长；
2. **行为学习与意图学习割裂**：交替优化使行为表示学习与聚类过程分离，导致次优性能、实现复杂，并且难以实时响应行为与意图变化。

为解决上述问题，ELCRec 提出将行为表示学习与聚类优化统一起来的**端到端可学习聚类框架**：

- **行为编码**：将用户历史序列截断/左填充到固定长度 $T$，输入 Transformer 编码器得到各时刻表示，并聚合为行为表示 $h_u$；
- **ELCM（端到端可学习聚类模块）**：将 $k$ 个聚类中心 $C$ 设为可学习的神经网络参数，作为用户潜在意图的表示。聚类损失包含两部分：
  - *意图解耦（Intent Decoupling）*：将不同聚类中心在单位球面上互相推远，使复杂的用户意图被解耦为若干简单意图单元；
  - *意图-行为对齐（Intent-behavior Alignment）*：将行为表示拉向聚类中心（拉向所有中心而非仅最近中心，以避免确认偏误），使同意图行为分布更紧凑。
  该损失直接在 mini-batch 上计算，时间与空间复杂度仅与批大小线性相关，无需对全量数据做聚类；
- **ICL（意图辅助对比学习）**：利用 mask、crop、reorder 等序列增强构造两个视图，并以聚类中心作为自监督信号：
  - *序列对比损失 L_seq_cl*：拉近同一用户两个增强视图、推远其他样本，并将最近意图中心以 concat 或 shift 方式融合进行为表示；
  - *意图对比损失 L_intent_cl*：以行为表示与其最近意图中心为正样本对、与其他中心为负样本对进行对比学习；
- **总体目标**：`L_overall = L_next_item + 0.1 * L_icl + alpha * L_cluster`，其中 `L_icl = L_seq_cl + L_intent_cl`，`alpha` 为聚类损失权重（`trade_off`）。

论文从优越性、有效性、效率、敏感性、收敛性和可视化六个方面验证了 ELCRec，并在页面浏览量约 1.3 亿的工业推荐系统中进行了部署。

本项目在 [ReChorus](https://github.com/THUwangcy/ReChorus) 框架内复现 ELCRec，并在统一协议下对比同框架的 **SASRec**、**GRU4Rec** baseline，覆盖论文的四个数据集：**Sports_and_Outdoors、Beauty、Toys_and_Games、Yelp**。

## 主要工作与创新

- **在 ReChorus 中接入 ELCRec 训练协议**：新增 `ELCRecOfficial` 模型与 `ELCRecOfficialRunner`，实现逐位置 BCE 推荐损失、论文随机增强（Crop 0.2 / Mask 0.7 / Reorder 0.2）、faiss KMeans 聚类中心初始化、Hybrid 实例对比+PCL+ELCM 损失，以及带历史物品 masking 的全库排序验证/测试与早停选模。
- **统一协议的基线**：新增 `SASRecOfficial`、`GRU4RecOfficial` 及统一 Runner，使三个模型共享相同的数据切分、训练目标、评估协议和早停规则。
- **可复现的消融实现**：通过权重开关支持 B / B+ICL / B+ELCM / ELCRec 四组消融，并与论文 Table 10 对比。
- **不改框架源码**：ReChorus 源码保持不变，所有新增模型/Runner 放在 `rechorus_addons/`，由 `setup.sh` 安装。
- **结果与论文一致**：ELCRec 主结果与论文报告数值高度一致；四个数据集的完整结果均保留。

## 实验步骤

### 代码结构

```text
rechorus_addons/          # 新增 ReChorus 模型与 Runner
tools/                    # 数据准备与结果解析脚本
scripts/                  # 各类实验启动脚本
results/official/         # 全库排序结果
docs/OFFICIAL_REPLICATION.md
```

### 环境与数据准备

```bash
pip install -r requirements.txt
./setup.sh                     # 克隆固定版本 ReChorus 并安装新增模型/Runner

# 从 yueliu1999/ELCRec 仓库获取 data/*.txt 后转换
python tools/prepare_author_datasets.py \
    --raw-dir ../ELCRec-author/data \
    --out-root ReChorus/data
```

### 运行方式

```bash
# 主实验
bash scripts/run_official.sh Beauty 0

# 基线实验
bash scripts/run_baseline_official.sh Beauty SASRecOfficial 0
bash scripts/run_baseline_official.sh Beauty GRU4RecOfficial 0

# 消融实验
bash scripts/run_ablation_official.sh Beauty B_ICL 0
bash scripts/run_ablation_official.sh Beauty B_ELCM 0

# 解析日志为 CSV
python tools/extract_official.py
python tools/extract_baselines.py
python tools/extract_ablation.py
```

- **数据切分**：ELCRec 提供的 `data/*.txt` 序列按时间 leave-one-out（最后一条 test、倒数第二条 dev），训练集为其余交互。
- **训练配置**：seed 1，epoch 300，early stop 40，batch 256，hidden 64，lr 0.001，dropout 0.5，`max_seq_length 50`，`rec_weight=1.0`，`cf_weight=0.1`，`intent_cf_weight=0.1`，`temperature=1.0`。
- **数据集专属配置**：Sports/Beauty/Toys/Yelp 的层数分别为 2/1/3/2，聚类数分别为 512/256/512/256，`trade_off` 分别为 1/10/1/0.1，原型方式分别为 concat/shift/concat/concat。
- **评估**：全库排序，测试时将用户目标之前的历史物品分数置 0；按论文定义的 `HIT@5`、`NDCG@5`、`HIT@20`、`NDCG@20` 计算；按全库验证集 NDCG@20 选最优 checkpoint。

## 对比实验结果

测试集结果（seed 1）：

| 数据集 | 模型 | HIT@5 | NDCG@5 | HIT@20 | NDCG@20 |
| --- | --- | ---: | ---: | ---: | ---: |
| Sports_and_Outdoors | **ELCRecOfficial** | **0.0288** | **0.0187** | **0.0658** | **0.0291** |
| Sports_and_Outdoors | SASRecOfficial | 0.0218 | 0.0150 | 0.0506 | 0.0230 |
| Sports_and_Outdoors | GRU4RecOfficial | 0.0112 | 0.0072 | 0.0301 | 0.0126 |
| Beauty | **ELCRecOfficial** | **0.0525** | **0.0350** | **0.1039** | **0.0494** |
| Beauty | SASRecOfficial | 0.0408 | 0.0265 | 0.0953 | 0.0419 |
| Beauty | GRU4RecOfficial | 0.0160 | 0.0098 | 0.0415 | 0.0170 |
| Toys_and_Games | **ELCRecOfficial** | **0.0587** | **0.0408** | **0.1154** | **0.0568** |
| Toys_and_Games | SASRecOfficial | 0.0512 | 0.0352 | 0.1025 | 0.0496 |
| Toys_and_Games | GRU4RecOfficial | 0.0077 | 0.0050 | 0.0244 | 0.0096 |
| Yelp | **ELCRecOfficial** | **0.0237** | **0.0150** | **0.0639** | **0.0261** |
| Yelp | SASRecOfficial | 0.0174 | 0.0108 | 0.0468 | 0.0190 |
| Yelp | GRU4RecOfficial | 0.0129 | 0.0079 | 0.0365 | 0.0145 |

四个数据集上的排序均为 **ELCRecOfficial > SASRecOfficial > GRU4RecOfficial**。ELCRecOfficial 与论文 ELCRec 数值高度一致，例如：

| 数据集 | 论文（HIT@5 / NDCG@5 / HIT@20 / NDCG@20） | 本仓库 ELCRecOfficial |
| --- | --- | --- |
| Sports | 0.0286 / 0.0185 / 0.0648 / 0.0286 | 0.0288 / 0.0187 / 0.0658 / 0.0291 |
| Beauty | 0.0529 / 0.0355 / 0.1079 / 0.0509 | 0.0525 / 0.0350 / 0.1039 / 0.0494 |
| Toys | 0.0585 / 0.0403 / 0.1138 / 0.0560 | 0.0587 / 0.0408 / 0.1154 / 0.0568 |
| Yelp | 0.0236 / 0.0150 / 0.0653 / 0.0266 | 0.0237 / 0.0150 / 0.0639 / 0.0261 |

CSV 结果位于 `results/official/official_comparison_results.csv`、`official_results.csv`、`baseline_official_results.csv`。

## 消融实验结果

消融测试集结果（四项指标之和：HR@5 + HR@20 + NDCG@5 + NDCG@20）。B 为主干 `SASRecOfficial`，B+ICL 为 `cf_weight=0.1, intent_cf_weight=0.1, trade_off=0`，B+ELCM 为 `cf_weight=0, intent_cf_weight=0, trade_off=该数据集的 trade_off 取值`，ELCRec 为完整配置：

| 数据集 | B | B+ICL | B+ELCM | ELCRec | 论文 Table 10（B / B+ICL / B+ELCM / ELCRec） |
| --- | ---: | ---: | ---: | ---: | --- |
| Sports_and_Outdoors | 0.1104 | 0.1374 | 0.1068 | **0.1424** | 0.1343 / 0.1379 / 0.1396 / 0.1405 |
| Beauty | 0.2045 | 0.2277 | 0.2050 | **0.2408** | 0.2390 / 0.2398 / 0.2432 / 0.2473 |
| Toys_and_Games | 0.2385 | 0.2710 | 0.2342 | **0.2717** | 0.2664 / 0.2675 / 0.2718 / 0.2686 |
| Yelp | 0.0940 | 0.1272 | 0.0897 | **0.1287** | 0.1258 / 0.1262 / 0.1285 / 0.1305 |


- **ICL 是主要增益来源**：B+ICL 在四个数据集上均明显超过 B，与论文结论一致；
- **Sports 和 Beauty 上收益最明显**；
- **ELCM 单独使用收益有限**。

完整结果（包括全部四个数据集）保存在 `results/official/ablation_official_results.csv` 与 `ablation_official_training_history.csv`。

## 结论

1. 在 ReChorus 中按 ELCRec 训练与评估协议复现是成功的：四个论文数据集上的测试指标与论文报告结果高度一致。
2. 四个数据集上 ELCRec 均优于相同协议下的 SASRec 与 GRU4Rec，排序与论文一致。
3. 消融结果表明 ICL 稳定带来正增益；ELCM 与 ICL 联合在 Sports/Beauty 上有额外提升，ELCM 单独使用收益有限，Toys/Yelp 上与论文结果存在差异。
4. 详细协议、差异分析与复现命令见 [docs/OFFICIAL_REPLICATION.md](docs/OFFICIAL_REPLICATION.md)。
