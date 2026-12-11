# Reproduction and Performance Analysis of ELCRec within the ReChorus Framework

This project reproduces **ELCRec** (*End-to-end Learnable Clustering for Intent Learning in
Recommendation*, NeurIPS 2024) inside the unified [ReChorus](https://github.com/THUwangcy/ReChorus)
framework and compares it against two same-family sequential recommenders already available in
that framework, **SASRec** and **GRU4Rec**, on two of the framework's supported datasets,
**Grocery_and_Gourmet_Food** and **MovieLens-1M**.

The project addresses the two course requirements: reproducing the algorithm within ReChorus, and
analysing its recommendation performance against the two baselines on two datasets under one
shared protocol. It is a whole-model comparison, not a module-level study of ELCRec's auxiliary
objectives, and no claim of that kind is made.

## Project Overview

| Item | Choice |
| --- | --- |
| Reproduced method | ELCRec (intent learning with end-to-end learnable clustering) |
| Baselines | SASRec, GRU4Rec (both shipped with ReChorus) |
| Datasets | Grocery_and_Gourmet_Food, MovieLens-1M |
| Framework | ReChorus, commit `c164ec4303cc20ddcfbd1b57de366a481811d1e5` |
| Formal experiments | 6 runs (2 datasets x 3 models), 6 test metrics each |
| ELCRec temperature | selected per dataset on validation NDCG@20, fixed in `configs.py` |

All six formal runs use the same data split, candidate sets, training budget, early-stopping rule
and evaluation code. The model is always selected on validation NDCG@20 and evaluated once on test.

## ReChorus Integration

ELCRec is a subclass of the framework's `SASRec` and reuses the framework end to end:

* `SeqReader` builds the chronological sequences and the negative samples.
* `BaseRunner` runs the training loop, the per-epoch validation, the early stopping and the
  best-checkpoint restore.
* The shared ranking loss in `BaseModel` is used unchanged for all three models.

`ELCRec.py` is a single self-contained file. `setup.sh` copies it into
`ReChorus/src/models/sequential/`; **no ReChorus source file is modified**. The pinned ReChorus
revision exposes `self.main_topk`, so `--main_metric NDCG@20` selects on validation NDCG@20
without patching the framework.

Evaluation keeps ReChorus's sampled-ranking protocol (1 positive + 99 sampled negatives), not
full-catalogue ranking.

## Model Architecture

The encoder is a causal self-attention block over item embeddings plus reversed-position
embeddings. The hidden state at the last valid position scores the candidates by inner product:

    y_hat = h_t^T e_i

On top of that backbone ELCRec adds three auxiliary objectives, optimised jointly with the
ranking loss:

| Component | What it does | Weight flag |
| --- | --- | --- |
| End-to-end learnable clustering | Learnable intent centres are pulled toward mean-pooled behaviour representations, while an off-diagonal penalty separates the centres from each other. | `--cluster_weight` |
| Instance contrastive learning | Two independently masked views of the same history are aligned; each position embedding is offset by its nearest prototype before pooling. | `--instance_weight` |
| Intent contrastive learning | The nearest centre of the unmasked sequence supplies a pseudo-label that the masked views must reproduce in centre space. | `--intent_weight` |

The masked views exist only during training, so inference uses the plain backbone. All three
weight flags remain part of the model implementation and are exposed as command-line options;
this project does not vary them.

## Installation

Verified with Python 3.12.12 and PyTorch 2.4.1+cu124.

```bash
pip install -r requirements.txt
./setup.sh                  # clones ReChorus at the pinned commit and installs ELCRec.py
```

## Datasets

* **Grocery_and_Gourmet_Food** ships with ReChorus (`ReChorus/data/Grocery_and_Gourmet_Food/`)
  and needs no preparation: 14,681 users, 8,713 items, 121,892 training interactions, 14,681
  validation and 14,681 test records.
* **MovieLens-1M** is built from the raw GroupLens ratings:

```bash
curl -LO https://files.grouplens.org/datasets/movielens/ml-1m.zip
unzip ml-1m.zip
python prepare_movielens.py ml-1m/ratings.dat --output ReChorus/data/MovieLens_1M
```

`prepare_movielens.py` keeps ratings >= 4, drops users with fewer than 3 interactions, re-indexes
ids from 1, sorts by `(user, time, item)`, holds out the last interaction for test and the
second-to-last for validation, and samples 99 negatives per validation/test record with a fixed
seed. Result: 6,035 users, 3,533 movies, 563,206 training interactions, 6,035 validation and
6,035 test records.

Delete `ReChorus/data/<dataset>/SeqReader.pkl` after changing a split, otherwise the cached
corpus is reused.

## Experimental Configuration

Shared by all three models: `epoch 300`, `early_stop 40`, `emb_size 64`, `history_max 50`,
`batch_size 256`, `eval_batch_size 256`, `Adam`, `lr 0.001`, `l2 0`, `random_seed 0`,
`topk 5,10,20`, `metric NDCG,HR`, `main_metric NDCG@20`.

SASRec and ELCRec share the Transformer trunk (`num_layers 2`, `num_heads 2`, `dropout 0.5`).
GRU4Rec receives only the options it defines (`emb_size`, `hidden_size`).

ELCRec-specific: `num_intents 256`, `cluster_weight 0.1`, `instance_weight 0.1`,
`intent_weight 0.1`, `mask_rate 0.2`, plus the dataset-specific temperature below.

### Temperature

The temperature of the intent contrastive loss is a configuration, not a research question here.
Two candidate values (1.0 and 0.2) were run per dataset with every other setting fixed, and the
value with the higher **validation NDCG@20** was adopted; test metrics were never used to choose
it. The choice is recorded in `configs.py` and in `results.csv` (`temperature` column), and the
per-epoch record of the candidate runs is kept in `temperature_selection/`.

| Dataset | tau=1.0 dev NDCG@20 | tau=0.2 dev NDCG@20 | Adopted |
| --- | ---: | ---: | ---: |
| Grocery | 0.3587 (epoch 5) | **0.3620 (epoch 3)** | **0.2** |
| MovieLens-1M | **0.6189 (epoch 75)** | 0.6100 (epoch 163) | **1.0** |

The two datasets disagree: tau=0.2 is better on Grocery but worse on MovieLens-1M, so no single
value is adopted globally. This port normalises representations before the contrastive logits, so
the temperature controls the effective dynamic range of a bounded similarity rather than of a
dot product, and how much that helps depends on the dataset.

![Temperature selection](temperature_selection/temperature_selection.png)

Both candidates' validation curves are in `temperature_selection/temperature_history.csv`; the
dotted horizontal lines mark each curve's best value.

## Running Experiments

```bash
export PYTHON=python3        # interpreter used for every run
export GPU=0                 # first GPU
export GPU_B=0               # second GPU; set different from GPU to run both datasets in parallel
bash scripts/run_all.sh      # 6 formal runs -> results.csv + training_history.csv -> figures
```

`run_all.sh` runs the Grocery jobs, the MovieLens-1M jobs, then `extract_results.py` and
`make_plots.py`. With `GPU_B` equal to `GPU` the two datasets run one after another; with a
different value they run concurrently and the script fails if either side fails. `LOG_DIR`
selects where the logs go and is passed through to the extraction step.

The ELCRec temperature is read from `configs.py` by both run scripts, so the formal runs always
use the recorded configuration; the baselines never receive ELCRec-only flags.

Individual stages:

```bash
bash scripts/run_grocery.sh      # Grocery: ELCRec, SASRec, GRU4Rec
bash scripts/run_movielens.sh    # MovieLens-1M: ELCRec, SASRec, GRU4Rec
python extract_results.py        # logs -> results.csv, training_history.csv
python make_plots.py             # CSV -> figures/
```

To re-run the temperature candidates (optional, for auditing the configuration):

```bash
bash scripts/run_temperature.sh          # tau=0.2 on both datasets
python compare_temperature.py            # -> temperature_selection/*.csv
python make_plots.py --include-temperature
```

`extract_results.py` writes its CSVs only when all six logs are present; otherwise it leaves the
committed results untouched, so a fresh clone without logs keeps the released numbers.
`make_plots.py` needs no logs at all, because every figure is drawn from the committed CSVs.

## Main Results

Test metrics on the sampled-ranking protocol. The model is selected on validation NDCG@20 and
then evaluated once on test; seed 0. Bold marks the best value of each metric within a dataset.

| Grocery | ELCRec (tau=0.2) | **0.3614** | **0.2631** | **0.4507** | **0.2919** | 0.5593 | **0.3193** |
| Grocery | SASRec | 0.3557 | 0.2609 | 0.4502 | 0.2914 | 0.5587 | 0.3187 |
| Grocery | GRU4Rec | 0.3394 | 0.2456 | 0.4404 | 0.2783 | **0.5707** | 0.3111 |
| MovieLens-1M | ELCRec (tau=1.0) | **0.6903** | 0.5242 | **0.8091** | 0.5629 | 0.9007 | 0.5863 |
| MovieLens-1M | SASRec | 0.6845 | **0.5253** | 0.8086 | **0.5657** | **0.9017** | **0.5894** |
| MovieLens-1M | GRU4Rec | 0.6620 | 0.4990 | 0.7909 | 0.5409 | 0.8903 | 0.5662 |

![Test performance](figures/results.png)

**Grocery.** ELCRec at tau=0.2 leads five of the six metrics: HR@5 0.3614 against 0.3557 for
SASRec, and NDCG@20 0.3193 against 0.3187. Its margin over SASRec is small (+1.7% relative on
HR@5, +0.2% on NDCG@20), and SASRec stays within 0.0006 of it on HR@20. GRU4Rec has the highest
HR@20 (0.5707) but is last on every NDCG metric. ELCRec is clearly ahead of GRU4Rec on the
position-weighted metrics.

**MovieLens-1M.** ELCRec at tau=1.0 leads HR@5 (0.6903) and HR@10 (0.8091) but not the NDCG
metrics: SASRec takes NDCG@5 (0.5253), NDCG@10 (0.5657) and NDCG@20 (0.5894 against 0.5863 for
ELCRec). The two are level within 0.003 on NDCG@20, so neither can be called better here. Both
Transformer models are ahead of GRU4Rec across the board.

Overall, ELCRec is competitive with SASRec rather than uniformly superior: it leads most metrics
on Grocery and only the two HR metrics on MovieLens-1M, and the gaps in either direction are small
relative to what a single seed can resolve.

## Training Curves

Validation NDCG@20 and training loss per epoch, from `training_history.csv`:

| Grocery | MovieLens-1M |
| --- | --- |
| ![Grocery](figures/training_Grocery_and_Gourmet_Food.png) | ![MovieLens](figures/training_MovieLens_1M.png) |

Validation NDCG@20 and training loss per epoch, from `training_history.csv` (628 per-epoch
records across the six formal runs):

| Grocery | MovieLens-1M |
| --- | --- |
| ![Grocery](figures/training_Grocery_and_Gourmet_Food.png) | ![MovieLens](figures/training_MovieLens_1M.png) |

Best validation NDCG@20 and the epoch it was reached at:

| Dataset | ELCRec | SASRec | GRU4Rec |
| --- | ---: | ---: | ---: |
| Grocery | 0.3620 (epoch 3) | 0.3586 (epoch 9) | 0.3522 (epoch 75) |
| MovieLens-1M | 0.6189 (epoch 75) | 0.6199 (epoch 160) | 0.6067 (epoch 72) |

The number of epochs needed differs markedly: ELCRec peaks within a few epochs on Grocery,
whereas on MovieLens-1M all three models keep improving for tens of epochs before the 40-epoch
patience expires. ELCRec's masking views make each of its epochs roughly 2.8x more expensive than
a SASRec epoch. The best-epoch counts describe the learning process and are not evidence of a
training-cost or efficiency advantage.

## Reproducibility Notes

* **Single seed.** Every number comes from `random_seed 0`. No variance estimate accompanies any
  comparison, so differences of the size seen here cannot be read as significant.
* **Sampled ranking.** Evaluation uses 1 positive + 99 sampled negatives, not the full catalogue.
  Absolute scores are therefore not comparable with full-ranking numbers reported elsewhere.
* **Framework port, not the original code.** This implementation follows the ELCRec idea but
  differs from the authors' release in its augmentation operators, pseudo-label schedule, pooled
  representation and loss conventions; it also uses ReChorus's ranking loss and its per-batch
  cluster handling instead of the official trainer. The numbers characterise this port.
* **Scope of the validation.** The comparison covers whole models on end-to-end recommendation
  performance. It does not isolate the contribution of the individual auxiliary objectives, so no
  module-level effectiveness claim is made.
* **Temperature choice.** One candidate value per dataset was added on top of the default, chosen
  on a single validation split at one seed. It is a configuration decision, not a sensitivity
  analysis.
* **Re-running** produces new logs and CSVs from your own run; the committed ones are the archived
  reference results.

## References and License

1. Liu Y., Zhu S., Xia J., Ma Y., Ma J., Liu X., Yu S., Zhang K., Zhong W. *End-to-end Learnable
   Clustering for Intent Learning in Recommendation.* NeurIPS 2024.
   [paper](https://proceedings.neurips.cc/paper_files/paper/2024/hash/0b5669c3b07bb8429af19a7919376ff5-Abstract-Conference.html)
2. Kang W.-C., McAuley J. *Self-Attentive Sequential Recommendation.* ICDM 2018.
3. Hidasi B., Karatzoglou A., Baltrunas L., Tikk D. *Session-based Recommendations with Recurrent
   Neural Networks.* ICLR 2016.
4. Chen Y., Liu Z., Li J., McAuley J., Xiong C. *Intent Contrastive Learning for Sequential
   Recommendation.* WWW 2022.
5. Liu Y., Liang K., Xia J., Zhou S., Yang X., Liu X., Li S. Z. *Dink-Net: Neural Clustering on
   Large Graphs.* ICML 2023.

Sources:

* ELCRec official implementation: [yueliu1999/ELCRec](https://github.com/yueliu1999/ELCRec) (MIT).
* Framework: [THUwangcy/ReChorus](https://github.com/THUwangcy/ReChorus) (MIT), commit
  `c164ec4303cc20ddcfbd1b57de366a481811d1e5`.
* Course project base: [zzx330/ELCRec](https://github.com/zzx330/ELCRec).
* Data: [Amazon Grocery_and_Gourmet_Food](http://jmcauley.ucsd.edu/data/amazon/) via ReChorus;
  [MovieLens-1M](https://grouplens.org/datasets/movielens/1m/) (GroupLens).

Released under the MIT License; see [LICENSE](LICENSE).
