# Reproduction and Performance Analysis of ELCRec within the ReChorus Framework

This project reproduces **ELCRec** (*End-to-end Learnable Clustering for Intent Learning in
Recommendation*, NeurIPS 2024) inside the unified [ReChorus](https://github.com/THUwangcy/ReChorus)
framework and compares it against two same-family sequential recommenders already available in
that framework, **SASRec** and **GRU4Rec**, on two of the framework's supported datasets,
**Grocery_and_Gourmet_Food** and **MovieLens-1M**.

The scope is the course requirement: reproduce the algorithm within the framework and analyse
its end-to-end recommendation performance against the two baselines under one shared protocol.
It is not a module-level study of ELCRec's auxiliary objectives, and no claim of that kind is
made here.

## Project Overview

| Item | Choice |
| --- | --- |
| Reproduced method | ELCRec (intent learning with end-to-end learnable clustering) |
| Baselines | SASRec, GRU4Rec (both shipped with ReChorus) |
| Datasets | Grocery_and_Gourmet_Food, MovieLens-1M |
| Framework | ReChorus, commit `c164ec4303cc20ddcfbd1b57de366a481811d1e5` |
| Main experiments | 6 runs (2 datasets x 3 models), 6 test metrics each |
| Supplementary | one temperature control on Grocery (kept separate, not part of the defaults) |

All six main runs use the same data split, candidate sets, training budget, early-stopping rule
and evaluation code. The model is always selected on validation NDCG@20 and evaluated once on
test.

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
this project simply does not vary them.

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

ELCRec-specific: `num_intents 256`, `temperature 1.0`, `cluster_weight 0.1`,
`instance_weight 0.1`, `intent_weight 0.1`, `mask_rate 0.2`.

The epoch budget, the early-stopping patience, the temperature and the batch size follow the
official ELCRec code. Grocery has no dataset-specific hyper-parameters in the paper, so the
ELCRec-specific values above are the paper's reference configuration rather than values tuned
for this dataset.

## Running Experiments

```bash
export PYTHON=python3        # interpreter used for every run
export GPU=0                 # first GPU
export GPU_B=0               # second GPU; set different from GPU to run both datasets in parallel
bash scripts/run_all.sh      # 6 main runs -> results.csv + training_history.csv -> figures
```

`run_all.sh` runs the Grocery jobs, the MovieLens-1M jobs, then `extract_results.py` and
`make_plots.py`. With `GPU_B` equal to `GPU` the two datasets run one after another; with a
different value they run concurrently and the script fails if either side fails. `LOG_DIR`
selects where the logs go and is passed through to the extraction step.

Individual stages:

```bash
bash scripts/run_grocery.sh      # Grocery: ELCRec, SASRec, GRU4Rec
bash scripts/run_movielens.sh    # MovieLens-1M: ELCRec, SASRec, GRU4Rec
python extract_results.py        # logs -> results.csv, training_history.csv
python make_plots.py             # CSV -> figures/
```

`extract_results.py` writes its CSVs only when all six logs are present; otherwise it leaves the
committed results untouched, so a fresh clone without logs keeps the released numbers.
`make_plots.py` needs no logs at all, because every figure is drawn from the committed CSVs.

## Main Results

Test metrics on the sampled-ranking protocol. The model is selected on validation NDCG@20 and
then evaluated once on test; seed 0. Bold marks the best value of each metric within a dataset.

| Dataset | Model | HR@5 | NDCG@5 | HR@10 | NDCG@10 | HR@20 | NDCG@20 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Grocery | GRU4Rec | 0.3394 | 0.2456 | 0.4404 | 0.2783 | **0.5707** | 0.3111 |
| Grocery | SASRec | **0.3557** | **0.2609** | **0.4502** | **0.2914** | 0.5587 | **0.3187** |
| Grocery | ELCRec | 0.3542 | 0.2540 | 0.4476 | 0.2842 | 0.5552 | 0.3112 |
| MovieLens-1M | GRU4Rec | 0.6620 | 0.4990 | 0.7909 | 0.5409 | 0.8903 | 0.5662 |
| MovieLens-1M | SASRec | 0.6845 | **0.5253** | 0.8086 | **0.5657** | **0.9017** | **0.5894** |
| MovieLens-1M | ELCRec | **0.6903** | 0.5242 | **0.8091** | 0.5629 | 0.9007 | 0.5863 |

![Test performance](figures/results.png)

What the numbers show:

* On Grocery, SASRec leads five of six metrics and takes NDCG@20 at 0.3187 against 0.3112 for
  ELCRec; GRU4Rec has the highest HR@20 (0.5707). ELCRec does not lead any metric here, although
  it stays within 0.007 of SASRec on NDCG@20.
* On MovieLens-1M, ELCRec has the highest HR@5 (0.6903) and HR@10 (0.8091), while SASRec leads
  NDCG@5, NDCG@10, HR@20 and NDCG@20, taking NDCG@20 at 0.5894 against 0.5863 for ELCRec.
* ELCRec is ahead of GRU4Rec on most metrics of both datasets, but the margins are small.

Taken together, the ported ELCRec matches the sequential baselines rather than beating them, and
it does not lead on the primary selection metric NDCG@20 on either dataset. These differences are
all small and come from a single seed.

## Training Curves

Validation NDCG@20 and training loss per epoch, from `training_history.csv` (630 per-epoch
records across the six main runs):

| Grocery | MovieLens-1M |
| --- | --- |
| ![Grocery](figures/training_Grocery_and_Gourmet_Food.png) | ![MovieLens](figures/training_MovieLens_1M.png) |

Best validation NDCG@20 is reached at epoch 5 for ELCRec, 9 for SASRec and 75 for GRU4Rec on
Grocery, and at epoch 75, 160 and 72 respectively on MovieLens-1M. The number of epochs differs
markedly between methods. The masking views make an ELCRec epoch roughly 2.8x more expensive than
a SASRec epoch. The best-epoch counts describe the learning process and are not evidence of a
training-cost advantage.

## Supplementary Experiment: Temperature Comparison

This is a separate single-variable control, not part of the default pipeline and not part of the
main results above. This port L2-normalises behaviour representations and intent centres before
computing cosine-based contrastive logits, so the contrastive logits are bounded in [-1, 1]; the
temperature regime that suits a dot-product objective therefore does not carry over directly.
The control repeats the **Grocery ELCRec** run with `--temperature 0.2` instead of `1.0`; the
other 27 effective settings are identical.

```bash
# run the control (writes logs/temperature/ by default)
export GPU=0
bash scripts/run_temperature.sh

# rebuild its CSV from the logs it wrote
python compare_temperature.py

# redraw its figure (skipped unless asked for)
python make_plots.py --include-temperature
```

| Metric | temperature 1.0 | temperature 0.2 |
| --- | ---: | ---: |
| Best validation NDCG@20 | 0.3587 | **0.3620** |
| Best validation HR@20 | 0.6086 | 0.6085 |
| Best epoch | 5 | 3 |
| Test HR@5 | 0.3542 | 0.3614 |
| Test NDCG@5 | 0.2540 | 0.2631 |
| Test HR@10 | 0.4476 | 0.4507 |
| Test NDCG@10 | 0.2842 | 0.2919 |
| Test HR@20 | 0.5552 | 0.5593 |
| Test NDCG@20 | 0.3112 | **0.3193** |

![Temperature curves](temperature_comparison/temperature_curves.png)

All six test metrics are higher at temperature 0.2, and the relative gain is larger for NDCG than
for HR at every cutoff, so the change concerns the ranking position of relevant items rather
than the number of positives retrieved. The validation side is consistent: NDCG@20 rises while
HR@20 stays flat.

This is **one control run on one dataset at one seed**, and the control ran on a different GPU
from the archived temperature-1.0 run. It is a targeted check that the temperature is coupled to
the similarity scale of this particular normalised implementation, not a temperature sensitivity
analysis, and it carries no statistical claim. Temperature 0.2 for MovieLens-1M was not run, and
these numbers never replace `results.csv`.

## Reproducibility Notes

* **Single seed.** Every number comes from `random_seed 0`. No variance estimate accompanies any
  comparison, so differences of the size seen here cannot be read as significant.
* **Sampled ranking.** Evaluation uses 1 positive + 99 sampled negatives, not the full catalogue.
  Absolute scores are therefore not comparable with full-ranking numbers reported elsewhere.
* **Framework port, not the original code.** This implementation follows the ELCRec idea but
  differs from the authors' release in its augmentation operators, pseudo-label schedule, pooled
  representation and loss conventions; it also uses ReChorus's ranking loss and its per-stage
  cluster handling instead of the official trainer. The numbers characterise this port.
* **Scope of the validation.** The main experiment compares whole models on end-to-end
  recommendation performance. It does not isolate the contribution of the individual auxiliary
  objectives, so no module-level effectiveness claim is made.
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
