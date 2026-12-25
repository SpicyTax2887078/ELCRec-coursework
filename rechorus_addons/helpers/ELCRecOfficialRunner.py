"""Official-configuration ELCRec runner for ReChorus (new file).

Implements the ELCRec-author training protocol:
  * per-position binary cross-entropy next-item loss with per-position random negatives
  * official random augmentation (Crop 0.2 / Mask 0.7 / Reorder 0.2; two views)
  * faiss KMeans initialisation of intent centres at epoch 0
  * Hybrid contrastive loss (instance CL + intent PCL) and ELCM-like cluster distance terms
  * full-catalogue validation every epoch with history masking and official HIT/NDCG@5,20
    (best checkpoint selected on full-catalogue dev NDCG@20, patience 40),
    followed by a single full-catalogue test evaluation.

It is selected by setting model.runner = 'ELCRecOfficialRunner'; model class is
models.sequential.ELCRecOfficial.ELCRecOfficial. No existing ReChorus source file is modified.
"""

import copy
import gc
import logging
import math
import os
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
from torch.utils.data import DataLoader, Dataset, RandomSampler, SequentialSampler

from helpers.BaseRunner import BaseRunner
from utils import utils

try:
    import faiss
except ImportError:  # pragma: no cover
    faiss = None


# --------------------------------------------------------------------------- #
# Official augmentation operators (ELCRec-author/src/data_augmentation.py)
# --------------------------------------------------------------------------- #
class Crop(object):
    def __init__(self, tao=0.2):
        self.tao = tao

    def __call__(self, sequence):
        copied_sequence = copy.deepcopy(sequence)
        sub_seq_length = int(self.tao * len(copied_sequence))
        start_index = random.randint(0, len(copied_sequence) - sub_seq_length - 1)
        if sub_seq_length < 1:
            return [copied_sequence[start_index]]
        else:
            cropped_seq = copied_sequence[start_index: start_index + sub_seq_length]
            return cropped_seq


class Mask(object):
    def __init__(self, gamma=0.7):
        self.gamma = gamma

    def __call__(self, sequence):
        copied_sequence = copy.deepcopy(sequence)
        mask_nums = int(self.gamma * len(copied_sequence))
        mask = [0 for _ in range(mask_nums)]
        mask_idx = random.sample([i for i in range(len(copied_sequence))], k=mask_nums)
        for idx, mask_value in zip(mask_idx, mask):
            copied_sequence[idx] = mask_value
        return copied_sequence


class Reorder(object):
    def __init__(self, beta=0.2):
        self.beta = beta

    def __call__(self, sequence):
        copied_sequence = copy.deepcopy(sequence)
        sub_seq_length = int(self.beta * len(copied_sequence))
        start_index = random.randint(0, len(copied_sequence) - sub_seq_length - 1)
        sub_seq = copied_sequence[start_index: start_index + sub_seq_length]
        random.shuffle(sub_seq)
        reordered_seq = copied_sequence[:start_index] + sub_seq + copied_sequence[
            start_index + sub_seq_length:]
        assert len(copied_sequence) == len(reordered_seq)
        return reordered_seq


class AugRandom(object):
    def __init__(self, tao=0.2, gamma=0.7, beta=0.2):
        self.data_augmentation_methods = [Crop(tao=tao), Mask(gamma=gamma), Reorder(beta=beta)]

    def __call__(self, sequence):
        augment_method_idx = random.randint(0, len(self.data_augmentation_methods) - 1)
        augment_method = self.data_augmentation_methods[augment_method_idx]
        return augment_method(sequence)


# --------------------------------------------------------------------------- #
# Official datasets.py behavior (left padding to max_seq_length)
# --------------------------------------------------------------------------- #
def nCr(n, r):
    f = math.factorial
    return f(n) // f(r) // f(n - r)


def neg_sample(item_set, item_size):
    item = random.randint(1, item_size - 1)
    while item in item_set:
        item = random.randint(1, item_size - 1)
    return item


class OfficialDataset(Dataset):
    def __init__(self, args, user_seq, data_type="train"):
        self.args = args
        self.user_seq = user_seq
        self.data_type = data_type
        self.max_len = args.max_seq_length
        self.augmentations = {
            "crop": Crop(tao=args.tao),
            "mask": Mask(gamma=args.gamma),
            "reorder": Reorder(beta=args.beta),
            "random": AugRandom(tao=args.tao, gamma=args.gamma, beta=args.beta),
        }
        if self.args.augment_type not in self.augmentations:
            raise ValueError(f"augmentation type: '{self.args.augment_type}' is invalid")
        self.base_transform = self.augmentations[self.args.augment_type]
        self.n_views = self.args.n_views

    def _one_pair_data_augmentation(self, input_ids):
        augmented_seqs = []
        for _ in range(2):
            augmented_input_ids = self.base_transform(input_ids)
            pad_len = self.max_len - len(augmented_input_ids)
            augmented_input_ids = [0] * pad_len + augmented_input_ids
            augmented_input_ids = augmented_input_ids[-self.max_len:]
            assert len(augmented_input_ids) == self.max_len
            augmented_seqs.append(torch.tensor(augmented_input_ids, dtype=torch.long))
        return augmented_seqs

    def _process_sequence_label_signal(self, seq_label_signal):
        return torch.tensor(seq_label_signal, dtype=torch.long)

    def _data_sample_rec_task(self, user_id, items, input_ids, target_pos, answer):
        copied_input_ids = copy.deepcopy(input_ids)
        target_neg = []
        seq_set = set(items)
        for _ in copied_input_ids:
            target_neg.append(neg_sample(seq_set, self.args.item_size))
        pad_len = self.max_len - len(copied_input_ids)
        copied_input_ids = [0] * pad_len + copied_input_ids
        target_pos = [0] * pad_len + target_pos
        target_neg = [0] * pad_len + target_neg
        copied_input_ids = copied_input_ids[-self.max_len:]
        target_pos = target_pos[-self.max_len:]
        target_neg = target_neg[-self.max_len:]
        assert len(copied_input_ids) == self.max_len
        assert len(target_pos) == self.max_len
        assert len(target_neg) == self.max_len
        return (
            torch.tensor(user_id, dtype=torch.long),
            torch.tensor(copied_input_ids, dtype=torch.long),
            torch.tensor(target_pos, dtype=torch.long),
            torch.tensor(target_neg, dtype=torch.long),
            torch.tensor(answer, dtype=torch.long),
        )

    def __len__(self):
        return len(self.user_seq)

    def __getitem__(self, index):
        user_id = index
        items = self.user_seq[index]
        assert self.data_type in {"train", "valid", "test"}
        if self.data_type == "train":
            input_ids = items[:-3]
            target_pos = items[1:-2]
            seq_label_signal = items[-2]
            answer = [0]
        elif self.data_type == "valid":
            input_ids = items[:-2]
            target_pos = items[1:-1]
            answer = [items[-2]]
        else:
            input_ids = items[:-1]
            target_pos = items[1:]
            answer = [items[-1]]
        cur_rec_tensors = self._data_sample_rec_task(user_id, items, input_ids, target_pos, answer)
        if self.data_type == "train":
            cf_tensors_list = []
            total_augmentation_pairs = nCr(self.n_views, 2)
            for _ in range(total_augmentation_pairs):
                cf_tensors_list.append(self._one_pair_data_augmentation(input_ids))
            seq_class_label = self._process_sequence_label_signal(seq_label_signal)
            return cur_rec_tensors, cf_tensors_list, seq_class_label
        return cur_rec_tensors


# --------------------------------------------------------------------------- #
# Official KMeans wrapper (ELCRec-author/src/models.py)
# --------------------------------------------------------------------------- #
class KMeansObj(object):
    def __init__(self, num_cluster, seed, hidden_size, device="cpu"):
        self.seed = seed
        self.num_cluster = num_cluster
        self.max_points_per_centroid = 4096
        self.min_points_per_centroid = 0
        self.device = device
        self.hidden_size = hidden_size
        self.clus, self.index = self.__init_cluster(self.hidden_size)
        self.centroids = None

    def __init_cluster(self, hidden_size, verbose=False, niter=20, nredo=5):
        if faiss is None:
            raise ImportError("faiss is required by ELCRecOfficialRunner KMeans")
        clus = faiss.Clustering(hidden_size, self.num_cluster)
        clus.verbose = verbose
        clus.niter = niter
        clus.nredo = nredo
        clus.seed = self.seed
        clus.max_points_per_centroid = self.max_points_per_centroid
        clus.min_points_per_centroid = self.min_points_per_centroid
        index = faiss.IndexFlatL2(hidden_size)
        return clus, index

    def train(self, x):
        if x.shape[0] > self.num_cluster:
            self.clus.train(x, self.index)
        centroids = faiss.vector_to_array(self.clus.centroids).reshape(
            self.num_cluster, self.hidden_size)
        centroids = torch.tensor(centroids, requires_grad=True).to(self.device)
        self.centroids = F.normalize(centroids, p=2, dim=1)


# --------------------------------------------------------------------------- #
# Official contrastive losses (ELCRec-author/src/modules.py)
# --------------------------------------------------------------------------- #
class NCELoss(nn.Module):
    def __init__(self, temperature, device):
        super(NCELoss, self).__init__()
        self.device = device
        self.criterion = nn.CrossEntropyLoss().to(self.device)
        self.temperature = temperature
        self.cossim = nn.CosineSimilarity(dim=-1).to(self.device)

    def forward(self, batch_sample_one, batch_sample_two, intent_ids=None):
        sim11 = torch.matmul(batch_sample_one, batch_sample_one.T) / self.temperature
        sim22 = torch.matmul(batch_sample_two, batch_sample_two.T) / self.temperature
        sim12 = torch.matmul(batch_sample_one, batch_sample_two.T) / self.temperature
        d = sim12.shape[-1]
        if intent_ids is not None:
            intent_ids = intent_ids.contiguous().view(-1, 1)
            mask_11_22 = torch.eq(intent_ids, intent_ids.T).long().to(self.device)
            sim11[mask_11_22 == 1] = float("-inf")
            sim22[mask_11_22 == 1] = float("-inf")
            eye_metrix = torch.eye(d, dtype=torch.long).to(self.device)
            mask_11_22[eye_metrix == 1] = 0
            sim12[mask_11_22 == 1] = float("-inf")
        else:
            mask = torch.eye(d, dtype=torch.long).to(self.device)
            sim11[mask == 1] = float("-inf")
            sim22[mask == 1] = float("-inf")

        raw_scores1 = torch.cat([sim12, sim11], dim=-1)
        raw_scores2 = torch.cat([sim22, sim12.transpose(-1, -2)], dim=-1)
        logits = torch.cat([raw_scores1, raw_scores2], dim=-2)
        labels = torch.arange(2 * d, dtype=torch.long, device=logits.device)
        nce_loss = self.criterion(logits, labels)
        return nce_loss


class PCLoss(nn.Module):
    def __init__(self, temperature, device, contrast_mode="all"):
        super(PCLoss, self).__init__()
        self.contrast_mode = contrast_mode
        self.criterion = NCELoss(temperature, device)

    def forward(self, batch_sample_one, batch_sample_two, intents, intent_ids):
        mean_pcl_loss = 0
        if intent_ids is not None:
            for intent, intent_id in zip(intents, intent_ids):
                mean_pcl_loss += self.criterion(batch_sample_one, intent, intent_id)
                mean_pcl_loss += self.criterion(batch_sample_two, intent, intent_id)
            mean_pcl_loss /= 2 * len(intents)
        else:
            for intent in intents:
                mean_pcl_loss += self.criterion(batch_sample_one, intent, intent_ids=None)
                mean_pcl_loss += self.criterion(batch_sample_two, intent, intent_ids=None)
            mean_pcl_loss /= 2 * len(intents)
        return mean_pcl_loss


# --------------------------------------------------------------------------- #
# Official metrics (ELCRec-author/src/utils.py)
# --------------------------------------------------------------------------- #
def recall_at_k(actual, predicted, topk):
    sum_recall = 0.0
    num_users = len(predicted)
    true_users = 0
    for i in range(num_users):
        act_set = set(actual[i])
        pred_set = set(predicted[i][:topk])
        if len(act_set) != 0:
            sum_recall += len(act_set & pred_set) / float(len(act_set))
            true_users += 1
    return sum_recall / true_users


def idcg_k(k):
    res = sum([1.0 / math.log(i + 2, 2) for i in range(k)])
    return res if res else 1.0


def ndcg_k(actual, predicted, topk):
    res = 0
    for user_id in range(len(actual)):
        k = min(topk, len(actual[user_id]))
        idcg = idcg_k(k)
        dcg_k = sum([int(predicted[user_id][j] in set(actual[user_id]))
                     / math.log(j + 2, 2) for j in range(topk)])
        res += dcg_k / idcg
    return res / float(len(actual))


# --------------------------------------------------------------------------- #
# ReChorus runner
# --------------------------------------------------------------------------- #
class ELCRecOfficialRunner(BaseRunner):
    @staticmethod
    def parse_runner_args(parser):
        # reuse BaseRunner's standard args (epoch, early_stop, lr, batch_size, ...)
        return BaseRunner.parse_runner_args(parser)

    def __init__(self, args):
        super(ELCRecOfficialRunner, self).__init__(args)
        self.args = args
        self.model = None
        self.corpus = None
        self._setup_done = False
        self._final = {}

    # ----------------------------- setup ---------------------------------- #
    def _setup(self, model, corpus):
        if self._setup_done and self.model is model:
            return
        self.device = getattr(self.args, 'device', None)
        if self.device is None:
            self.device = next(model.parameters()).device

        # Reconstruct the author's ordered user sequences from ReChorus corpus
        user_seq = []
        for u in range(1, corpus.n_users):
            user_seq.append([int(it) for it, _ in corpus.user_his[u]])
        self.user_seq = user_seq
        self.args.item_size = corpus.n_items + 1
        self.args.mask_id = corpus.n_items

        self.train_dataset = OfficialDataset(self.args, user_seq, "train")
        self.cluster_dataset = OfficialDataset(self.args, user_seq, "train")
        self.valid_dataset = OfficialDataset(self.args, user_seq, "valid")
        self.test_dataset = OfficialDataset(self.args, user_seq, "test")
        self.train_dataloader = DataLoader(
            self.train_dataset, sampler=RandomSampler(self.train_dataset),
            batch_size=self.args.batch_size, num_workers=0)
        self.cluster_dataloader = DataLoader(
            self.cluster_dataset, sampler=SequentialSampler(self.cluster_dataset),
            batch_size=self.args.batch_size, num_workers=0)
        eval_bs = getattr(self.args, 'eval_batch_size', self.args.batch_size) or self.args.batch_size
        self.eval_dataloader = DataLoader(
            self.valid_dataset, batch_size=eval_bs, shuffle=False, num_workers=0)
        self.test_dataloader = DataLoader(
            self.test_dataset, batch_size=eval_bs, shuffle=False, num_workers=0)

        self.model = model
        self.corpus = corpus
        self.cf_criterion = NCELoss(self.args.temperature, self.device)
        self.pcl_criterion = PCLoss(self.args.temperature, self.device)
        self.clusters = []
        for num_cluster in [int(i) for i in str(self.args.num_intent_clusters).split(",")]:
            hs = (self.args.hidden_size if self.args.seq_representation_type == "mean"
                  else self.args.hidden_size * self.args.max_seq_length)
            self.clusters.append(KMeansObj(
                num_cluster, self.args.random_seed, hs, device=self.device))
        self.optim = Adam(
            model.parameters(), lr=self.args.lr,
            betas=(self.args.adam_beta1, self.args.adam_beta2),
            weight_decay=self.args.weight_decay)
        self._setup_done = True

    def _save_model(self):
        os.makedirs(os.path.dirname(self.model.model_path) or '.', exist_ok=True)
        torch.save({k: v.detach().cpu() for k, v in self.model.state_dict().items()},
                   self.model.model_path)

    def _load_model(self):
        sd = torch.load(self.model.model_path, map_location='cpu', weights_only=True)
        self.model.load_state_dict(sd)

    # ----------------------------- losses --------------------------------- #
    def cross_entropy(self, seq_out, pos_ids, neg_ids):
        pos_emb = self.model.item_embeddings(pos_ids)
        neg_emb = self.model.item_embeddings(neg_ids)
        pos = pos_emb.view(-1, pos_emb.size(2))
        neg = neg_emb.view(-1, neg_emb.size(2))
        seq_emb = seq_out.view(-1, self.args.hidden_size)
        pos_logits = torch.sum(pos * seq_emb, -1)
        neg_logits = torch.sum(neg * seq_emb, -1)
        istarget = (pos_ids > 0).view(pos_ids.size(0) * self.args.max_seq_length).float()
        loss = torch.sum(
            -torch.log(torch.sigmoid(pos_logits) + 1e-24) * istarget
            - torch.log(1 - torch.sigmoid(neg_logits) + 1e-24) * istarget
        ) / torch.sum(istarget)
        return loss

    @staticmethod
    def distance(x, c):
        xx = (x * x).sum(-1).reshape(-1, 1).repeat(1, c.shape[0])
        cc = (c * c).sum(-1).reshape(1, -1).repeat(x.shape[0], 1)
        xx_cc = xx + cc
        xc = x @ c.T
        return xx_cc - 2 * xc

    def _instance_cl_one_pair_contrastive_learning(self, inputs, intent_ids=None):
        cl_batch = torch.cat(inputs, dim=0).to(self.device)
        cl_sequence_output = self.model(cl_batch)
        bz = cl_sequence_output.shape[0]
        seq = cl_sequence_output.shape[1]
        clu_num = self.model.cluster_centers.shape[0]
        xx = (cl_sequence_output * cl_sequence_output).sum(-1).reshape(
            bz, seq, 1).repeat(1, 1, clu_num)
        cc = (self.model.cluster_centers * self.model.cluster_centers).sum(-1).reshape(
            1, 1, clu_num).repeat(bz, seq, 1)
        xc = torch.matmul(cl_sequence_output, self.model.cluster_centers.T)
        dis = xx + cc - 2 * xc
        index = torch.argmin(dis, dim=-1)
        shift = self.model.cluster_centers[index]
        if self.args.prototype == "shift":
            cl_sequence_output = cl_sequence_output + shift
        elif self.args.prototype == "concat":
            cl_sequence_output = torch.concat([cl_sequence_output, shift], dim=-1)
        else:
            raise ValueError(self.args.prototype)
        if self.args.seq_representation_instancecl_type == "mean":
            cl_sequence_output = torch.mean(cl_sequence_output, dim=1, keepdim=False)
        cl_sequence_flatten = cl_sequence_output.view(cl_batch.shape[0], -1)
        batch_size = cl_batch.shape[0] // 2
        cl_output_slice = torch.split(cl_sequence_flatten, batch_size)
        if self.args.de_noise:
            cl_loss = self.cf_criterion(cl_output_slice[0], cl_output_slice[1],
                                        intent_ids=intent_ids)
        else:
            cl_loss = self.cf_criterion(cl_output_slice[0], cl_output_slice[1],
                                        intent_ids=None)
        return cl_loss

    def _pcl_one_pair_contrastive_learning(self, inputs, intents, intent_ids):
        n_views, (bsz, seq_len) = len(inputs), inputs[0].shape
        cl_batch = torch.cat(inputs, dim=0).to(self.device)
        cl_sequence_output = self.model(cl_batch)
        if self.args.seq_representation_type == "mean":
            cl_sequence_output = torch.mean(cl_sequence_output, dim=1, keepdim=False)
        cl_sequence_flatten = cl_sequence_output.view(cl_batch.shape[0], -1)
        cl_output_slice = torch.split(cl_sequence_flatten, bsz)
        if self.args.de_noise:
            cl_loss = self.pcl_criterion(cl_output_slice[0], cl_output_slice[1],
                                         intents=intents, intent_ids=intent_ids)
        else:
            cl_loss = self.pcl_criterion(cl_output_slice[0], cl_output_slice[1],
                                         intents=intents, intent_ids=None)
        return cl_loss

    # ----------------------------- training ------------------------------- #
    def _train_epoch(self, epoch):
        args = self.args
        if args.contrast_type not in ("Hybrid",):
            raise ValueError("ELCRecOfficialRunner currently mirrors Hybrid only")
        # ---- faiss KMeans clustering initialisation at epoch 0 ----
        if args.contrast_type in ("IntentCL", "Hybrid") and epoch >= args.warm_up_epoches:
            if epoch == 0:
                logging.info("Preparing Clustering:")
                self.model.eval()
                kmeans_training_data = []
                with torch.no_grad():
                    for rec_batch, _, _ in self.cluster_dataloader:
                        rec_batch = tuple(t.to(self.device) for t in rec_batch)
                        _, input_ids, target_pos, target_neg, _ = rec_batch
                        sequence_output = self.model(input_ids)
                        if args.seq_representation_type == "mean":
                            sequence_output = torch.mean(sequence_output, dim=1, keepdim=False)
                        sequence_output = sequence_output.view(sequence_output.shape[0], -1)
                        kmeans_training_data.append(sequence_output.detach().cpu().numpy())
                kmeans_training_data = np.concatenate(kmeans_training_data, axis=0)
                logging.info("Training Clusters on %s" % str(kmeans_training_data.shape))
                for cluster in self.clusters:
                    cluster.train(kmeans_training_data)
                    self.model.cluster_centers.data = cluster.centroids
                gc.collect()

        self.model.train()
        rec_avg_loss = 0.0
        joint_avg_loss = 0.0
        n_batches = 0
        for rec_batch, cl_batches, seq_class_label_batches in self.train_dataloader:
            rec_batch = tuple(t.to(self.device) for t in rec_batch)
            _, input_ids, target_pos, target_neg, _ = rec_batch
            sequence_output = self.model(input_ids)
            rec_loss = self.cross_entropy(sequence_output, target_pos, target_neg)

            cl_losses = []
            sample_distance_losses = []
            for cl_batch in cl_batches:
                if args.contrast_type == "Hybrid":
                    if epoch < args.warm_up_epoches:
                        if args.cf_weight != 0:
                            cl_loss1 = self._instance_cl_one_pair_contrastive_learning(
                                cl_batch, intent_ids=seq_class_label_batches)
                            cl_losses.append(args.cf_weight * cl_loss1)
                        continue
                    if args.cf_weight != 0:
                        cl_loss1 = self._instance_cl_one_pair_contrastive_learning(
                            cl_batch, intent_ids=seq_class_label_batches)
                        cl_losses.append(args.cf_weight * cl_loss1)

                    if args.seq_representation_type == "mean":
                        pooled = torch.mean(sequence_output, dim=1, keepdim=False)
                    else:
                        pooled = sequence_output
                    pooled = pooled.view(pooled.shape[0], -1)
                    pooled = F.normalize(pooled, p=2, dim=1)

                    self.model.cluster_centers.data = F.normalize(
                        self.model.cluster_centers.data, p=2, dim=1)
                    center = self.model.cluster_centers
                    sample_center_distance = None
                    index = None
                    if args.trade_off != 0 or args.intent_cf_weight != 0:
                        sample_center_distance = self.distance(pooled, center)
                        index = torch.argmin(sample_center_distance, dim=-1)
                    if args.trade_off != 0:
                        sample_distance_loss = sample_center_distance.mean()
                        center_center_distance = self.distance(center, center)
                        center_distance_loss = -center_center_distance.mean()
                        sample_distance_losses.append(
                            args.trade_off * (sample_distance_loss + center_distance_loss))
                    if args.intent_cf_weight != 0:
                        seq2intent = self.model.cluster_centers[index]
                        intent_ids = [index]
                        seq2intents = [seq2intent]
                        cl_loss3 = self._pcl_one_pair_contrastive_learning(
                            cl_batch, intents=seq2intents, intent_ids=intent_ids)
                        cl_losses.append(args.intent_cf_weight * cl_loss3)

            joint_loss = args.rec_weight * rec_loss
            for cl_loss in cl_losses:
                joint_loss = joint_loss + cl_loss
            for dis_loss in sample_distance_losses:
                joint_loss = joint_loss + dis_loss

            self.optim.zero_grad()
            joint_loss.backward()
            self.optim.step()
            rec_avg_loss += rec_loss.item()
            joint_avg_loss += joint_loss.item()
            n_batches += 1

        return rec_avg_loss / max(n_batches, 1), joint_avg_loss / max(n_batches, 1)

    # ----------------------------- evaluation ----------------------------- #
    @torch.no_grad()
    def _evaluate_full(self, phase):
        loader = self.eval_dataloader if phase == "dev" else self.test_dataloader
        self.model.eval()
        pred_list = None
        answer_list = None
        for i, batch in enumerate(loader):
            batch = tuple(t.to(self.device) for t in batch)
            user_ids, input_ids, target_pos, target_neg, answers = batch
            recommend_output = self.model(input_ids)[:, -1, :]
            rating_pred = torch.matmul(
                recommend_output, self.model.item_embeddings.weight.transpose(0, 1))
            rating_pred = rating_pred.cpu().data.numpy().copy()
            batch_user_index = user_ids.cpu().numpy()
            for row, uid in enumerate(batch_user_index):
                seen = (self.user_seq[int(uid)][:-2] if phase == "dev"
                        else self.user_seq[int(uid)][:-1])
                if seen:
                    rating_pred[row, seen] = 0
            ind = np.argpartition(rating_pred, -20)[:, -20:]
            arr_ind = rating_pred[np.arange(len(rating_pred))[:, None], ind]
            arr_ind_argsort = np.argsort(arr_ind)[np.arange(len(rating_pred)), ::-1]
            batch_pred_list = ind[np.arange(len(rating_pred))[:, None], arr_ind_argsort]
            if i == 0:
                pred_list = batch_pred_list
                answer_list = answers.cpu().numpy()
            else:
                pred_list = np.append(pred_list, batch_pred_list, axis=0)
                answer_list = np.append(answer_list, answers.cpu().numpy(), axis=0)
        recall, ndcg = [], []
        for k in [5, 20]:
            recall.append(recall_at_k(answer_list, pred_list, k))
            ndcg.append(ndcg_k(answer_list, pred_list, k))
        return {
            "HIT@5": recall[0], "NDCG@5": ndcg[0],
            "HIT@20": recall[1], "NDCG@20": ndcg[1],
        }

    def print_res(self, dataset):
        self._setup(dataset.model, dataset.corpus)
        phase = dataset.phase
        if phase in self._final:
            metrics = self._final[phase]
        else:
            # ReChorus main calls print_res(test) before training. Dataset iteration
            # samples target negatives with Python random; preserve RNG state so this
            # call does not perturb the official training RNG sequence.
            py_state = random.getstate()
            np_state = np.random.get_state()
            torch_state = torch.get_rng_state()
            cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
            try:
                metrics = self._evaluate_full(phase)
            finally:
                random.setstate(py_state)
                np.random.set_state(np_state)
                torch.set_rng_state(torch_state)
                if cuda_state is not None:
                    torch.cuda.set_rng_state_all(cuda_state)
        return "HIT@5:{:.4f},NDCG@5:{:.4f},HIT@20:{:.4f},NDCG@20:{:.4f}".format(
            metrics["HIT@5"], metrics["NDCG@5"], metrics["HIT@20"], metrics["NDCG@20"])

    # ----------------------------- main loop ------------------------------ #
    def train(self, data_dict):
        model = data_dict["train"].model
        corpus = data_dict["train"].corpus
        self._setup(model, corpus)
        self._final = {}
        args = self.args
        best_score = -float("inf")
        best_epoch = 0
        best_dev = None
        counter = 0

        logging.info("ELCRecOfficial training: epochs=%d early_stop=%d contrast=%s "
                     "clusters=%s trade_off=%s prototype=%s layers=%d aug=%s",
                     args.epoch, args.early_stop, args.contrast_type,
                     args.num_intent_clusters, args.trade_off, args.prototype,
                     args.num_hidden_layers, args.augment_type)

        for epoch in range(args.epoch):
            rec_loss, joint_loss = self._train_epoch(epoch)
            dev_metrics = self._evaluate_full("dev")
            score = dev_metrics["NDCG@20"]
            if score > best_score:
                best_score = score
                best_epoch = epoch + 1
                best_dev = dev_metrics
                counter = 0
                self._save_model()
                mark = " *"
            else:
                counter += 1
                mark = ""
            logging.info(
                "Epoch {:<5} rec_loss={:.4f} joint_loss={:.4f}\t"
                "dev=(HIT@5:{:.4f},NDCG@5:{:.4f},HIT@20:{:.4f},NDCG@20:{:.4f}){}".format(
                    epoch + 1, rec_loss, joint_loss,
                    dev_metrics["HIT@5"], dev_metrics["NDCG@5"],
                    dev_metrics["HIT@20"], dev_metrics["NDCG@20"], mark))
            if args.early_stop > 0 and counter >= args.early_stop:
                logging.info("Early stop at %d based on dev result." % (epoch + 1))
                break

        self._load_model()
        logging.info("Best Iter(dev)={:>5}\t dev=(HIT@5:{:.4f},NDCG@5:{:.4f},"
                     "HIT@20:{:.4f},NDCG@20:{:.4f})".format(
                         best_epoch, best_dev["HIT@5"], best_dev["NDCG@5"],
                         best_dev["HIT@20"], best_dev["NDCG@20"]))
        test_metrics = self._evaluate_full("test")
        logging.info("Test After Training: (HIT@5:{:.4f},NDCG@5:{:.4f},"
                     "HIT@20:{:.4f},NDCG@20:{:.4f})".format(
                         test_metrics["HIT@5"], test_metrics["NDCG@5"],
                         test_metrics["HIT@20"], test_metrics["NDCG@20"]))
        self._final = {"dev": best_dev, "test": test_metrics}
