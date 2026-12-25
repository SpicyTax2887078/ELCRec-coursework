"""Runner for SASRec / GRU4Rec baselines under the official ELCRec protocol.

Same data pipeline (official leave-two-out splits, left padding to max_seq_length),
same per-position BCE next-item objective with per-position random negatives, and the
same full-catalogue validation/test evaluation with history masking and official
HIT/NDCG@5,20 metrics / early stopping as ELCRecOfficialRunner. No augmentation,
clustering or contrastive branches are applied.
"""

import copy
import logging
import math
import os
import random

import numpy as np
import torch
from torch.optim import Adam
from torch.utils.data import DataLoader, Dataset, RandomSampler

from helpers.BaseRunner import BaseRunner
from helpers.ELCRecOfficialRunner import neg_sample, recall_at_k, ndcg_k


class BaselineDataset(Dataset):
    def __init__(self, args, user_seq, data_type="train"):
        self.args = args
        self.user_seq = user_seq
        self.data_type = data_type
        self.max_len = args.max_seq_length

    def __len__(self):
        return len(self.user_seq)

    def __getitem__(self, index):
        user_id = index
        items = self.user_seq[index]
        if self.data_type == "train":
            input_ids = items[:-3]
            target_pos = items[1:-2]
            answer = [0]
        elif self.data_type == "valid":
            input_ids = items[:-2]
            target_pos = items[1:-1]
            answer = [items[-2]]
        else:
            input_ids = items[:-1]
            target_pos = items[1:]
            answer = [items[-1]]

        copied_input_ids = copy.deepcopy(input_ids)
        target_neg = []
        seq_set = set(items)
        for _ in copied_input_ids:
            target_neg.append(neg_sample(seq_set, self.args.item_size))
        pad_len = self.max_len - len(copied_input_ids)
        copied_input_ids = ([0] * pad_len + copied_input_ids)[-self.max_len:]
        target_pos = ([0] * pad_len + target_pos)[-self.max_len:]
        target_neg = ([0] * pad_len + target_neg)[-self.max_len:]
        return (
            torch.tensor(user_id, dtype=torch.long),
            torch.tensor(copied_input_ids, dtype=torch.long),
            torch.tensor(target_pos, dtype=torch.long),
            torch.tensor(target_neg, dtype=torch.long),
            torch.tensor(answer, dtype=torch.long),
        )


class OfficialBaselineRunner(BaseRunner):
    def __init__(self, args):
        super(OfficialBaselineRunner, self).__init__(args)
        self.args = args
        self.model = None
        self.corpus = None
        self._setup_done = False
        self._final = {}

    def _setup(self, model, corpus):
        if self._setup_done and self.model is model:
            return
        self.device = getattr(self.args, 'device', None)
        if self.device is None:
            self.device = next(model.parameters()).device
        user_seq = []
        for u in range(1, corpus.n_users):
            user_seq.append([int(it) for it, _ in corpus.user_his[u]])
        self.user_seq = user_seq
        self.args.item_size = corpus.n_items + 1
        self.args.mask_id = corpus.n_items

        self.train_dataset = BaselineDataset(self.args, user_seq, "train")
        self.valid_dataset = BaselineDataset(self.args, user_seq, "valid")
        self.test_dataset = BaselineDataset(self.args, user_seq, "test")
        self.train_dataloader = DataLoader(
            self.train_dataset, sampler=RandomSampler(self.train_dataset),
            batch_size=self.args.batch_size, num_workers=0)
        eval_bs = getattr(self.args, 'eval_batch_size', self.args.batch_size) or self.args.batch_size
        self.eval_dataloader = DataLoader(
            self.valid_dataset, batch_size=eval_bs, shuffle=False, num_workers=0)
        self.test_dataloader = DataLoader(
            self.test_dataset, batch_size=eval_bs, shuffle=False, num_workers=0)
        self.model = model
        self.corpus = corpus
        self.optim = Adam(
            model.parameters(), lr=self.args.lr,
            betas=(getattr(self.args, 'adam_beta1', 0.9),
                   getattr(self.args, 'adam_beta2', 0.999)),
            weight_decay=getattr(self.args, 'weight_decay', 0.0))
        self._setup_done = True

    def _save_model(self):
        os.makedirs(os.path.dirname(self.model.model_path) or '.', exist_ok=True)
        torch.save({k: v.detach().cpu() for k, v in self.model.state_dict().items()},
                   self.model.model_path)

    def _load_model(self):
        sd = torch.load(self.model.model_path, map_location='cpu', weights_only=True)
        self.model.load_state_dict(sd)

    def cross_entropy(self, seq_out, pos_ids, neg_ids):
        pos_emb = self.model.item_embeddings(pos_ids)
        neg_emb = self.model.item_embeddings(neg_ids)
        pos = pos_emb.view(-1, pos_emb.size(2))
        neg = neg_emb.view(-1, neg_emb.size(2))
        seq_emb = seq_out.view(-1, seq_out.size(2))
        pos_logits = torch.sum(pos * seq_emb, -1)
        neg_logits = torch.sum(neg * seq_emb, -1)
        istarget = (pos_ids > 0).view(pos_ids.size(0) * pos_ids.size(1)).float()
        loss = torch.sum(
            -torch.log(torch.sigmoid(pos_logits) + 1e-24) * istarget
            - torch.log(1 - torch.sigmoid(neg_logits) + 1e-24) * istarget
        ) / torch.sum(istarget)
        return loss

    def _train_epoch(self, epoch):
        self.model.train()
        total_loss = 0.0
        n_batches = 0
        for user_ids, input_ids, target_pos, target_neg, answers in self.train_dataloader:
            user_ids = user_ids.to(self.device)
            input_ids = input_ids.to(self.device)
            target_pos = target_pos.to(self.device)
            target_neg = target_neg.to(self.device)
            seq_out = self.model(input_ids)
            loss = self.cross_entropy(seq_out, target_pos, target_neg)
            self.optim.zero_grad()
            loss.backward()
            self.optim.step()
            total_loss += loss.item()
            n_batches += 1
        return total_loss / max(n_batches, 1)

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
        return {"HIT@5": recall[0], "NDCG@5": ndcg[0],
                "HIT@20": recall[1], "NDCG@20": ndcg[1]}

    def print_res(self, dataset):
        self._setup(dataset.model, dataset.corpus)
        phase = dataset.phase
        if phase in self._final:
            metrics = self._final[phase]
        else:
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
        logging.info("Official baseline training: epochs=%d early_stop=%d",
                     args.epoch, args.early_stop)
        for epoch in range(args.epoch):
            loss = self._train_epoch(epoch)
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
                "Epoch {:<5} loss={:.4f}\tdev=(HIT@5:{:.4f},NDCG@5:{:.4f},"
                "HIT@20:{:.4f},NDCG@20:{:.4f}){}".format(
                    epoch + 1, loss, dev_metrics["HIT@5"], dev_metrics["NDCG@5"],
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
