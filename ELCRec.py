"""ReChorus adaptation of ELCRec with causal SASRec and masked history pooling."""

import torch
import torch.nn.functional as F
from torch import nn

from models.sequential.SASRec import SASRec


class ELCRec(SASRec):
    extra_log_args = SASRec.extra_log_args + [
        'num_intents', 'cluster_weight', 'instance_weight', 'intent_weight'
    ]

    @staticmethod
    def parse_model_args(parser):
        parser.add_argument('--num_intents', type=int, default=64)
        parser.add_argument('--cluster_weight', type=float, default=0.1)
        parser.add_argument('--instance_weight', type=float, default=0.1)
        parser.add_argument('--intent_weight', type=float, default=0.1)
        parser.add_argument('--temperature', type=float, default=0.2)
        parser.add_argument('--mask_rate', type=float, default=0.2)
        return SASRec.parse_model_args(parser)

    def __init__(self, args, corpus):
        super().__init__(args, corpus)
        if args.num_intents < 2 or args.temperature <= 0 or not 0 <= args.mask_rate < 1:
            raise ValueError('Require at least two intents, positive temperature and 0 <= mask_rate < 1.')
        self.centers = nn.Parameter(torch.randn(args.num_intents, self.emb_size))
        self.mask_embedding = nn.Parameter(torch.zeros(self.emb_size))
        self.cluster_weight = args.cluster_weight
        self.instance_weight = args.instance_weight
        self.intent_weight = args.intent_weight
        self.temperature = args.temperature
        self.mask_rate = args.mask_rate

    def _encode(self, items, lengths, augment=False):
        positions = torch.arange(items.size(1), device=items.device)
        valid = positions[None, :] < lengths[:, None]
        embeddings = self.i_embeddings(items)
        if augment:
            mask = (torch.rand(items.shape, device=items.device) < self.mask_rate) & valid
            embeddings = torch.where(mask[..., None], self.mask_embedding, embeddings)
        reverse_positions = (lengths[:, None] - positions[None, :]) * valid
        hidden = embeddings + self.p_embeddings(reverse_positions)
        causal = (positions[:, None] >= positions[None, :])[None, None]
        for block in self.transformer_block:
            hidden = block(hidden, causal)
        return hidden, valid

    @staticmethod
    def _pool(hidden, valid):
        return (hidden * valid[..., None]).sum(1) / valid.sum(1, keepdim=True).clamp_min(1)

    def _classification(self, queries, keys):
        logits = F.normalize(queries, dim=-1) @ F.normalize(keys, dim=-1).T
        labels = torch.arange(queries.size(0), device=queries.device)
        return F.cross_entropy(logits / self.temperature, labels)

    def forward(self, feed_dict):
        items, lengths = feed_dict['history_items'], feed_dict['lengths']
        hidden, valid = self._encode(items, lengths)
        rows = torch.arange(items.size(0), device=items.device)
        last = hidden[rows, lengths - 1]
        candidates = self.i_embeddings(feed_dict['item_id'])
        out = {'prediction': (last[:, None, :] * candidates).sum(-1)}
        if self.training and (self.cluster_weight or self.instance_weight or self.intent_weight):
            centers = F.normalize(self.centers, dim=-1)
            pooled = F.normalize(self._pool(hidden, valid), dim=-1)
            sample_distances = 2 - 2 * (pooled @ centers.T)
            center_similarity = centers @ centers.T
            off_diagonal = ~torch.eye(len(centers), device=centers.device, dtype=torch.bool)
            separation = (2 - 2 * center_similarity[off_diagonal]).mean()
            auxiliary = self.cluster_weight * (sample_distances.mean() - separation)
            if self.instance_weight or self.intent_weight:
                first, _ = self._encode(items, lengths, augment=True)
                second, _ = self._encode(items, lengths, augment=True)
                if self.instance_weight:
                    first = self._with_prototypes(first, valid, centers)
                    second = self._with_prototypes(second, valid, centers)
                    instance_loss = (self._classification(first, second) +
                                     self._classification(second, first)) / 2
                    auxiliary = auxiliary + self.instance_weight * instance_loss
                if self.intent_weight:
                    labels = sample_distances.argmin(dim=-1)
                    views = [self._pool(view, valid) for view in self._intent_views(items, lengths)]
                    intent_loss = sum(F.cross_entropy(
                        F.normalize(view, dim=-1) @ centers.T / self.temperature, labels
                    ) for view in views) / len(views)
                    auxiliary = auxiliary + self.intent_weight * intent_loss
            out['auxiliary_loss'] = auxiliary
        return out

    def _with_prototypes(self, hidden, valid, centers):
        assignment = (F.normalize(hidden, dim=-1) @ centers.T).argmax(dim=-1)
        return self._pool(hidden + centers[assignment], valid)

    def _intent_views(self, items, lengths):
        return (self._encode(items, lengths, augment=True)[0] for _ in range(2))

    def loss(self, out_dict):
        return super().loss(out_dict) + out_dict.get('auxiliary_loss', 0)
