"""GRU4Rec baseline trained under the official ELCRec protocol (new file).

Architecture follows the ReChorus GRU4Rec (item embedding -> GRU -> linear projection),
but the training objective, data pipeline (left-padded sequences, per-position random
negatives) and full-catalogue validation/test evaluation mirror the official ELCRec
protocol via OfficialBaselineRunner.
"""

import torch
import torch.nn as nn

from models.BaseModel import BaseModel


class GRU4RecOfficial(BaseModel):
    reader = 'SeqReader'
    runner = 'OfficialBaselineRunner'
    extra_log_args = ['emb_size', 'hidden_size']

    @staticmethod
    def parse_model_args(parser):
        parser.add_argument('--emb_size', type=int, default=64)
        parser.add_argument('--hidden_size', type=int, default=64)
        parser.add_argument('--max_seq_length', type=int, default=50)
        parser.add_argument('--initializer_range', type=float, default=0.02)
        parser.add_argument('--adam_beta1', type=float, default=0.9)
        parser.add_argument('--adam_beta2', type=float, default=0.999)
        parser.add_argument('--weight_decay', type=float, default=0.0)
        return BaseModel.parse_model_args(parser)

    def __init__(self, args, corpus):
        nn.Module.__init__(self)
        self.args = args
        self.device = args.device
        self.model_path = args.model_path
        self.buffer = args.buffer
        self.optimizer = None
        self.check_list = list()
        self.item_size = corpus.n_items + 1
        self.mask_id = corpus.n_items
        self.emb_size = args.emb_size
        self.hidden_size = args.hidden_size
        self.max_seq_length = args.max_seq_length
        self.item_embeddings = nn.Embedding(self.item_size, self.emb_size, padding_idx=0)
        self.rnn = nn.GRU(input_size=self.emb_size, hidden_size=self.hidden_size,
                          batch_first=True)
        self.out = nn.Linear(self.hidden_size, self.emb_size)
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            module.weight.data.normal_(mean=0.0, std=self.args.initializer_range)
        if isinstance(module, nn.Linear) and module.bias is not None:
            module.bias.data.zero_()

    def forward(self, input_ids):
        """input_ids: [B, L] left-padded (zeros at front); returns [B, L, emb_size]
        left-aligned sequence outputs."""
        B, L = input_ids.shape
        lengths = (input_ids > 0).sum(dim=1)
        t = torch.arange(L, device=input_ids.device)[None, :]
        # left-padded -> right-padded valid tokens
        valid_right = t < lengths[:, None]
        gather_idx = (t + (L - lengths)[:, None]).clamp(max=L - 1)
        right_ids = torch.where(valid_right, input_ids.gather(1, gather_idx),
                                torch.zeros_like(input_ids))
        emb = self.item_embeddings(right_ids)
        packed = torch.nn.utils.rnn.pack_padded_sequence(
            emb, lengths.clamp(min=1).detach().cpu(), batch_first=True,
            enforce_sorted=False)
        out, _ = self.rnn(packed)
        out_right, _ = torch.nn.utils.rnn.pad_packed_sequence(
            out, batch_first=True, total_length=L)
        # right-padded -> left-aligned sequence outputs
        valid_left = t >= (L - lengths)[:, None]
        back_idx = (t - (L - lengths)[:, None]).clamp(min=0)
        out_left = torch.where(
            valid_left.unsqueeze(-1),
            out_right.gather(1, back_idx.unsqueeze(-1).expand(-1, -1, out_right.size(-1))),
            torch.zeros_like(out_right))
        return self.out(out_left)

    class Dataset:
        def __init__(self, model, corpus, phase):
            self.model = model
            self.corpus = corpus
            self.phase = phase

        def __len__(self):
            return self.corpus.n_users - 1

        def prepare(self):
            pass
