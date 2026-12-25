"""Official-configuration ELCRec model for ReChorus.

This file mirrors ELCRec-author/src/models.py (SASRecModel) and src/modules.py
(LayerNorm / SelfAttention / Intermediate / Layer / Encoder) verbatim so that the
companion runner (helpers/ELCRecOfficialRunner.py) can execute the official training
objective, faiss-KMeans clustering initialisation and full-catalogue validation.
"""

import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.BaseModel import BaseModel


def gelu(x):
    return x * 0.5 * (1.0 + torch.erf(x / math.sqrt(2.0)))


def swish(x):
    return x * torch.sigmoid(x)


ACT2FN = {"gelu": gelu, "relu": F.relu, "swish": swish}


class LayerNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-12):
        super(LayerNorm, self).__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.bias = nn.Parameter(torch.zeros(hidden_size))
        self.variance_epsilon = eps

    def forward(self, x):
        u = x.mean(-1, keepdim=True)
        s = (x - u).pow(2).mean(-1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.variance_epsilon)
        return self.weight * x + self.bias


class SelfAttention(nn.Module):
    def __init__(self, args):
        super(SelfAttention, self).__init__()
        if args.hidden_size % args.num_attention_heads != 0:
            raise ValueError(
                "The hidden size (%d) is not a multiple of the number of attention "
                "heads (%d)" % (args.hidden_size, args.num_attention_heads)
            )
        self.num_attention_heads = args.num_attention_heads
        self.attention_head_size = int(args.hidden_size / args.num_attention_heads)
        self.all_head_size = self.num_attention_heads * self.attention_head_size

        self.query = nn.Linear(args.hidden_size, self.all_head_size)
        self.key = nn.Linear(args.hidden_size, self.all_head_size)
        self.value = nn.Linear(args.hidden_size, self.all_head_size)

        self.attn_dropout = nn.Dropout(args.attention_probs_dropout_prob)

        self.dense = nn.Linear(args.hidden_size, args.hidden_size)
        self.LayerNorm = LayerNorm(args.hidden_size, eps=1e-12)
        self.out_dropout = nn.Dropout(args.hidden_dropout_prob)

    def transpose_for_scores(self, x):
        new_x_shape = x.size()[:-1] + (self.num_attention_heads, self.attention_head_size)
        x = x.view(*new_x_shape)
        return x.permute(0, 2, 1, 3)

    def forward(self, input_tensor, attention_mask):
        mixed_query_layer = self.query(input_tensor)
        mixed_key_layer = self.key(input_tensor)
        mixed_value_layer = self.value(input_tensor)

        query_layer = self.transpose_for_scores(mixed_query_layer)
        key_layer = self.transpose_for_scores(mixed_key_layer)
        value_layer = self.transpose_for_scores(mixed_value_layer)

        attention_scores = torch.matmul(query_layer, key_layer.transpose(-1, -2))
        attention_scores = attention_scores / math.sqrt(self.attention_head_size)
        attention_scores = attention_scores + attention_mask

        attention_probs = nn.Softmax(dim=-1)(attention_scores)
        attention_probs = self.attn_dropout(attention_probs)
        context_layer = torch.matmul(attention_probs, value_layer)
        context_layer = context_layer.permute(0, 2, 1, 3).contiguous()
        new_context_layer_shape = context_layer.size()[:-2] + (self.all_head_size,)
        context_layer = context_layer.view(*new_context_layer_shape)
        hidden_states = self.dense(context_layer)
        hidden_states = self.out_dropout(hidden_states)
        hidden_states = self.LayerNorm(hidden_states + input_tensor)
        return hidden_states


class Intermediate(nn.Module):
    def __init__(self, args):
        super(Intermediate, self).__init__()
        self.dense_1 = nn.Linear(args.hidden_size, args.hidden_size * 4)
        if isinstance(args.hidden_act, str):
            self.intermediate_act_fn = ACT2FN[args.hidden_act]
        else:
            self.intermediate_act_fn = args.hidden_act

        self.dense_2 = nn.Linear(args.hidden_size * 4, args.hidden_size)
        self.LayerNorm = LayerNorm(args.hidden_size, eps=1e-12)
        self.dropout = nn.Dropout(args.hidden_dropout_prob)

    def forward(self, input_tensor):
        hidden_states = self.dense_1(input_tensor)
        hidden_states = self.intermediate_act_fn(hidden_states)
        hidden_states = self.dense_2(hidden_states)
        hidden_states = self.dropout(hidden_states)
        hidden_states = self.LayerNorm(hidden_states + input_tensor)
        return hidden_states


class Layer(nn.Module):
    def __init__(self, args):
        super(Layer, self).__init__()
        self.attention = SelfAttention(args)
        self.intermediate = Intermediate(args)

    def forward(self, hidden_states, attention_mask):
        attention_output = self.attention(hidden_states, attention_mask)
        intermediate_output = self.intermediate(attention_output)
        return intermediate_output


class Encoder(nn.Module):
    def __init__(self, args):
        super(Encoder, self).__init__()
        layer = Layer(args)
        self.layer = nn.ModuleList([copy.deepcopy(layer) for _ in range(args.num_hidden_layers)])

    def forward(self, hidden_states, attention_mask, output_all_encoded_layers=True):
        all_encoder_layers = []
        for layer_module in self.layer:
            hidden_states = layer_module(hidden_states, attention_mask)
            if output_all_encoded_layers:
                all_encoder_layers.append(hidden_states)
        if not output_all_encoded_layers:
            all_encoder_layers.append(hidden_states)
        return all_encoder_layers


class ELCRecOfficial(BaseModel):
    """SASRecModel from the official ELCRec repository, unchanged in architecture."""

    reader = 'SeqReader'
    runner = 'ELCRecOfficialRunner'
    extra_log_args = [
        'hidden_size', 'num_hidden_layers', 'num_attention_heads',
        'num_intent_clusters', 'temperature', 'trade_off', 'prototype',
    ]

    @staticmethod
    def parse_model_args(parser):
        # Official model arguments (ELCRec-author/src/main.py)
        parser.add_argument('--hidden_size', type=int, default=64,
                            help='hidden size of transformer model')
        parser.add_argument('--num_hidden_layers', type=int, default=2,
                            help='number of transformer layers')
        parser.add_argument('--num_attention_heads', type=int, default=2)
        parser.add_argument('--hidden_act', type=str, default='gelu')
        parser.add_argument('--attention_probs_dropout_prob', type=float, default=0.5)
        parser.add_argument('--hidden_dropout_prob', type=float, default=0.5)
        parser.add_argument('--initializer_range', type=float, default=0.02)
        parser.add_argument('--max_seq_length', type=int, default=50)

        # Official contrastive / clustering arguments
        parser.add_argument('--temperature', type=float, default=1.0)
        parser.add_argument('--n_views', type=int, default=2)
        parser.add_argument('--contrast_type', type=str, default='Hybrid')
        parser.add_argument('--num_intent_clusters', type=str, default='256')
        parser.add_argument('--seq_representation_type', type=str, default='mean')
        parser.add_argument('--seq_representation_instancecl_type', type=str,
                            default='concatenate')
        parser.add_argument('--warm_up_epoches', type=float, default=0)
        parser.add_argument('--de_noise', action='store_true')
        parser.add_argument('--augment_type', type=str, default='random')
        parser.add_argument('--tao', type=float, default=0.2)
        parser.add_argument('--gamma', type=float, default=0.7)
        parser.add_argument('--beta', type=float, default=0.2)
        parser.add_argument('--trade_off', type=float, default=1.0)
        parser.add_argument('--prototype', type=str, default='concat')
        parser.add_argument('--noise_ratio', type=float, default=0.0)
        parser.add_argument('--training_data_ratio', type=float, default=1.0)
        parser.add_argument('--cf_weight', type=float, default=0.1)
        parser.add_argument('--rec_weight', type=float, default=1.0)
        parser.add_argument('--intent_cf_weight', type=float, default=0.3)
        parser.add_argument('--weight_decay', type=float, default=0.0)
        parser.add_argument('--adam_beta1', type=float, default=0.9)
        parser.add_argument('--adam_beta2', type=float, default=0.999)
        return BaseModel.parse_model_args(parser)

    def __init__(self, args, corpus):
        nn.Module.__init__(self)
        self.args = args
        self.device = args.device
        self.model_path = args.model_path
        self.buffer = args.buffer
        self.optimizer = None
        self.check_list = list()

        self.item_size = corpus.n_items + 1  # official: max_item + 2
        self.mask_id = corpus.n_items        # official: max_item + 1
        self.hidden_size = args.hidden_size
        self.max_seq_length = args.max_seq_length

        self.item_embeddings = nn.Embedding(self.item_size, self.hidden_size, padding_idx=0)
        self.position_embeddings = nn.Embedding(self.max_seq_length, self.hidden_size)
        self.item_encoder = Encoder(args)
        self.LayerNorm = LayerNorm(self.hidden_size, eps=1e-12)
        self.dropout = nn.Dropout(args.hidden_dropout_prob)
        self.cluster_centers = nn.Parameter(
            torch.Tensor(int(str(args.num_intent_clusters).split(',')[0]), self.hidden_size))
        self.criterion = nn.BCELoss(reduction="none")
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            module.weight.data.normal_(mean=0.0, std=self.args.initializer_range)
        elif isinstance(module, LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)
        if isinstance(module, nn.Linear) and module.bias is not None:
            module.bias.data.zero_()

    def add_position_embedding(self, sequence):
        seq_length = sequence.size(1)
        position_ids = torch.arange(seq_length, dtype=torch.long, device=sequence.device)
        position_ids = position_ids.unsqueeze(0).expand_as(sequence)
        item_embeddings = self.item_embeddings(sequence)
        position_embeddings = self.position_embeddings(position_ids)
        sequence_emb = item_embeddings + position_embeddings
        sequence_emb = self.LayerNorm(sequence_emb)
        sequence_emb = self.dropout(sequence_emb)
        return sequence_emb

    def forward(self, input_ids):
        attention_mask = (input_ids > 0).long()
        extended_attention_mask = attention_mask.unsqueeze(1).unsqueeze(2)
        max_len = attention_mask.size(-1)
        attn_shape = (1, max_len, max_len)
        subsequent_mask = torch.triu(torch.ones(attn_shape, device=input_ids.device), diagonal=1)
        subsequent_mask = (subsequent_mask == 0).unsqueeze(1)
        subsequent_mask = subsequent_mask.long()

        extended_attention_mask = extended_attention_mask * subsequent_mask
        extended_attention_mask = extended_attention_mask.to(
            dtype=next(self.parameters()).dtype)
        extended_attention_mask = (1.0 - extended_attention_mask) * -10000.0

        sequence_emb = self.add_position_embedding(input_ids)
        item_encoded_layers = self.item_encoder(
            sequence_emb, extended_attention_mask, output_all_encoded_layers=True)
        return item_encoded_layers[-1]

    # --- minimal Dataset adapter so ReChorus main.py can construct data_dict ---
    class Dataset:
        def __init__(self, model, corpus, phase):
            self.model = model
            self.corpus = corpus
            self.phase = phase

        def __len__(self):
            return self.corpus.n_users - 1

        def prepare(self):
            pass
