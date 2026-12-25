"""SASRec baseline trained under the official ELCRec protocol (new file).

Same official Transformer backbone as ELCRecOfficial (dataset-specific layer counts,
left padding, causal self-attention), but without the auxiliary contrastive/clustering
branches. It is trained by OfficialBaselineRunner with the official per-position BCE
objective and selected on full-catalogue dev NDCG@20.
"""

from models.sequential.ELCRecOfficial import ELCRecOfficial


class SASRecOfficial(ELCRecOfficial):
    runner = 'OfficialBaselineRunner'
    extra_log_args = ['hidden_size', 'num_hidden_layers', 'num_attention_heads']
