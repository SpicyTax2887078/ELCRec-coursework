"""Formal experiment configuration for the six main runs.

Each dataset gets one ELCRec temperature, picked on the validation NDCG@20 of a
single-variable run (everything else fixed, seed 0). The test metrics are never
used to choose it. Baselines (SASRec, GRU4Rec) have no temperature option.

The numbers below are the validation NDCG@20 values that motivated each choice;
they come from real runs, whose logs are archived outside this repository.
"""

# ELCRec contrastive temperature used by the formal results.csv rows.
ELCREC_TEMPERATURE = {
    'Grocery_and_Gourmet_Food': 0.2,
    'MovieLens_1M': 1.0,
}

# Validation NDCG@20 of the candidate temperatures, for traceability.
# Grocery: tau=1.0 -> 0.3587 (best epoch 5), tau=0.2 -> 0.3620 (best epoch 3).
# MovieLens_1M: tau=1.0 -> 0.6189 (best epoch 75), tau=0.2 -> 0.6100 (best epoch 163).
# The higher validation value decides; test metrics never enter the choice.
TEMPERATURE_SELECTION = {
    'Grocery_and_Gourmet_Food': {1.0: 0.3587, 0.2: 0.3620},
    'MovieLens_1M': {1.0: 0.6189, 0.2: 0.6100},
}

SELECTION_METRIC = 'validation NDCG@20'
SELECTION_SEED = 0


def temperature_for(dataset):
    """Return the ELCRec temperature recorded for a formal run on `dataset`."""
    if dataset not in ELCREC_TEMPERATURE:
        raise KeyError('no ELCRec temperature configured for %r' % dataset)
    return ELCREC_TEMPERATURE[dataset]
