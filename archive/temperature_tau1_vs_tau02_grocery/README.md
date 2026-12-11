# Archived: Grocery temperature comparison (superseded)

This directory keeps the full record of the earlier standalone temperature comparison on
Grocery, in which `temperature=0.2` was treated as a separate supplementary experiment
rather than as part of the formal configuration.

It is kept for traceability only. The current formal configuration selects the ELCRec
temperature per dataset on validation NDCG@20 and records it in `configs.py`; the live
selection record is `temperature_selection/`.

Contents:

* `temperature_comparison.csv` -- best validation and test metrics of the two runs
* `temperature_history.csv` -- per-epoch loss and validation metrics of the two runs

Provenance: Grocery_and_Gourmet_Food, ELCRec, seed 0, all settings identical between the
two runs except `--temperature` (1.0 vs 0.2). The `tau=1.0` row is the same run that is
still the Grocery ELCRec entry of the released `results.csv` before the temperature was
folded into the formal configuration; the `tau=0.2` row is the run later adopted as the
formal Grocery configuration.
