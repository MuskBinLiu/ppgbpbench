# Reanalyse the original 25-model comparison by patient

Start with `eligible_patients` in [prepare_identity_subset.py](prepare_identity_subset.py). A VitalDB case is one operation, so multiple cases can belong to one patient. On the original case-based split, the analysis compares all 659 test patients with the subset of 630 who had no case in training or validation. [Tables A27–A28, pp. 72–75](https://www.mdpi.com/1424-8220/26/24/7848/pdf#page=72)

[patient_cluster_statistics.py](patient_cluster_statistics.py) shows how errors from windows and cases are combined by patient. [analyze_historical_source_patient.py](analyze_historical_source_patient.py) applies these calculations to archived sufficient statistics, compares errors with the training-mean predictor and evaluates sensitivity of the rankings. Repeating the analysis requires the original identity mapping and saved study outputs. [Table A12, pp. 61–62](https://www.mdpi.com/1424-8220/26/24/7848/pdf#page=61)

The separate [four-model retraining experiment](../source_v3/) makes a fresh patient-level split before fitting. To recompute the paper's model-level cross-dataset rank correlations from public aggregates, see the [rank-transfer example](../../examples/rank_transfer/README.md).
