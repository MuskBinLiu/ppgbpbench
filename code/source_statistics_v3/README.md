# Summarize the patient-grouped VitalDB retraining results

Start with `analyze` in [analyze_source12_v3.py](analyze_source12_v3.py). It reads the 12 sets of predictions from the [four-model retraining experiment](../source_v3/), checks that all fits scored the same windows, and computes patient-weighted errors. [Tables A13–A14, pp. 62–63](https://www.mdpi.com/1424-8220/26/24/7848/pdf#page=62)

In [v3_statistics_common.py](v3_statistics_common.py), `summarize_three_fits` averages each patient's errors across the three optimization seeds. The paired bootstrap resamples patients to compare a model with the training-mean predictor. The reported seed standard deviation describes variation across the three observed fits.

The study analysis runs on CPU with the completed scoring outputs and independent reference data from [export_v3_reference_cpu.py](export_v3_reference_cpu.py). [test_v3_statistics.py](test_v3_statistics.py) exercises the weighting and pairing on synthetic inputs.
