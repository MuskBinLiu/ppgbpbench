# Data and model access

Which files you need depends on whether you want to reproduce an analysis, train an example model, or repeat the original benchmark.

| Goal | Where to get the inputs |
| --- | --- |
| Recompute the cross-dataset correlations | The [model score CSV](../examples/rank_transfer/model_scores.csv) contains the 125 group-level errors used to compare the rankings. |
| Rebuild the two calibration tables | The [calibration estimates](../examples/matched_calibration/model_estimates.json) contain full-precision group estimates and paired intervals across 13 models. |
| Try continual adaptation | The [synthetic generator](../examples/continual_adaptation/synthetic.py) creates the pulse windows and both blood pressure targets in memory. |
| Train the public VitalDB baseline | The [baseline guide](../examples/vitaldb_baseline/README.md) downloads waveforms from the provider into a local work directory and splits by patient. The [VitalDB dataset record](https://physionet.org/content/vitaldb/1.0.0/) gives the citation and access terms. |
| Repeat the original training or inference runs | Obtain recordings and checkpoints under the respective providers’ terms. The [implementation inventory](../prerequisites/implementation_snapshot_files.json) identifies the external source files used in the study. For access to longitudinal ring recordings under participant consent, contact the corresponding authors listed in the [published article](https://doi.org/10.3390/s26247848). |

## Journal supplement

Dataset S1 is the code and protocol package archived with the paper. The ZIP includes analysis scripts, configuration templates, and validation records. The four runnable examples listed in the [reproduction guide](reproduction.md) are maintained in this repository. Individual waveforms, participant-level blood pressure labels and predictions, and trained study checkpoints are outside the public package. [Download Dataset S1 from MDPI](https://www.mdpi.com/article/10.3390/s26247848/s1)
