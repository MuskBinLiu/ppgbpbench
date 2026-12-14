# Reproducing PPGBP-Bench

Two analyses from the paper can be reproduced from the group summaries in this repository. Two further examples run training and evaluation on CPU. Each guide below gives the dependencies, commands, and expected results. Run the commands from the repository root with Python 3.11.

To trace a published result into the implementation, use the [code directory guide](../code/README.md). It pairs each directory with its paper section or table and a first script to read. [中文目录导读](code-guide.zh-CN.md)

| Goal | Inputs | What the example produces |
| --- | --- | --- |
| [Recompute cross-dataset rankings](../examples/rank_transfer/README.md) | Included systolic blood pressure (SBP) errors for 25 models on five datasets | Four Spearman correlations between the VitalDB model ranking and each external ranking, with 95% intervals from resampling models |
| [Rebuild the matched calibration tables](../examples/matched_calibration/README.md) | Included full-precision model-level estimates and paired intervals | Two study analysis CSVs covering 78 remaining-date and 65 fixed-test comparisons. The example verifies both against archived checksums. |
| [Train a baseline on public VitalDB waveforms](../examples/vitaldb_baseline/README.md) | Pulse and arterial-pressure waveforms downloaded from VitalDB to a separate local directory | A ridge-regression model evaluated on held-out patients, with [aggregate results for the 36-patient example](../examples/vitaldb_baseline/summary.json). The paper’s 25-model benchmark used a different cohort and protocol. |
| [Trace four continual update methods](../examples/continual_adaptation/README.md) | Synthetic pulse windows and labels generated in memory | [Group errors by method and date](../examples/continual_adaptation/group_results.txt) before each update, immediately after it, and when revisiting the same windows with the final model |

## How to interpret the reproductions

**Ranking.** Each observation in a correlation is a model implementation. The bootstrap draws a model’s source and target scores together. The intervals quantify variation across the sampled implementations. Generating the input scores from waveforms would require the original predictions and reference measurements.

**Calibration.** Fine-tuning, a personal-mean predictor, and a frozen VitalDB model are compared on matched test windows. In the remaining-date analysis, eligibility changes with the calibration budget. In the fixed-test analysis, all five budgets use the same 45 participants and 26,224 windows from recorded date 22 onward. The table builder uses the supplied intervals. Re-estimating those intervals requires paired errors for individual participants. [Bootstrap estimator](../code/calibration_statistics_partial/) · [Calibration analysis and fit provenance](../code/calibration_statistics_complete/README.md)

**Continual adaptation.** The synthetic example uses one shared source model and two dates of fitting history. The paper evaluates ResNet under two initializations with up to seven dates of fitting history. One initialization uses VitalDB weights and the other uses offline domain adaptation with access to target inputs and target labels for model selection. In the example, the earlier-date comparison excludes each person’s last update date. The study’s final-phase summary includes that date and reports both participant-equal and participant-date-equal estimates. Recomputing the study estimates requires the audited per-date metrics. [Four update methods](../code/adaptation/methods_004/) · [Study aggregation](../code/e68_aggregate/)

## From the examples to the study runs

The original training and inference runs require the corresponding recordings, model implementations, weights, configurations, and split manifests. The implementation inventory identifies the external source files by path and hash. Access to longitudinal ring recordings is subject to participant consent. [Implementation inventory](../prerequisites/implementation_snapshot_files.json) · [Configuration templates](../templates/) · [Data and model access](data-access.md)

For calibration, the original analysis used 354 fits per model. The fixed-test comparison reuses those fits. The published analysis includes 276 recovered FEDformer fits and 78 subsequently completed fits. For a fresh run of the original queue, the queue-based analyzer expects every fit to finish. [Table builder](../code/calibration_statistics_complete/merge_tables.py) · [Queue-based analyzer](../code/calibration_statistics_all13/)

For continual adaptation, method selection used 18 development participants. The sensitivity analyses examine how large the training penalties were, whether timestamps suggest shared measurement sessions, which EWC settings can be identified from the historical logs, and what happens on consecutive dates. The consecutive-date script requires the study’s organized run outputs and writes its results alongside the script. [Loss ratios](../code/adaptation_loss_ratios/) · [Timestamp groups](../code/prepared_time_group/) · [EWC history](../code/ewc_history_audit/) · [Consecutive dates](../code/next_day_sensitivity_001/)

## Verify a checkout

The following two checks run offline with the Python standard library.

```sh
python tools/verify_candidate.py
python examples/matched_calibration/test_tables.py -v
```

The first command checks the file inventory, hashes, and Python syntax. Keep virtual environments and generated data outside the checkout for this check. The second rebuilds both calibration CSVs in a temporary directory and compares their hashes with the archived tables. The four example guides list their own tests. [Protocol coverage](../protocol_status.json) · [Historical validation record](../validation/clean_validation.json)

To exercise the protocol tests and command-line checks on a temporary checkout, run `python tools/run_clean_checks.py` in an environment with NumPy, SciPy, pandas and PyYAML. Installing CPU PyTorch enables the optional optimization tests. For a small worked example of participant weighting, see the [two-participant test](../code/e68_aggregate/test_e68_aggregate.py).

For an introduction to array shapes, weighting and paired resampling, see the [Chinese code walkthrough](code-guide.zh-CN.md). To replay an archived run byte-for-byte, use the file versions recorded in its manifest. [Public code before the explanatory annotations](https://github.com/MuskBinLiu/ppgbpbench/tree/8f8b61dec5af4ec595d41276e36a63af14b48b23/code)

### What the two skipped tests check

With CPU PyTorch installed, a public checkout skips two checks that need original study inputs. All four public examples above run independently of these checks.

| Study result | What the public tests exercise | What requires the original input |
| --- | --- | --- |
| Four-model, three-seed VitalDB retraining, Tables A13–A14 | Generated case IDs include repeat operations for the same fictional patient. The tests build and reread the split files, check every case against its expected patient and partition, and reject a changed mapping or a patient crossing partitions. | Given the original identity files, the optional test checks that 3,318 cases cover 3,203 patients, that the train/validation/test patient counts are 2,242/320/641, and that no patient spans two partitions. Verifying the actual patient membership requires the original files. Recomputing the published errors also requires the corresponding predictions and references. [Identity tests](../code/source_v3/test_v3.py) |
| Synchronized inference timing, Table 4 and Appendix Table A7 | A stand-in registry receives all 24 shared model configurations, including the iTransformer alias. A separate fixture exercises the Ring-BP construction path. Other tests check that modified snapshot files are rejected and that timing statistics are calculated correctly on supplied durations. | The optional check compares the external registry source file with its published hash and checks the 24 registration names. Measuring the original models also requires the matching implementations, checkpoints and GPU timing setup. The synthetic tests produce no latency measurements. [Timing tests](../code/latency/test_latency.py) |

With NumPy installed, run these two modules from the repository root.

```sh
python -m unittest discover -s code/source_v3 -p test_v3.py -v
python -m unittest discover -s code/latency -p test_latency.py -v
```
