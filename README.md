# PPGBP-Bench

**Rethinking Evaluation for Cuffless Blood Pressure Estimation—Architecture, Generalization, and Personalization**

Bin Liu · Jiarong Chen · Min Wang · Wenqi Shi · Siufung Sze · Cheng Chen · Guoxing Wang

Accepted for publication in *Sensors*.

[Benchmark](#benchmark) · [Quick start](#quick-start) · [Data and code](#data-and-code) · [中文代码导读](docs/code-guide.zh-CN.md) · [Citation](#citation)

How should we choose a model that estimates blood pressure from a photoplethysmogram (PPG)? PPGBP-Bench compares **25 model implementations** on VitalDB and four external datasets to see how model rankings change with the error metric and the population. In a separate longitudinal cohort of **86 ring wearers**, it asks how much personal data a model needs for calibration and what it retains as new measurements arrive.

This repository includes the model-level scores and calibration summaries needed to reproduce two paper results, along with evaluation protocols, analysis code, configuration templates, and synthetic tests.

## Benchmark

| Research question | Evaluation protocol |
| --- | --- |
| **Architecture** · How does model choice depend on the error metric? | Compare 25 implementations from eight architecture families on the same 193,531 VitalDB windows from 665 surgical test cases. Assess both error in each case's average pressure and errors on individual windows. |
| **Generalization** · Do source rankings transfer? | Apply the VitalDB-trained models to MIMIC-III, CAS-BP, Aurora-BP, and Ring-BP-Dynamic without fitting on the target dataset. Compare model rankings across datasets. |
| **Calibration scaling** · How much personal history helps? | Fit separately using each participant's first 1, 3, 7, 14, 21, or 30 recorded dates. Evaluate on later dates. A fixed-test analysis uses the same participants and test windows across five budgets. |
| **Continual adaptation** · What happens as new measurements arrive? | Start with three recorded dates, then update ResNet on subsequent dates. Measure error on held-out windows from the update date and test the final model on held-out windows from earlier dates to assess retention. |

On VitalDB, two ways of scoring systolic blood pressure (SBP) produced different model rankings. One scores how closely a model estimates each case's mean SBP. The other scores each window's absolute error before averaging within and then across cases. The correlation between the two rankings was **Spearman’s ρ = 0.20**. Even with the first metric held fixed, agreement with the VitalDB ranking varied across the four external datasets.

![Agreement between the VitalDB model ranking and each external ranking. Spearman correlations and 95% bootstrap intervals were 0.60 (0.32 to 0.79) for MIMIC-III, 0.30 (−0.15 to 0.66) for CAS-BP, −0.08 (−0.51 to 0.38) for Aurora-BP, and 0.42 (0.02 to 0.70) for Ring-BP-Dynamic.](docs/rank-transfer.png)

*Each point compares rankings of the same 25 models by absolute error in mean SBP, grouped by surgical case on VitalDB and by the supplied identifier on each external dataset. Intervals use 2,000 bootstrap resamples over models. Aurora-BP denotes its ambulatory oscillometric subset.*

The best-performing calibration method varied with the amount of personal history available. In continual adaptation, fine-tuning had the lowest observed same-date error among four update methods, both from VitalDB-pretrained weights and after offline adaptation of those weights to the target cohort. Training and test windows could share PPG samples or cuff labels, which limits what same-date error can tell us about future measurements.

## Quick start

Clone the repository and run the four CPU examples from its root with Python 3.11. The first two use the included group summaries. The third downloads public VitalDB waveforms to a separate local directory. The fourth generates synthetic pulses in memory.

```sh
git clone --config core.autocrlf=false https://github.com/MuskBinLiu/ppgbpbench.git
cd ppgbpbench
```

**1. Recompute the four cross-dataset rank correlations.** The [rank-transfer example](examples/rank_transfer/README.md) starts from 25 models’ SBP errors on five datasets. It prints Spearman’s ρ and a 95% interval for each external dataset.

```sh
python -m pip install numpy scipy
python examples/rank_transfer/reproduce.py
```

**2. Rebuild the two 13-model calibration tables.** The [matched-calibration example](examples/matched_calibration/README.md) uses only the Python standard library. Choose a new output directory. The two CSVs contain 78 model–budget comparisons on remaining dates and 65 on a fixed test set. The example lists the SHA-256 checksums of the manuscript analysis tables.

```sh
python code/calibration_statistics_complete/merge_tables.py --output ../ppgbp_calibration_tables examples/matched_calibration/model_estimates.json
```

**3. Train a small model from public VitalDB waveforms.** The [PPG-only baseline](examples/vitaldb_baseline/README.md) prepares paired PPG and arterial-pressure windows, splits by patient, fits a ridge regression on CPU, and compares it with a training-mean reference on held-out patients. The guide includes commands, the local run's results, and the distinction from the paper's architecture comparisons.

**4. Follow four continual update methods over time.** The [synthetic continual adaptation example](examples/continual_adaptation/README.md) applies fine-tuning, EWC, LwF, and LoRA to the same sequence. Follow one date to see how an update changes today's error, then revisit its held-out windows with the final model. With NumPy and CPU PyTorch installed, use the command below.

```sh
python examples/continual_adaptation/run.py --by-date
```

The [two-participant weighting test](code/e68_aggregate/test_e68_aggregate.py) also provides a hand-calculated example of the longitudinal error aggregation. Run the benchmark protocol tests and command-line checks with the additional dependencies below.

```sh
python -m pip install pandas PyYAML
python tools/run_clean_checks.py
```

CPU PyTorch enables the optional optimization tests. See the [reproduction guide](docs/reproduction.md) for the inputs needed to rerun study analyses.

## Data and code

| To work on… | Start here |
| --- | --- |
| Source evaluation and patient-level error | [Source protocols](code/source_v3/) and [patient-level analyses](code/historical_source_patient/) |
| Inference timing | [Latency measurements](code/latency/) |
| Personal calibration | [Calibration protocol](code/core/) and [matched comparisons across 13 models](code/calibration_statistics_complete/) |
| Repeated personal updates | [Runnable synthetic example](examples/continual_adaptation/README.md), [adaptation methods](code/adaptation/methods_004/) and [paired analysis of held-out results](code/e68_aggregate/) |

[VitalDB](https://vitaldb.net/) and the [MIMIC-III Waveform Database](https://physionet.org/content/mimic3wdb/1.0/) are distributed by their respective providers. Access to the other external cohorts follows the original providers' terms. Access to longitudinal ring recordings is subject to participant consent and can be discussed with the paper's corresponding authors. Model training and inference require separately obtained implementations, data, and checkpoints. The [implementation inventory](prerequisites/implementation_snapshot_files.json) records the external files used in the study.

## Citation

```bibtex
@article{liu2026ppgbpbench,
  title   = {{PPGBP-Bench}: Rethinking Evaluation for Cuffless Blood Pressure Estimation---Architecture, Generalization, and Personalization},
  author  = {Liu, Bin and Chen, Jiarong and Wang, Min and Shi, Wenqi and Sze, Siufung and Chen, Cheng and Wang, Guoxing},
  journal = {Sensors},
  year    = {2026},
  note    = {Accepted for publication}
}
```

## License

Contributor-owned code and documentation are available under the [MIT License](LICENSE). See [NOTICE](NOTICE) for third-party software, datasets, and model artifacts.
