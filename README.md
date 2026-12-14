# PPGBP-Bench

**Rethinking Evaluation for Cuffless Blood Pressure Estimation—Architecture, Generalization, and Personalization**

Bin Liu · Jiarong Chen · Min Wang · Wenqi Shi · Siufung Sze · Cheng Chen · Guoxing Wang

*Sensors* **26**(24), 7848 · Published 11 December 2026 · [DOI 10.3390/s26247848](https://doi.org/10.3390/s26247848)

[Paper (PDF)](https://www.mdpi.com/1424-8220/26/24/7848/pdf) · [Dataset S1 (ZIP)](https://www.mdpi.com/article/10.3390/s26247848/s1) · [Quick start](#quick-start) · [Code directory guide](code/README.md) · [Reproduction guide](docs/reproduction.md) · [中文代码导读](docs/code-guide.zh-CN.md) · [Citation](#citation)

How should we choose a model that estimates blood pressure from a photoplethysmogram (PPG)? PPGBP-Bench compares **25 model implementations** on VitalDB and four external datasets to see how model rankings change with the error metric and the population. In a separate longitudinal cohort of **86 ring wearers**, it asks how much personal data a model needs for calibration and what it retains as new measurements arrive.

## Quick start

To reproduce a paper result with Python 3.11 and its standard library, rebuild the two 13-model calibration tables. The test writes the tables to a temporary directory and checks that both match the archived study CSVs byte for byte.

```sh
git clone --config core.autocrlf=false https://github.com/MuskBinLiu/ppgbpbench.git
cd ppgbpbench
python examples/matched_calibration/test_tables.py -v
```

| What would you like to run? | Input and output |
| --- | --- |
| [Rebuild the calibration tables](examples/matched_calibration/README.md) | Included group estimates and paired intervals → two CSVs covering 78 remaining-date and 65 fixed-test model–budget comparisons. |
| [Recompute cross-dataset rank correlations](examples/rank_transfer/README.md) | Included systolic blood pressure errors for 25 models on five datasets → four Spearman correlations and their 95% bootstrap intervals, plotted below. |
| [Train a baseline from public VitalDB waveforms](examples/vitaldb_baseline/README.md) | A fresh download from VitalDB → a small ridge-regression baseline with patients held out for testing. |
| [Compare four continual update methods on synthetic pulses](examples/continual_adaptation/README.md) | Generated follow-up data → same-date errors before and after each update, plus errors on earlier dates when the final model revisits them. |

The first two examples reproduce published analyses from aggregate inputs. The VitalDB and synthetic examples teach the training and evaluation protocols on smaller, separate datasets. For each example's dependencies, outputs, and the inputs needed to repeat the original training runs, see the [reproduction guide](docs/reproduction.md).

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

## Data and code

Looking for the implementation behind a result? The [code directory guide](code/README.md) maps each folder to the paper and links to the first script to read.

| To work on… | Start here |
| --- | --- |
| Source evaluation and patient-level error | [Source protocols](code/source_v3/) and [patient-level analyses](code/historical_source_patient/) |
| Inference timing | [Latency measurements](code/latency/) |
| Personal calibration | [Calibration protocol](code/core/) and [matched comparisons across 13 models](code/calibration_statistics_complete/) |
| Repeated personal updates | [Runnable synthetic example](examples/continual_adaptation/README.md), [adaptation methods](code/adaptation/methods_004/) and [paired analysis of held-out results](code/e68_aggregate/) |

Dataset S1 archives the code and protocols supplied with the article. This repository also provides runnable examples and model-level summaries. Access to the original recordings and checkpoints follows the terms of each provider. [Data and model access](docs/data-access.md) · [VitalDB](https://vitaldb.net/) · [MIMIC-III Waveform Database](https://physionet.org/content/mimic3wdb/1.0/)

## Citation

```bibtex
@article{liu2026ppgbpbench,
  title   = {{PPGBP-Bench}: Rethinking Evaluation for Cuffless Blood Pressure Estimation---Architecture, Generalization, and Personalization},
  author  = {Liu, Bin and Chen, Jiarong and Wang, Min and Shi, Wenqi and Sze, Siufung and Chen, Cheng and Wang, Guoxing},
  journal = {Sensors},
  year    = {2026},
  volume  = {26},
  number  = {24},
  pages   = {7848},
  doi     = {10.3390/s26247848}
}
```

## License

Contributor-owned code and documentation are available under the [MIT License](LICENSE). See [NOTICE](NOTICE) for third-party software, datasets, and model artifacts.
