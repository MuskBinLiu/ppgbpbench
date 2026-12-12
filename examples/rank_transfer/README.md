# Do model rankings transfer across datasets?

This example recreates the four rank correlations and confidence intervals in the PPGBP-Bench project overview. It starts with the five errors reported for each of 25 model implementations. It runs on CPU and needs no waveform files, patient records, or model weights.

## Run

Run these commands from the repository root with Python 3.11. The archived estimates were verified with NumPy 1.26.4 and SciPy 1.17.1.

```sh
python -m pip install numpy scipy
python examples/rank_transfer/reproduce.py
python examples/rank_transfer/test_reproduce.py -v
```

| External dataset | Spearman’s ρ with VitalDB | 95% interval |
| --- | ---: | ---: |
| MIMIC-III | 0.60 | [0.32, 0.79] |
| CAS-BP | 0.30 | [−0.15, 0.66] |
| Aurora-BP | −0.08 | [−0.51, 0.38] |
| Ring-BP-Dynamic | 0.42 | [0.02, 0.70] |

## How to read the input

Each row of [model_scores.csv](model_scores.csv) is one model. The first two fields contain its key and display name. The remaining five fields are errors in systolic blood pressure (SBP), in mmHg. Lower is better. The underlying metric compares mean predicted and mean reference SBP within a surgical case on VitalDB, or within the supplied grouping identifier on an external dataset. The reported score averages the absolute differences across those groups. Aurora-BP uses the ambulatory oscillometric subset.

The file preserves the numerical precision and model order of the archived analysis. Its 125 model-level scores are sufficient to reproduce the ranking calculation. Recomputing the 125 input scores themselves requires the study predictions and references.

## How the calculation works

1. Rank the 25 errors separately on VitalDB and on each external dataset. Tied errors receive their average rank.
2. For each target, calculate the correlation between its ranks and the VitalDB ranks. The observations in each correlation are the 25 model implementations.
3. For the interval, sample 25 model rows with replacement and recompute the ranks. Sampling rows keeps each model’s source and target values together. Use the same 2,000 draws for every target, with NumPy’s default random generator seeded at 42. A draw with constant ranks has an undefined correlation and is omitted.
4. Report the 2.5th and 97.5th percentiles for each target. These pointwise intervals describe variation when resampling implementations. They do not quantify uncertainty over patients or measure tracking of an individual’s blood pressure.

[The implementation](reproduce.py) follows these steps. [The tests](test_reproduce.py) use a hand-calculable tie and compare the four estimates and eight interval endpoints against the archived full-precision values.
