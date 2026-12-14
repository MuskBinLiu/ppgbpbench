# Continual blood pressure adaptation on synthetic pulse windows

Does an update improve accuracy today? Does the updated model still work on earlier dates? This CPU example follows four fictional participants over time. It trains a shared source model, applies four update methods to the same data, and measures both outcomes for systolic (SBP) and diastolic (DBP) pressure.

## Run it

From the repository root, with Python 3.11 and an active virtual environment, install the versions used for the local CPU check. The CPU wheel command below is for Windows and Linux.

```sh
python -m pip install numpy==1.26.4
python -m pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cpu
python examples/continual_adaptation/run.py --seed 42
```

Add `--by-date` to see the number of people and the three pairs of group errors on each update date. After installation, the example runs offline. It generates the source and follow-up windows in memory and prints only group summaries. It requires no data files or checkpoints.

```sh
python examples/continual_adaptation/run.py --seed 42 --by-date
python -m unittest discover -s examples/continual_adaptation -p "test_*.py" -v
```

## Follow one update

1. **Start with a shared model.** Train a two-layer regressor on 128 synthetic source windows. Every method receives a fresh copy of those weights for each person. Each method first fits its copy on the first three dates. Two people have six dates and two have seven, so each contributes three or four later updates.
2. **Score today before updating (`Pre`).** On date 4, predict SBP and DBP on 16 held-out windows. The model has had access to fitting windows only through date 3.
3. **Update, then score today again (`Post`).** Fit on the 12 fitting windows from date 3 and the 12 from date 4. Repeat the predictions on the same 16 held-out windows from step 2. Continue chronologically, moving the two-date fitting window forward each time. Each date's fitting and held-out pulses are generated independently.
4. **Revisit earlier dates (`Final`).** After the person's last update, freeze the model and predict on each update date's original held-out windows again. Compare each earlier date with its own `Post` score. Each person's last date is excluded from both sides of the retention summary because the model is identical at its post-update and final evaluations.

The errors are mean absolute errors (MAEs) in mmHg. Average over windows within each person and date, then over dates within each person, then over people with equal weight. The first three dates serve only for fitting. In the optional date-by-date display, each row averages over the people observed on that date. For example, date 6 is the last date for two people but an earlier date for the other two.

## What each method updates

All methods use the same windows, minibatch order, L1 task loss, five epochs per personal fit, and a fresh AdamW optimizer per fit (learning rate 0.01, no weight decay). The fitting rule below applies both to the initial three-date fit and to later updates. Consequently the methods may already differ by the first `Pre` score. The settings are fixed for this demonstration.

| Method | What happens during fitting |
| --- | --- |
| Fine-tuning | Update all regressor parameters to minimize the task loss. |
| Elastic weight consolidation (EWC) | Update all parameters. After each fit, store the weights and their sensitivity on the fitting windows. Subsequent fits penalize moving away from these references, with coefficient 0.002. Sensitivity is estimated from squared gradients of batch-mean MSE, weighted by batch size. |
| Learning without forgetting (LwF) | At the start of each fit, freeze a copy of the current model as the teacher. Add a squared prediction penalty with coefficient 0.25 so the student stays close to the teacher on the fitting windows. |
| Low-rank adaptation (LoRA) | Freeze the base regressor and train rank-2 adapters on both linear layers (`alpha=2`). The adapters initially add zero to the source prediction and are carried forward between dates. |

## Read the two summaries

These are group results from the default run. Each cell gives **SBP / DBP in mmHg**. Differences are calculated before rounding. The [complete output for seed 42](group_results.txt) includes the pre-update, post-update and final errors for every method and update date, averaged over the fictional participants observed on that date.

| Method | Today, pre | Today, post | Earlier dates, original post | Same earlier dates, final | Earlier change (final − post) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fine-tuning | 1.09 / 0.85 | 0.60 / 0.63 | 0.59 / 0.60 | 1.07 / 0.81 | +0.48 / +0.21 |
| EWC | 1.09 / 0.85 | 0.60 / 0.63 | 0.59 / 0.61 | 1.06 / 0.80 | +0.47 / +0.19 |
| LwF | 1.26 / 0.94 | 0.74 / 0.63 | 0.70 / 0.59 | 0.78 / 0.70 | +0.08 / +0.11 |
| LoRA | 1.57 / 1.02 | 0.96 / 0.77 | 0.99 / 0.72 | 0.99 / 0.87 | 0.00 / +0.15 |

For fine-tuning, same-date SBP error fell by **0.49 mmHg** after updating (`Post − Pre`). On earlier dates, the final model's SBP error rose by **0.48 mmHg** relative to those dates' original post-update scores (`Final − Post`). The two changes answer different questions. The first uses all update dates and measures immediate benefit. The second uses only dates followed by another update and measures how their errors changed.

The paper studied ResNet with two starting conditions and up to seven dates of fitting history. This example uses a single synthetic source model and a two-date history so both comparisons can be traced on CPU. The paper's final-phase summary includes each person's last date. The error magnitudes and method ordering above apply only to this generated task. See the [reproduction guide](../../docs/reproduction.md) for the cohort analyses.

## Read the code

- [synthetic.py](synthetic.py) defines the pulse generator, the independent fitting and evaluation windows, and the regressor. Its four input features come from the waveform alone.
- [run.py](run.py) implements the timeline in `trajectory` and the paired group summaries in `summarize`. It calls the repository's [four update rules](../../code/adaptation/methods_004/methods.py).
- [test_example.py](test_example.py) checks the aggregation against hand-calculated errors. It also changes labels to test whether held-out labels or future training labels could have influenced earlier predictions.
