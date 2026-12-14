# Rebuild the two matched calibration tables

How does calibration error change as more personal history becomes available? This example rebuilds the two analysis CSVs underlying the paper’s comparison of full fine-tuning, a personal-mean baseline, and frozen VitalDB weights across 13 model implementations. It starts from full-precision group estimates and runs with the Python standard library.

## Run

From the repository root, run the following command. Choose a fresh output directory on each run.

```sh
python code/calibration_statistics_complete/merge_tables.py --output ../ppgbp_calibration_tables examples/matched_calibration/model_estimates.json
```

The [table builder](../../code/calibration_statistics_complete/merge_tables.py) writes three files to the output directory.

| File | How to read it |
| --- | --- |
| `remaining_dates.csv` | 78 model–budget rows. Each budget uses all eligible participants and their test windows after the first *k* recorded dates. The table gives errors for all three methods and a paired 95% interval for fine-tuning minus personal mean. |
| `fixed22plus_model_budgets.csv` | 65 model–budget rows. All five budgets use the same 45 participants and 26,224 test windows from recorded date 22 onward. The table gives point estimates and 95% intervals for each method and for the two contrasts with fine-tuning. |
| `comparison_counts.json` | Counts the directions of the comparisons, including how often the interval for fine-tuning minus personal mean includes zero. |

## Where the results appear in the paper

For the remaining-date analysis, Table A9 reports the six ResNet budgets and Table A24 reports the same six budgets for the other 12 models. Together they cover all 78 rows of `remaining_dates.csv`. [Table A9, p. 58](https://www.mdpi.com/1424-8220/26/24/7848/pdf#page=58) · [Table A24, pp. 69–71](https://www.mdpi.com/1424-8220/26/24/7848/pdf#page=69)

For the fixed-test analysis, the upper panel of Table A22 reports the five ResNet rows. The public CSV covers all 65 model–budget comparisons. Fine-tuning exceeds the personal mean’s estimated error by 0.03–1.19 mmHg, with the paired interval lying entirely above zero in 49 comparisons. The lower panel of Table A22 separately compares two budgets within each method. Recomputing it requires paired cross-budget estimates. [Table A22, p. 68](https://www.mdpi.com/1424-8220/26/24/7848/pdf#page=68)

## What goes into each row

[model_estimates.json](model_estimates.json) contains 198 aggregate cells per model, or 2,574 in total. Each cell identifies the model, test protocol, calibration budget `k`, and endpoint. The remaining-dates budgets are 1, 3, 7, 14, 21, and 30 recorded dates. The fixed-test budgets use the first five of these.

Each cell holds either a `method` or a paired `contrast`, plus the group counts (`n_participants` and `n_test_windows`), `estimate`, `ci_lower`, and `ci_upper`. The three endpoints are systolic error (`SBP`), diastolic error (`DBP`), and their mean (`Mean`), all in mmHg. Both output tables report `Mean`. The analysis averages SBP and DBP absolute errors within each participant, then gives each participant equal weight. A negative fine-tuning-minus-personal-mean value favors fine-tuning.

Each matched comparison uses the same participants, test windows, and reference labels across the three methods. The original analysis obtained pointwise percentile intervals from 2,000 participant-level bootstrap draws. The public input contains only group summaries. Recomputing the intervals from individual errors would require separate access to the paired participant-level inputs.

## Verify the output

The test below runs the table builder in a fresh temporary directory and checks both CSVs against the archived manuscript analysis files.

```sh
python examples/matched_calibration/test_tables.py -v
```

| File | Expected SHA-256 |
| --- | --- |
| `remaining_dates.csv` | `daed8cb9ce6fde73e420626a20299eae60e2d16aa5d875abf95ce95721152036` |
| `fixed22plus_model_budgets.csv` | `a435af531bd53e383a085a5664b7b948a3addedd007caebbf0c8f508341d6151` |

For further details on the pairing, cohort sizes, and integrity checks, see the [calibration analysis guide](../../code/calibration_statistics_complete/README.md).
