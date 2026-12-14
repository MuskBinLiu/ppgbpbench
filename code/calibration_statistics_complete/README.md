# Matched calibration across 13 models

Start with [merge_tables.py](merge_tables.py). It checks the group estimates and writes the two RQ3 analysis CSVs (§4.3). The remaining-date rows appear in Tables A9 and A24. The fixed-test CSV includes the ResNet rows in the upper panel of Table A22. The [public example](../../examples/matched_calibration/README.md) supplies the input, commands and links to the published tables.

The manuscript reports a separate full fine-tuning fit for each eligible participant and initial calibration budget. All three predictors use the same test-window identities and reference labels within a comparison. The personal mean uses all window labels from the first *k* recorded dates, including the validation portion. Mean MAE in mmHg averages SBP and DBP absolute errors within each participant and gives participants equal weight. The paired percentile intervals use 2,000 participant-cluster resamples and are pointwise and unadjusted.

| Test protocol | Calibration dates | Participants at each budget | Model–budget comparisons |
|---|---|---|---:|
| Remaining dates | 1, 3, 7, 14, 21, 30 | 86, 86, 69, 52, 45, 16 | 78 |
| Fixed test from recorded date 22 | 1, 3, 7, 14, 21 | The same 45 people and 26,224 test windows | 65 |

## Rebuild the two tables

For the paper’s results, use the [included model-level summaries and reproduction command](../../examples/matched_calibration/README.md). The instructions below describe how to supply equivalent aggregates from another audited run of the same protocol.

The [bootstrap core](../calibration_statistics_partial/aggregate.py) produces 198 estimate and contrast cells per model, spanning both protocols, three methods, three method contrasts, and three endpoints (SBP, DBP, and Mean). It expects authorized, audited per-participant metrics and the associated canonical groups. The [table builder](merge_tables.py) accepts its JSON arrays, or JSON objects with an `estimates` array. For the original ResNet analysis it also accepts the `summary` and `paired_method_differences` arrays from the separately audited output. Supply all 13 models across one or more files.

```sh
python code/calibration_statistics_complete/merge_tables.py --output tables original_resnet.json additional_models.json
```

The filenames above illustrate the input roles. The builder checks the full matrix of 2,574 distinct cells, the expected participants and windows for each budget, equality of personal-mean estimates and intervals across models, arithmetic of the paired point estimates, and equality of fixed and remaining-date point estimates at *k* = 21. The two protocols have distinct bootstrap draw streams, so their interval endpoints at that budget may differ. It writes both CSVs and a JSON summary of point and interval directions in a new directory. With rounded inputs, checks can fail and interval classifications near zero can change. Use full-precision estimates and bounds.

In a check against the authorized study aggregates, this builder reproduced both CSVs used for the manuscript byte for byte:

| Aggregate file | SHA-256 |
|---|---|
| `remaining_dates.csv` | `daed8cb9ce6fde73e420626a20299eae60e2d16aa5d875abf95ce95721152036` |
| `fixed22plus_model_budgets.csv` | `a435af531bd53e383a085a5664b7b948a3addedd007caebbf0c8f508341d6151` |

The source study checked the protected manifest, model and fit identities, window labels, audit receipts, checkpoint and configuration bindings, and original ResNet equivalence before collecting aggregates. A complete grid of numerical estimates alone cannot demonstrate those checks. The portable table builder starts after that boundary. It does not train models or reconstruct the protected source runs.

## Recovered FEDformer fits

The initial FEDformer run stopped before completing its scheduled fits. Only complete, independently checked fits were retained. The recovered set contributed 276 fits and the remaining work contributed 78 new fits. Their disjoint union covers all 354 expected fits. The complete derivative retains the source records in their original order, with the derivative run identifier replacing the original run identifier. It leaves the interrupted run's status intact.

Run `python code/calibration_statistics_complete/verify_fedformer.py --help` for the input roles. Rechecking the derivation requires the original authorized records, complete derivative, canonical membership, audited ViT1D reference metrics and their independently obtained audit evidence. Supply each source output directory and audit in the order recorded by the derivation. The optional `--estimates NEW_JSON` writes the 198 anonymous FEDformer aggregate cells for the table builder. Synthetic tests exercise the checks on fictional fixtures. The protected scientific inputs and third-party FEDformer implementation are excluded from this package.

## Source provenance

The table assembly, CSV field order, point and interval comparisons, and direction counts are portable adaptations of the following author analysis sources. The checksums identify the source versions independently of file locations.

| Source | SHA-256 |
|---|---|
| `build_r12_replay_table.py` | `4c48ae95173a68c7ec064b98164ef49f307847d6d548f3ebcc363d0a05b2d67b` |
| `build_fixed_replay_table.py` | `07b6e0633e3ba79b759367c5e02773fbb146a48d3f7dcf07b27b5690bd8c3163` |
| `replay_reporting.py` | `eada7960e0a74ec8994c2ab08995d9ab6bd6c025e5b71c65284d4c0798fe8ded` |
| `salvage_fedformer.py` | `1aba01c769393f3789d99e6dc135f6f322b9c9016ec7f6d549da71864aac25c8` |
| `recover_queue.py` | `ca80131a69752527b1bed88ffd326143d36d8faaa81244899eb755d0a3f413ea` |
| `recovered_summary_checks.py` | `a4a42cddf872a553e2f947ce7166fe302a80d42636c9d4d8cd58d52864e7d295` |
| `summarize_fedformer_audited_server.py` | `cd909e94ec25777e46d0b1bdfaaf43b81ba93af47f38f33628c549357077a7b6` |

Original contributor code and documentation use the repository's [MIT license](../../LICENSE). Consult the [notices](../../NOTICE) for separately licensed materials.
