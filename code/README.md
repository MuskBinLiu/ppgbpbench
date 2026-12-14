# Find the code behind a paper result

In this repository, **source** means the VitalDB dataset used to train the starting models. **Calibration** fits a personal model on a fixed number of initial recorded dates. **Continual adaptation** updates it again as new dates arrive. Names such as `source_v3` and `methods_004` identify the implementations used by the study scripts and configurations. Choose a directory by the analysis you want to understand. [Published paper](https://doi.org/10.3390/s26247848) · [中文目录导读](../docs/code-guide.zh-CN.md)

The first script in each row is a **reading entry point**. Training and audits of original runs require the corresponding recordings, checkpoints, or saved outputs. For a first run using public inputs, start with the [four examples](#four-examples-you-can-run).

## Source evaluation and model efficiency

| Directory | Where it fits in the paper | Start reading here |
| --- | --- | --- |
| [source_v3](source_v3/) | RQ1, Appendix E, Tables A13–A14. Four architectures were retrained with three optimization seeds on the same patient-grouped VitalDB split. | [identity.py](source_v3/identity.py) groups surgical cases by patient. Then [run_seed_job.py](source_v3/run_seed_job.py) separates training and checkpoint selection from test scoring. |
| [source_statistics_v3](source_statistics_v3/) | RQ1, Tables A13–A14. Summarizes the 12 fits from that four-model replay and compares errors with a training-mean predictor. | [analyze_source12_v3.py](source_statistics_v3/analyze_source12_v3.py) reads the saved predictions and computes patient-weighted results. |
| [historical_source_patient](historical_source_patient/) | RQ1–RQ2, Table A12 and Tables A27–A28. Reanalyses the original 25-model **case split** with patients weighted equally. Compares the full test cohort with patients absent from training and validation. | [prepare_identity_subset.py](historical_source_patient/prepare_identity_subset.py) defines the two cohorts. [analyze_historical_source_patient.py](historical_source_patient/analyze_historical_source_patient.py) uses archived per-case score summaries to compute patient-weighted errors and ranking sensitivity. |
| [latency](latency/) | §4.5, Tables 4 and A7. Compares model size and batch-one inference time under a shared timing protocol. | [run_unified_latency.py](latency/run_unified_latency.py) shows model loading, warm-up and synchronized GPU timing. |

For RQ2, the public [rank-transfer script](../examples/rank_transfer/reproduce.py) takes the model scores reported in Table 9 and recomputes the four Spearman correlations and intervals in Table 7. It resamples **models** to compare their rankings across datasets. The source replay above resamples **patients** to quantify uncertainty in prediction errors.

## Personal calibration and matched comparisons

| Directory | Where it fits in the paper | Start reading here |
| --- | --- | --- |
| [core](core/) | RQ3–RQ4, §§3.4–3.5. Defines which windows enter each fit and evaluation, and implements the full fine-tuning protocols. | [canonical_manifest.py](core/canonical_manifest.py) builds the window membership. Follow [run_calibration_ft.py](core/run_calibration_ft.py) for fixed budgets or [run_ft_prepost.py](core/run_ft_prepost.py) for sequential updates. |
| [model_factory_13](model_factory_13/) | RQ3, §4.3 and Appendix H. Connects the 13 calibration model names to their external implementations and constructor settings. | [revision_model_factory_v2.py](model_factory_13/revision_model_factory_v2.py) maps model keys to constructors and builds the requested architecture. |
| [calibration_statistics](calibration_statistics/) | RQ3, Tables A9 and A22. Audits and summarizes the original matched ResNet replay on the remaining dates and on a fixed test set. | [analyze_calibration_full.py](calibration_statistics/analyze_calibration_full.py) checks saved predictions and computes paired participant-bootstrap estimates. |
| [calibration_statistics_all13](calibration_statistics_all13/) | RQ3, the full 13-model comparison. This historical analyzer expects every job in the original training queue to have completed. | [analyze_all13.py](calibration_statistics_all13/analyze_all13.py) shows how the queue is checked before any results are reported. For the published tables, use **complete** below. |
| [calibration_statistics_partial](calibration_statistics_partial/) | RQ3, statistical calculation behind the matched comparisons. Computes one model’s estimates and paired intervals from previously audited participant metrics. | [aggregate.py](calibration_statistics_partial/aggregate.py) implements participant resampling. [test_aggregate.py](calibration_statistics_partial/test_aggregate.py) gives a hand-calculated example. |
| [calibration_statistics_complete](calibration_statistics_complete/) | RQ3, Tables A9, A22 (upper panel) and A24. Assembles the final two analysis CSVs from all 13 models’ group summaries. | [merge_tables.py](calibration_statistics_complete/merge_tables.py) combines the estimates. The [public example](../examples/matched_calibration/README.md) supplies the inputs and expected checksums. |

## Choosing and evaluating personal update methods

| Directory | Where it fits in the paper | Start reading here |
| --- | --- | --- |
| [adaptation](adaptation/) | RQ3–RQ4, Appendix G, Tables A19 and A21. Defines the settings explored with 18 development participants, including the batch-normalization control. | [campaign_tools.py](adaptation/campaign_tools.py) constructs candidate grids and selects configurations from audited runs. |
| [adaptation/methods_004](adaptation/methods_004/) | §3.2.3 and Appendices G and I. Implements full fine-tuning, EWC, LwF and LoRA for calibration and continual updating, plus a head-only control. | [methods.py](adaptation/methods_004/methods.py) defines trainable parameters and loss terms. [run_adaptation.py](adaptation/methods_004/run_adaptation.py) applies them to a fitting schedule. |
| [adaptation/utils](adaptation/utils/) | Shared inputs for the RQ3 and RQ4 adaptation runs. Loads recorded windows in their declared order and validates their identities. | [manifest_data.py](adaptation/utils/manifest_data.py) connects rows in the window manifest to the arrays supplied to the model. |
| [e68_aggregate](e68_aggregate/) | Appendix I, Tables A25–A26. Summarizes the four methods on the 68 participants held out of setting selection. | [e68_aggregate.py](e68_aggregate/e68_aggregate.py) pairs methods within participants and keeps their dates together during bootstrap resampling. |
| [adaptation_loss_ratios](adaptation_loss_ratios/) | Appendices G and I, Tables A20 and A26. Measures the contribution of the EWC or LwF penalty relative to task loss during a fit. | [loss_ratios.py](adaptation_loss_ratios/loss_ratios.py) checks the epoch accounting before calculating each fit’s ratio. |
| [ewc_history_audit](ewc_history_audit/) | §3.2.3 and Appendix A, historical EWC settings. Compares archived logs and summaries to see what can be established about the penalty coefficient actually applied. | [audit.py](ewc_history_audit/audit.py) separates the logged setting from the evidence available about the historical objective. |
| [prepared_time_group](prepared_time_group/) | RQ4, §4.4.1. Checks whether timestamps on held-out windows also occur among fitting windows. The timestamp is a proxy for a measurement session. | [audit.py](prepared_time_group/audit.py) counts overlaps against fitting history before and after each update. |
| [next_day_sensitivity_001](next_day_sensitivity_001/) | RQ4, §4.4.1. Recomputes pre-update error from saved fine-tuning predictions on dates exactly one calendar day after the preceding recorded date. | Read [analyze_next_day.py](next_day_sensitivity_001/analyze_next_day.py) for the date filter and the two mean-pressure comparators. Executing or importing it reads the original study run tree and writes a results directory. |

## Shared configuration

The [portable](portable/) directory supports configuration across experiments. Start with [configure_paths.py](portable/configure_paths.py) to see how data, checkpoint and output locations are substituted into numerical JSON templates. Its `--self-test` runs without data.

## Four examples you can run

| Goal | First script | What it uses |
| --- | --- | --- |
| Rebuild two calibration tables | [test_tables.py](../examples/matched_calibration/test_tables.py) builds both tables and checks their hashes. | Included model-level summaries and the Python standard library |
| Recompute four cross-dataset correlations | [reproduce.py](../examples/rank_transfer/reproduce.py) reads model scores and estimates ranking agreement. | Included group scores, NumPy and SciPy |
| Train a small VitalDB baseline | [prepare.py](../examples/vitaldb_baseline/prepare.py) prepares the public waveforms, then [train.py](../examples/vitaldb_baseline/train.py) splits by patient, fits and evaluates the model. | Public VitalDB download to a separate local directory |
| Follow a model across update dates | [run.py](../examples/continual_adaptation/run.py) applies all four methods and evaluates the same held-out windows before, after and at final retest. | Synthetic pulses generated in memory, NumPy and CPU PyTorch |

Installation commands and expected outputs are in the [reproduction guide](../docs/reproduction.md).

## Where to find configurations and checks

- [templates](../templates/) contains example configurations. Its [source_v3 subdirectory](../templates/source_v3/) holds one configuration per architecture and seed for the patient-grouped rerun.
- [prerequisites](../prerequisites/) identifies external inputs. Start with the [implementation inventory](../prerequisites/implementation_snapshot_files.json) to see which model files the study used. [provenance](../provenance/files.json) records the origins of archived files.
- [tools](../tools/) contains repository checks. Start with [verify_candidate.py](../tools/verify_candidate.py) to verify the inventory, file hashes and Python syntax, or [run_clean_checks.py](../tools/run_clean_checks.py) to exercise protocol tests in a temporary checkout. The [validation record](../validation/clean_validation.json) reports checks on the archived package.
