# Reproducing the analyses

Two analyses run directly on the included group summaries. The [rank-transfer example](../examples/rank_transfer/README.md) recomputes four correlations and their intervals from model-level SBP errors. The [matched-calibration example](../examples/matched_calibration/README.md) rebuilds the two 13-model tables from estimates and paired intervals. Going further upstream to generate the original predictions requires the corresponding recordings, implementations, and model weights. See the [project overview](../README.md) for the four evaluation tasks.

## Initial calibration

The [matched calibration analysis](../code/calibration_statistics_complete/README.md) compares full fine-tuning, a personal-mean baseline, and frozen source weights for 13 VitalDB-initialized models. The remaining-date protocol comprises 78 model–budget comparisons across six budgets. The fixed-test protocol uses 45 participants and the same 26,224 test windows across five budgets (65 comparisons). Each model contributed 354 fits. The fixed-test comparisons reuse the fitted models.

Use the [participant-bootstrap estimator](../code/calibration_statistics_partial/) for estimates and paired intervals from audited participant-level metrics. Use the [table builder](../code/calibration_statistics_complete/merge_tables.py) to combine the separately audited ResNet replay with the twelve other implementations. Its detailed guide documents how 276 recovered FEDformer fits and 78 additional fits enter the analysis. The earlier [queue-based analyzer](../code/calibration_statistics_all13/) expects all fits to finish in the original queue.

## Repeated updates and sensitivity analyses

The historical ResNet calibration replay and the adaptation development selection on 18 participants were completed. Historical DANN initialization used offline access to target inputs and target-label selection. The [held-out aggregation code](../code/e68_aggregate/) estimates paired differences from independently audited four-method ResNet adaptation inputs. Running the aggregator on synthetic data checks the calculation. Reproducing the evaluation also requires the original inputs and fits.

The [loss-ratio analysis](../code/adaptation_loss_ratios/) summarizes each fit's coefficient-weighted penalty relative to its task loss. The [prepared timestamp analysis](../code/prepared_time_group/) uses timestamp groups as proxies for measurement sessions. The [EWC history audit](../code/ewc_history_audit/) records the limits of identifying the historical EWC coefficient from the available logs. The [consecutive-date sensitivity analysis](../code/next_day_sensitivity_001/) expects a protected `experiments/completed_runs/` tree relative to the package root and writes a results directory next to its script. Run a copy in an authorized scratch area.

## Inputs and checks

For a worked introduction to the array dimensions, weighting schemes and paired resampling, see the [Chinese code walkthrough](code-guide.zh-CN.md). Archived run manifests identify exact script and input bytes. For a replay that checks those historical files, use the versions recorded by that run. The [public code before the explanatory annotations](https://github.com/MuskBinLiu/ppgbpbench/tree/8f8b61dec5af4ec595d41276e36a63af14b48b23/code) is available for comparison.

Historical execution requires authorized inputs, configurations, manifests, and model implementations at the recorded versions. The [implementation inventory](../prerequisites/implementation_snapshot_files.json) identifies 191 external files by path and hash. These files and their checkpoints must be obtained under their original terms. The [templates](../templates/) illustrate configuration and path conventions. The final matched-calibration tables can be assembled from audited aggregate estimates without raw waveforms or checkpoints.

From a clean checkout, run `python tools/verify_candidate.py` to verify the release inventory, file hashes, and Python syntax. Keep virtual environments and generated analysis files outside the checkout when running that integrity check. [Protocol status](../protocol_status.json) records coverage, and [the validation record](../validation/clean_validation.json) describes the package version on which those checks were run.
