# PPGBP-Bench: evaluation protocols and analysis tools

PPGBP-Bench evaluation protocols and analysis tools supporting Sensors manuscript sensors-4735669. This package is not a turnkey reproduction of all 25 model implementations.

## Scope

The package includes protocol construction, matched ResNet personalization evaluation and analysis, patient-level historical analyses, 25-model timing tools, selected adaptation tools, and tests. Code for the consecutive-prepared-date sensitivity analysis is included under `code/next_day_sensitivity_001/`. The manuscript reports matched full fine-tuning, personal-mean and frozen-source comparisons for all 13 VitalDB-initialized models. The remaining-date analysis contains 78 model–budget comparisons. The fixed-test sensitivity analysis contains 65 comparisons on the same 45 participants and 26,224 test windows at every budget. The 13 models contributed 354 fits each across eligible budgets. The fixed-test comparisons reuse fitted models.

The completed analysis combines the separately audited original ResNet replay with twelve additional implementations. For FEDformer, 276 audited fits were recovered and 78 were newly completed. The original interrupted run retained its status. See [completed calibration analysis](code/calibration_statistics_complete/README.md) for the portable FEDformer checks and final table builder. The [bootstrap core](code/calibration_statistics_partial/) calculates equal-participant means and paired bootstrap intervals from previously audited metrics. The earlier `code/calibration_statistics_all13/` analyzer assumes that every additional model finished through the original queue. It cannot consume the recovered FEDformer evidence.

The scripts in `code/prepared_time_group/` and `code/ewc_history_audit/` support the timestamp-group sensitivity check and historical EWC log audit. Timestamp groups are proxies, not verified measurement sessions or cuff events. Restricted inputs are not included, and the coefficient used in the historical EWC runs cannot be established from the available logs.

The [held-out E68 aggregation code](code/e68_aggregate/) provides paired participant-bootstrap estimates from independently audited inputs. Its availability does not itself establish a completed or independently reproduced evaluation. The [adaptation loss-ratio analysis](code/adaptation_loss_ratios/) calculates each fit's coefficient-weighted penalty relative to its task loss and summarizes the ratios separately by method and fit stage for Reviewer 1, Comment 6.

The historical ResNet calibration replay and the 18-participant adaptation development selection were completed. The 13-model calibration results concern full fine-tuning from VitalDB weights. Historical DANN used offline target inputs and target-label selection. The separate held-out evaluation of four ResNet adaptation methods is outside this calibration analysis. See `protocol_status.json` for the scope of the reported results.

## Inputs and access

This package does not include clinical waveforms, participant or case identities, reference labels, individual predictions, model checkpoints, private keys or credentials. Dataset and checkpoint access must be obtained separately from the relevant custodians. The 191-file implementation snapshot needed for the full historical workflow is also excluded; its path-and-hash inventory is in `prerequisites/implementation_snapshot_files.json`. Its original licenses and notices, and authorization to obtain it, must be established independently. The inventory alone does not supply the implementations or prove redistribution rights. See `NOTICE`.

Execution of historical analyses requires the exact authorized inputs, configuration, manifest and original audit receipts, as well as the corresponding external model code, dependencies and checkpoints. SHA-pinned production checks deliberately reject substitutes. The included sanitized example configurations are illustrative and do not reproduce exact byte-bound historical runs. The `next_day` script expects the protected `experiments/completed_runs/...` tree relative to the package root and writes a `results` directory beside itself. Run a copy in an authorized scratch area. Reconstructing the final calibration tables from audited aggregate estimates requires no raw waveforms or checkpoints.

## Checks

With Python, NumPy, pandas and PyYAML installed, `python tools/run_clean_checks.py` exercises the protocol, statistics and recovery implementations on synthetic inputs. It also runs the adaptation loss-ratio unit tests and command-line help checks. Install CPU PyTorch to exercise the optional CPU optimization tests. Run `python code/adaptation_loss_ratios/loss_ratios.py --help` for the expected inputs to the method- and stage-level summary. The [calibration provenance](code/calibration_statistics_complete/README.md) records the independent comparison against the tables used in the manuscript. Run `python tools/verify_candidate.py` to verify the current package inventory and Python syntax. The earlier `validation/clean_validation.json` is retained as historical evidence and does not certify this update.

## License and reproducibility limitations

The MIT license covers original code and documentation that the PPGBP-Bench contributors have the right to license. Third-party code, packages, data and model artifacts have their own terms; see `NOTICE`. Repository: https://github.com/MuskBinLiu/ppgbpbench.
