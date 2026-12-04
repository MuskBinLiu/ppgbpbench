# PPGBP-Bench: evaluation protocols and analysis tools

PPGBP-Bench evaluation protocols and analysis tools supporting Sensors manuscript sensors-4735669. This package is not a turnkey reproduction of all 25 model implementations.

## Scope

The package includes protocol construction, matched ResNet personalization evaluation and analysis, patient-level historical analyses, 25-model timing tools, selected adaptation tools, and tests. Code for the consecutive-prepared-date sensitivity analysis is included under `code/next_day_sensitivity_001/`. An additional 13-model calibration analysis is provided under `code/calibration_statistics_all13/`; its complete-data gates have not yet produced a 13-model result. The original checked candidate, provenance records and older validation receipt are retained; see `provenance/files.json` and `validation/clean_validation.json`. Those historical receipts apply to the earlier candidate, not automatically to this modified package.

The partial matched-calibration statistics core and synthetic tests are in `code/calibration_statistics_partial/`. The core performs participant-weighted summaries and paired bootstrap calculations on metrics already independently audited by the caller. It does not run or audit models, match or verify windows, or establish a complete 13-model analysis; its limitations and input requirements are described in that directory. The earlier all-13 analyzer does not handle the separately recovered FEDformer output and should not be treated as an implementation of the eventual complete analysis.

The scripts in `code/prepared_time_group/` and `code/ewc_history_audit/` support the timestamp-group sensitivity check and historical EWC log audit. Timestamp groups are proxies, not verified measurement sessions or cuff events. Restricted inputs are not included, and the coefficient used in the historical EWC runs cannot be established from the available logs.

The historical C86 ResNet calibration replay and D18 development selection were completed. The separate all-13 calibration synthesis requires complete audited outputs before any results can be reported. Historical DANN is an offline retrospective condition with target-input and target-label selection limitations; it should not be interpreted as a deployment-ready, target-label-free experiment. See `protocol_status.json` for a dated progress snapshot.

## Inputs and access

This package does not include clinical waveforms, participant or case identities, reference labels, individual predictions, model checkpoints, private keys or credentials. Dataset and checkpoint access must be obtained separately from the relevant custodians. The 191-file implementation snapshot needed for the full historical workflow is also excluded; its path-and-hash inventory is in `prerequisites/implementation_snapshot_files.json`. Its original licenses and notices, and authorization to obtain it, must be established independently. The inventory alone does not supply the implementations or prove redistribution rights. See `NOTICE`.

Execution of historical analyses requires the exact authorized inputs, configuration, manifest and original audit receipts, as well as the corresponding external model code, dependencies and checkpoints. SHA-pinned production checks deliberately reject substitutes. The included sanitized example configurations are illustrative and do not reproduce exact byte-bound historical runs. The `next_day` script expects the protected `experiments/completed_runs/...` tree relative to the package root and writes a `results` directory beside itself; run a copy in an authorized scratch area. The full-13 analyzer needs the audited completed inputs, a reviewed input specification and original ResNet math script; run its `--help` for arguments. A subset of finished models cannot establish a complete 13-model result.

## Checks

The inventory verifier `tools/verify_candidate.py` applies only to the earlier, unmodified candidate and reports changed or additional files in this checkout; its historical receipt does not validate subsequent changes. With Python, NumPy, pandas and PyYAML installed, `python tools/run_clean_checks.py` runs the earlier synthetic checks; PyTorch-dependent checks may be skipped if PyTorch is absent. Run `python -m unittest discover -s code/prepared_time_group -p test_audit.py` and `python -m unittest discover -s code/ewc_history_audit -p test_audit.py` for the two newer audits. These tests use synthetic fixtures and do not verify scientific results, dataset access or historical provenance.

## License and reproducibility limitations

The MIT license covers original code and documentation that the PPGBP-Bench contributors have the right to license. Third-party code, packages, data and model artifacts have their own terms; see `NOTICE`. Repository: https://github.com/MuskBinLiu/ppgbpbench.
