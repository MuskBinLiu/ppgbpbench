# Partial matched-calibration statistics

Start with [aggregate.py](aggregate.py). Its `stats` function converts one model’s audited participant errors into group estimates and paired intervals for RQ3 (§4.3). Here `partial` identifies the statistical step between fitting and table assembly. The [table builder](../calibration_statistics_complete/merge_tables.py) combines these estimates for the additional models in Table A24 with the separately analyzed ResNet results.

For a worked example, follow the last test in [test_aggregate.py](test_aggregate.py). Its three synthetic participants have mean errors of 1.5, 2.5 and 3.5 mmHg under the personal-mean baseline. Their equal-weight estimate is 2.5 mmHg. The [中文代码导读](../../docs/code-guide.zh-CN.md) traces the same numbers through the estimator and its paired interval.

This directory contains the participant-cluster bootstrap and aggregate
statistics core used in matched calibration comparisons. The functions and
constants were extracted without changing their abstract syntax from the
audited six-model summary implementation. The server-specific orchestration
and private paths are not included.

The `stats` function expects metrics and groups that have already passed
independent audits for participant and window identities, labels, source
models, and provenance. It does not train models, match windows, or perform
those audits. It is deliberately specific to the reported cohort coverage
and rejects inputs with different expected participant or window counts.
The caller must protect any inputs used to run it.

No recordings, labels, participant identities, predictions, checkpoints or
manifest are supplied. The package does not reproduce all 25 architectures
on its own. The [completed calibration analysis](../calibration_statistics_complete/README.md)
uses these per-model aggregates to construct the two manuscript tables. The synthetic tests verify
the mathematical calculation and selected input validation; they do not
establish the validity of protected data, model outputs, or published results.

With Python and NumPy installed:

```sh
cd code/calibration_statistics_partial
python -m unittest -v test_aggregate
```

Original author-owned code is covered by the repository's MIT license;
third-party software and separately obtained data or artifacts remain subject
to their own terms. See the root `LICENSE` and `NOTICE`.
