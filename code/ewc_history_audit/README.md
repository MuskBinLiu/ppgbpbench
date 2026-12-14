# Historical EWC audit: parameterized aggregate comparison

Start with `audit_pair` in [audit.py](audit.py) to see how archived calibration log entries are matched to the reported scores. Section 3.2.3 describes why the available records could identify the configured EWC coefficient but could not establish the multiplier applied during those historical fits. [Published paper, p. 13](https://www.mdpi.com/1424-8220/26/24/7848/pdf#page=13)

This is a portable extraction of the project's historical EWC audit. It reads
caller-supplied archived calibration logs, summary CSVs, the manuscript
appendix, a continual log/summary and inspected source files. It reports
aggregate counts and file hashes; it does not emit participant IDs or input
paths. Keep inputs, output and execution environment protected. Review aggregate
counts and hashes before sharing the output. The original archived logs and
summaries are **not included or published here**, so the historical audit cannot
be independently reproduced from this package alone. Authorized access to the
exact archived inputs, original receipt and relevant source history is needed.
This is not an EWC training implementation and is distinct from the separately
bound newer D18 adaptation experiment.

With Python 3.8 or later, run `python audit.py --help`. All inputs and the output
are explicit required arguments. The two calibration log/summary pairs have
separate VitalDB and offline DANN initialization arguments. The appendix must
contain exactly two `ResNet1D-8 & EWC &` rows, in that order, with six
`\AppendixValue` entries per row, corresponding to 1, 3, 7, 14, 21 and 30
days. Three `--*-source` arguments are the inspected current calibration,
continual and EWC source files. Three `--*-commit-source` arguments are the
corresponding raw file bytes exported independently from the named historical
commit (in the original audit, `094dbf18`). Verify the export against that
commit independently; supplying arbitrary files does not establish provenance.
The tool hashes those files but does not assert that they belong to any commit.

The parser matches participant/budget keys in memory, checks training/test
counts and exact decimal equality of the logged and summarized (already rounded)
mean MAE, counts duplicate log keys, and computes the mean of summary rows for
each budget with Decimal quantization to two places. The original calibration
and appendix gate requires 1,637 unique, matched and exact units per pair, no
duplicate log keys, and exactly 1,637 logged requests for a Fisher sample
setting of 200 and configured lambda `10.0`, plus agreement with all 12 displayed appendix
values. The status describes **only** this gate: the continual log/summary check
is a row-count screen and the current-source inspection is descriptive; neither
is included in that pass/fail gate. The source inspection reports call counts,
a specific direct-addition text-pattern screen and lambda-attribute counts, not
an exhaustive analysis of the training objective. Source expressions themselves
are omitted from output. Any digest comparison against a trusted historical
receipt remains the caller's responsibility; matching numbers alone do not
establish that supplied files are the archived originals.

A logged lambda is a configured value, not evidence of the multiplier actually
applied. The checked logs and summaries do not bind executed source bytes,
runtime overrides, or realized penalty scalars, and therefore do not establish
the effective historical objective. The continual count screen does not bind
individual historical continual records to paper results. A matching code file
or commit hash alone is not historical execution proof.

The logged Fisher sample value is a requested threshold, not a verified actual
sample count: whole batches may cross that threshold or the data may run out.

Run the synthetic validation with `python -m unittest -v test_audit`. Fixtures
are generated in a temporary directory and discarded. The tests exercise the
historical count/settings and appendix gates, duplicate detection, the output's
absence of fixture IDs, and the count-only continual boundary. They establish
neither validity of historical inputs nor scientific results.

Original author-owned code is covered by the repository's MIT license; any
external code, logs and data have their own terms and are not included.
