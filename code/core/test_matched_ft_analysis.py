"""Independent regression tests using synthetic_guard_fixture only.

The valid guard control intentionally stops at insufficient synthetic coverage.
No case generates matched_ft_statistics.json, a scientific result or a table.
The four numerical tests exercise explicit toy arrays in memory only.
"""
from __future__ import annotations
import contextlib
import csv
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
REV = HERE.parent
SOURCE = HERE / 'analyze_matched_ft.py'
FIXTURE_ROOT = REV / 'analyses/synthetic_guard_fixture'
RECEIPT = REV / 'evidence/matched_ft_analysis_regression_receipt.json'
CANONICAL = 'ae5a73ab75caa2176fe6dc0e8ee96ddb6b57c695fb9358c8bd4b164ed8bff0bc'
CHECKPOINT = 'ec70c2bc275ed78f2caea6edf062087157a0d47ce9bbfade166975098c5cb70e'
spec = importlib.util.spec_from_file_location('_matched_ft_analysis_under_test', SOURCE)
analysis = importlib.util.module_from_spec(spec)
spec.loader.exec_module(analysis)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2) + '\n', encoding='utf-8')


class SyntheticGuards(unittest.TestCase):
    def setUp(self):
        FIXTURE_ROOT.mkdir(parents=True, exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(prefix='synthetic_guard_fixture_', dir=FIXTURE_ROOT)
        self.root = Path(self.temporary.name)
        self.run = self.root / 'synthetic_guard_fixture_run'
        (self.run / 'full_run').mkdir(parents=True)
        self.output = self.root / 'synthetic_guard_fixture_output_NEVER_SCIENTIFIC'
        self.metrics = self.run / 'full_run/participant_date_metrics.csv'
        with self.metrics.open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=['method', 'phase', 'subject_id', 'day_index', 'n_test', 'test_keys_sha256', 'sbp_mae', 'dbp_mae', 'mean_mae'])
            writer.writeheader()
            for phase in ['pre_update', 'post_update']:
                writer.writerow({'method': 'resnet_ft', 'phase': phase, 'subject_id': 'synthetic_person', 'day_index': '1', 'n_test': '1', 'test_keys_sha256': 'synthetic_guard_fixture_same_test_key', 'sbp_mae': '2', 'dbp_mae': '4', 'mean_mae': '3'})
        self.meta = {'status': 'completed', 'pilot': False, 'run_id': 'synthetic_guard_fixture_NEVER_SCIENTIFIC',
                     'canonical_manifest_sha256': CANONICAL, 'initialization_checkpoint_sha256': CHECKPOINT,
                     'output_hashes': {self.metrics.name: sha(self.metrics)}}
        self.audit = {'status': 'passed', 'run_id': self.meta['run_id'], 'pilot': False,
                      'canonical_manifest_sha256': CANONICAL}
        self.persist()

    def persist(self):
        write_json(self.run / 'full_run/run_metadata.json', self.meta)
        self.audit['run_metadata_sha256'] = sha(self.run / 'full_run/run_metadata.json')
        write_json(self.run / 'full_audit.json', self.audit)

    def assert_rejected(self, expected):
        with patch.object(sys, 'argv', [str(SOURCE), '--run-dir', str(self.run), '--output-dir', str(self.output)]):
            with contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(ValueError, expected):
                    analysis.main()
        self.assertFalse(self.output.exists(), 'Rejected synthetic input must not create a result directory')
        self.assertFalse(any(self.root.rglob('matched_ft_statistics.json')))

    def tearDown(self):
        self.assertFalse(any(self.root.rglob('matched_ft_statistics.json')))
        self.temporary.cleanup()

    def test_valid_bindings_pass_guards_then_refuse_toy_coverage(self):
        # Positive control prevents rejection tests from passing at an unrelated gate.
        self.assert_rejected('Unexpected full L86 coverage')

    def test_stale_audit_metadata_sha_rejected(self):
        self.audit['run_metadata_sha256'] = '0' * 64
        write_json(self.run / 'full_audit.json', self.audit)
        self.assert_rejected('Passed audit is not bound to this exact completed nonpilot run')

    def test_different_audit_run_id_rejected(self):
        self.audit['run_id'] = 'synthetic_guard_fixture_DIFFERENT_RUN'
        write_json(self.run / 'full_audit.json', self.audit)
        self.assert_rejected('Passed audit is not bound to this exact completed nonpilot run')

    def test_audit_pilot_true_rejected(self):
        self.audit['pilot'] = True
        write_json(self.run / 'full_audit.json', self.audit)
        self.assert_rejected('Passed audit is not bound to this exact completed nonpilot run')

    def test_audit_canonical_sha_mismatch_rejected(self):
        self.audit['canonical_manifest_sha256'] = '1' * 64
        write_json(self.run / 'full_audit.json', self.audit)
        self.assert_rejected('Analysis requires the frozen canonical manifest version')

    def test_consistently_wrong_canonical_version_rejected(self):
        self.meta['canonical_manifest_sha256'] = '2' * 64
        self.audit['canonical_manifest_sha256'] = '2' * 64
        self.persist()
        self.assert_rejected('Analysis requires the frozen canonical manifest version')

    def test_wrong_source_checkpoint_rejected(self):
        self.meta['initialization_checkpoint_sha256'] = '3' * 64
        self.persist()
        self.assert_rejected('Unexpected initialization checkpoint in this fixed replay analysis')


class StatisticalInvariants(unittest.TestCase):
    def setUp(self):
        # Person A has one date (SBP/DBP 1/2); B has three dates (9/2 each).
        self.counts = np.array([1, 3])
        self.values = np.array([[1., 2., 1.5], [27., 6., 16.5]])
        # Exhaust all two-person cluster draws; no random-number stream is assumed.
        self.draws = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])

    def test_unequal_followup_date_equal_primary(self):
        actual = analysis.estimate(self.values, self.counts, self.draws, 'participant_date_equal')
        # Explicit expanded-date means for AA, AB, BA, BB are 1,7,7,9 (SBP).
        expected = {'sbp_mae': (7., [1.45, 8.85]), 'dbp_mae': (2., [2., 2.]), 'mean_mae': (4.5, [1.725, 5.425])}
        for metric, (point, bounds) in expected.items():
            self.assertAlmostEqual(actual[metric]['estimate'], point)
            np.testing.assert_allclose(actual[metric]['ci95'], bounds, rtol=0, atol=1e-12)

    def test_participant_equal_sensitivity(self):
        actual = analysis.estimate(self.values, self.counts, self.draws, 'participant_equal')
        # Equal-person means for AA, AB, BA, BB are 1,5,5,9 (SBP).
        expected = {'sbp_mae': (5., [1.3, 8.7]), 'dbp_mae': (2., [2., 2.]), 'mean_mae': (3.5, [1.65, 5.35])}
        for metric, (point, bounds) in expected.items():
            self.assertAlmostEqual(actual[metric]['estimate'], point)
            np.testing.assert_allclose(actual[metric]['ci95'], bounds, rtol=0, atol=1e-12)

    def test_identical_paired_data_zero_point_and_interval(self):
        for aggregation in ['participant_date_equal', 'participant_equal']:
            result = analysis.estimate(self.values - self.values, self.counts, self.draws, aggregation)
            for metric in analysis.METRICS:
                self.assertEqual(result[metric], {'estimate': 0., 'ci95': [0., 0.]})

    def test_constant_paired_shift_both_weightings(self):
        shift = np.array([.75, -1.25, -.25])
        shifted_sums = self.values + self.counts[:, None] * shift
        for aggregation in ['participant_date_equal', 'participant_equal']:
            result = analysis.estimate(shifted_sums - self.values, self.counts, self.draws, aggregation)
            for i, metric in enumerate(analysis.METRICS):
                self.assertEqual(result[metric], {'estimate': float(shift[i]), 'ci95': [float(shift[i]), float(shift[i])]})


def flatten(suite):
    for test in suite:
        if isinstance(test, unittest.TestSuite):
            yield from flatten(test)
        else:
            yield test


def main():
    before = sha(SOURCE)
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    test_names = [t.id() for t in flatten(suite)]
    buffer = io.StringIO()
    result = unittest.TextTestRunner(stream=buffer, verbosity=2).run(suite)
    after = sha(SOURCE)
    assert before == after, 'Analysis source changed during the independent tests'
    no_scientific_outputs = not any(FIXTURE_ROOT.rglob('matched_ft_statistics.json'))
    receipt = {'schema': 'ppgbpbench.matched-ft-regression-receipt.v1',
               'status': 'passed' if result.wasSuccessful() and no_scientific_outputs else 'failed',
               'analysis_source': str(SOURCE), 'analysis_source_sha256': before,
               'test_source_sha256': sha(Path(__file__)), 'source_unchanged': before == after,
               'numpy_version': np.__version__, 'synthetic_fixture_root': str(FIXTURE_ROOT),
               'fixture_scope': 'One synthetic participant/date; a valid guard control must stop at the L86 coverage gate. No real FT data are read.',
               'tests_run': result.testsRun, 'tests': test_names,
               'failures': len(result.failures), 'errors': len(result.errors),
               'no_scientific_statistics_or_table_output': no_scientific_outputs,
               'stdout': buffer.getvalue()}
    write_json(RECEIPT, receipt)
    print(json.dumps({k: receipt[k] for k in ['status', 'analysis_source_sha256', 'tests_run', 'no_scientific_statistics_or_table_output']}))
    if not result.wasSuccessful():
        print(buffer.getvalue())
    return 0 if receipt['status'] == 'passed' else 1


if __name__ == '__main__':
    raise SystemExit(main())
