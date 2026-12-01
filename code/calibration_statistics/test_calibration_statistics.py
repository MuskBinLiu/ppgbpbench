"""Meaningful synthetic guard/weighting tests. Never writes scientific tables."""
from __future__ import annotations
import copy
import importlib.util
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('calibration_cpu_analysis', HERE / 'analyze_calibration_full.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class ScientificGuards(unittest.TestCase):
    def setUp(self):
        ids = [f'synthetic_guard_fixture_{i:03d}' for i in range(86)]
        self.plan = {'cohort': 'C86', 'policy': 'stride', 'num_jobs': 2, 'k_values': module.KS,
                     'all_cohort_subjects': ids, 'planned_subjects': ids, 'expected_full_fit_keys': list(range(354)),
                     'optimization_seed': 42, 'construction_seed': 42, 'inference_seed': 42,
                     'jobs': [{'units': [{'unit_id': 'unit0'}]}, {'units': [{'unit_id': 'unit1'}]}],
                     'controller_sha256': module.PINS['controller'], 'canonical_manifest_sha256': module.PINS['canonical_manifest'],
                     'checkpoint_sha256': module.PINS['source_checkpoint'], 'config_sha256': module.PINS['config']}
        self.audit = {'schema': 'ppgbpbench.calibration-shard-merge.v1', 'status': 'passed', 'coverage': 'complete_C86_six_budgets',
                      'eligible_for_full_cohort_primary_tables': True, 'plan_sha256': module.PINS['plan'],
                      'completed_subjects': ids, 'missing_subjects': [], 'missing_job_statuses': [], 'completed_personal_fits': 354,
                      'accepted_unit_ids': ['unit0', 'unit1'], 'score_groups': 1737,
                      'output_row_counts': {'predictions.csv.gz': 1583880, 'participant_k_metrics.csv': 1737},
                      'output_sha256': {'predictions.csv.gz': 'synthetic_guard_fixture_not_a_real_SHA', 'participant_k_metrics.csv': 'synthetic_guard_fixture_not_a_real_SHA'}}
        for key in ['canonical_manifest_sha256', 'checkpoint_sha256', 'config_sha256', 'optimization_seed', 'k_values']:
            self.audit[key] = copy.deepcopy(self.plan[key])

    def test_pure_complete_scope_gate_accepts_only_complete_declaration(self):
        # This pure helper does not inspect actual files or create output. The
        # production entry additionally requires every byte-pinned real input.
        module.validate_merge_gate(self.plan, self.audit, 'a' * 64, 'a' * 64)

    def test_partial_wrong_seed_wrong_keys_incomplete_counts_rejected(self):
        for change in [{'status': 'running'}, {'coverage': 'partial_audited_units_only'}, {'eligible_for_full_cohort_primary_tables': False},
                       {'completed_personal_fits': 353}, {'missing_job_statuses': [1]}, {'completed_subjects': self.plan['all_cohort_subjects'][:-1]},
                       {'checkpoint_sha256': 'stale'}, {'canonical_manifest_sha256': 'stale'}, {'optimization_seed': 43},
                       {'k_values': [1, 3, 7]}, {'accepted_unit_ids': ['unit0']}, {'output_row_counts': {'predictions.csv.gz': 1, 'participant_k_metrics.csv': 1}}]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                module.validate_merge_gate(self.plan, {**self.audit, **change}, 'a' * 64, 'a' * 64)

    def test_stale_external_audit_SHA_rejected(self):
        with self.assertRaises(ValueError):
            module.validate_merge_gate(self.plan, self.audit, 'a' * 64, 'b' * 64)

    def test_wrong_plan_and_k30_fixed_scope_not_accepted(self):
        for change in [{'cohort': 'E68'}, {'planned_subjects': self.plan['all_cohort_subjects'][:-1]}, {'k_values': module.FIXED_KS}, {'inference_seed': 43}]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                module.validate_merge_gate({**self.plan, **change}, self.audit, 'a' * 64, 'a' * 64)
        self.assertNotIn(30, module.FIXED_KS)

    def test_missing_or_stale_registered_input_creates_no_output(self):
        with tempfile.TemporaryDirectory(prefix='synthetic_guard_fixture_') as directory:
            root = Path(directory)
            (root / 'shard_plan.json').write_text('{"synthetic_guard_fixture":true}')
            output = root / 'no_scientific_output'
            args = SimpleNamespace(calibration_root=root, manifest_dir=root, bundle_dir=root, output_dir=output, merge_audit_sha256='a' * 64)
            with self.assertRaisesRegex(ValueError, 'Input SHA mismatch'):
                module.Inputs(args).gate()
            self.assertFalse(output.exists())

    def test_raw_UID_label_run_seed_and_availability_mismatches_rejected(self):
        window = {'subject_id': 'P', 'date': '2000-01-01', 'target': np.array([120., 80.])}
        row = {'window_uid': 'uid', 'run_id': 'actual_run', 'cohort': 'C86', 'model': 'resnet1d', 'optimization_seed': '42', 'effective_fit_seed': '99',
               'subject_id': 'P', 'recorded_date': '2000-01-01', 'reference_event_id': '', 'label_available_time': '', 'sbp': '120', 'dbp': '80', 'sbp_pred': '121', 'dbp_pred': '78'}
        target, predicted = module.validate_prediction_identity([row], ['uid'], {'uid': window}, 'actual_run', 99)
        np.testing.assert_array_equal(target, [[120, 80]])
        np.testing.assert_array_equal(predicted, [[121, 78]])
        for change in [{'window_uid': 'other'}, {'sbp': '119'}, {'dbp': '81'}, {'run_id': 'another'}, {'optimization_seed': '43'}, {'effective_fit_seed': '100'},
                       {'subject_id': 'other'}, {'recorded_date': '2000-01-02'}, {'label_available_time': 'fabricated'}, {'reference_event_id': 'fabricated'}, {'sbp_pred': 'nan'}]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                module.validate_prediction_identity([{**row, **change}], ['uid'], {'uid': window}, 'actual_run', 99)


class BootstrapWeighting(unittest.TestCase):
    def test_equal_participant_weighting_is_not_pooled_window_weighting(self):
        matrix = np.array([[1.], [9.]])
        weights = np.array([[2, 0], [0, 2], [1, 1]])
        point, replicas = module.participant_bootstrap(matrix, weights)
        np.testing.assert_array_equal(point, [5.])
        np.testing.assert_array_equal(replicas[:, 0], [1, 9, 5])
        self.assertNotAlmostEqual(float(point[0]), (100 * 1 + 1 * 9) / 101)

    def test_paired_shared_draws_equal_bootstrap_of_participant_differences(self):
        values = np.array([[1., 2.], [4., 2.], [9., 3.]])
        weights = np.array([[3, 0, 0], [0, 1, 2], [1, 1, 1], [0, 3, 0]])
        point, replicas = module.participant_bootstrap(values, weights)
        diff_point, diff_replicas = module.participant_bootstrap(values[:, 0] - values[:, 1], weights)
        np.testing.assert_allclose(point[0] - point[1], diff_point, rtol=0, atol=1e-14)
        np.testing.assert_allclose(replicas[:, 0] - replicas[:, 1], diff_replicas, rtol=0, atol=1e-14)
        # Cross-budget fixed-test changes must use those same draw identities.
        later = values + np.array([[1., 0.], [2., 0.], [-3., 0.]])
        _, later_replica = module.participant_bootstrap(later, weights)
        _, change_replica = module.participant_bootstrap(later - values, weights)
        np.testing.assert_allclose(later_replica - replicas, change_replica, rtol=0, atol=1e-14)
        np.testing.assert_array_equal(change_replica[:, 1], np.zeros(len(weights)))

    def test_mean_component_is_preserved_under_cluster_resampling(self):
        sbp_dbp = np.array([[1., 8.], [9., 4.], [5., 6.]])
        matrix = np.column_stack([sbp_dbp, sbp_dbp.mean(axis=1)])
        weights = np.array([[3, 0, 0], [1, 1, 1], [0, 0, 3]])
        point, replicas = module.participant_bootstrap(matrix, weights)
        np.testing.assert_allclose(point[2], point[:2].mean(), rtol=0, atol=1e-14)
        np.testing.assert_allclose(replicas[:, 2], replicas[:, :2].mean(axis=1), rtol=0, atol=1e-14)

    def test_invalid_cluster_weights_rejected(self):
        for weights in [np.array([[1, 0]]), np.array([[3, -1]]), np.array([[1, 1, 0]])]:
            with self.subTest(weights=weights), self.assertRaises(ValueError):
                module.participant_bootstrap(np.array([[1.], [2.]]), weights)

    def test_registered_draw_count_seed_and_cluster_scope(self):
        first = module.cluster_weights(45, 220045)
        second = module.cluster_weights(45, 220045)
        self.assertEqual(first.shape, (2000, 45))
        np.testing.assert_array_equal(first.sum(axis=1), np.full(2000, 45))
        np.testing.assert_array_equal(first, second)
        self.assertEqual(module.RANDOM_SEED, 20261127)


if __name__ == '__main__':
    unittest.main()
