"""Meaningful synthetic regression cases; no archival score IO."""
import unittest
import numpy as np
from patient_cluster_statistics import ESTIMANDS, average_ranks, draw_weights, evaluate, grouped_components, rank_correlations, verify_freeze


class PatientStatisticsTests(unittest.TestCase):
    def fixture(self):
        # Two cases of patient 1 have opposite signed biases; case sizes differ.
        return grouped_components(['a', 'b', 'c'], ['1', '1', '2'], [1, 3, 2],
                                  [[4, 2], [-12, -6], [2, 4]], [[4, 2], [12, 6], [2, 4]])

    def test_case_and_patient_estimands_remain_distinct(self):
        people, parts = self.fixture()
        self.assertEqual(people, ['1', '2'])
        weights = np.array([[2, 0], [1, 1], [0, 2]])
        points = {key: evaluate(*value, weights)[0] for key, value in parts.items()}
        np.testing.assert_allclose(points[ESTIMANDS[0]], [3, 2, 2.5])
        np.testing.assert_allclose(points[ESTIMANDS[2]], [1.5, 1.5, 1.5])
        np.testing.assert_allclose(points[ESTIMANDS[3]], [2.5, 2, 2.25])

    def test_patient_cluster_retains_all_cases_with_case_ratio_denominator(self):
        _, parts = self.fixture()
        _, boot, _ = evaluate(*parts[ESTIMANDS[0]], np.array([[2, 0], [0, 2], [1, 1]]))
        # Drawing patient 1 twice retains both of their cases twice, not one case.
        np.testing.assert_allclose(boot[:, 0], [4, 1, 3])

    def test_patient_pooling_is_window_weighted_within_patient(self):
        _, parts = self.fixture()
        numerator, denominator = parts[ESTIMANDS[2]]
        np.testing.assert_allclose(numerator, [[2, 1], [1, 2]])
        np.testing.assert_equal(denominator, [1, 1])

    def test_legacy_window_endpoint_uses_sampled_window_ratio(self):
        _, parts = self.fixture()
        point, boot, _ = evaluate(*parts[ESTIMANDS[4]], np.array([[2, 0], [0, 2], [1, 1]]))
        np.testing.assert_allclose(point, [3, 2, 2.5])
        np.testing.assert_allclose(boot[:, 0], [4, 1, 3])

    def test_shared_draws_preserve_exact_paired_shift(self):
        people, parts = self.fixture()
        weights, digest = draw_weights(people, 2000, 20261127)
        a, denominator = parts[ESTIMANDS[3]]
        _, left, _ = evaluate(a, denominator, weights)
        _, right, _ = evaluate(a + 3, denominator, weights)
        np.testing.assert_allclose(right - left, 3, rtol=0, atol=1e-15)
        self.assertEqual(draw_weights(people)[1], digest)

    def test_duplicate_case_and_inconsistent_sums_rejected(self):
        with self.assertRaises(ValueError):
            grouped_components(['a', 'a'], ['1', '1'], [1, 1], [[0, 0]] * 2, [[0, 0]] * 2)
        with self.assertRaises(ValueError):
            grouped_components(['a'], ['1'], [1], [[4, 0]], [[3, 0]])

    def test_unapproved_stale_identity_and_wrong_subset_fail_before_io(self):
        good = {'schema': 'ppgbpbench.historical-source-identity-freeze.v1', 'status': 'root_frozen_identity_based_sensitivity_before_recomputation',
                'candidate_receipt_sha256': 'a' * 64, 'artifact_bindings': {'test_unseen_stride4_identity.csv.gz': {'identity_sha256': 'b' * 64}},
                'model_score_recomputation_authorized': True}
        verify_freeze(good, 'a' * 64, 'b' * 64)
        for change in ({'status': 'pending'}, {'candidate_receipt_sha256': 'c' * 64}, {'artifact_bindings': {'test_unseen_stride4_identity.csv.gz': {'identity_sha256': 'd' * 64}}}, {'model_score_recomputation_authorized': False}):
            with self.assertRaises(ValueError):
                verify_freeze({**good, **change}, 'a' * 64, 'b' * 64)

    def test_rank_ties_and_undefined_ranks_preserved(self):
        np.testing.assert_allclose(average_ranks([4, 1, 1, 3]), [4, 1.5, 1.5, 3])
        self.assertAlmostEqual(float(rank_correlations([1, 2, 3], [3, 2, 1])), -1)
        self.assertTrue(np.isnan(rank_correlations([1, 1, 1], [3, 2, 1])))

    def test_source_rank_uncertainty_propagates_to_target_comparison(self):
        # Hold external ranks fixed: changing the source cluster draw must change rho.
        source = np.array([[1, 2, 3], [3, 2, 1], [1, 3, 2]])
        target = np.tile([1, 2, 3], (3, 1))
        np.testing.assert_allclose(rank_correlations(source, target), [1, -1, .5])


if __name__ == '__main__':
    unittest.main()
