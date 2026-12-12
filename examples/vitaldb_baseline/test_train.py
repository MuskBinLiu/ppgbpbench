"""Synthetic checks for patient-disjoint splitting, PPG features and model evaluation."""

from pathlib import Path
import tempfile
import unittest

import numpy as np

from train import evaluate, fit_ridge, patient_macro_mae, ppg_features, split_patients


class PatientSplitTests(unittest.TestCase):
    def test_cases_from_one_patient_stay_together(self):
        # Two synthetic visits per patient. Several windows come from each visit.
        patients = np.tile(np.repeat(np.arange(12), 3), 2)
        folds = split_patients(patients, seed=42)
        self.assertEqual(set(folds), {"train", "validation", "test"})
        for mask in folds.values():
            self.assertEqual(mask.dtype, np.bool_)
            self.assertEqual(mask.shape, patients.shape)
            self.assertTrue(mask.any())
        np.testing.assert_array_equal(np.sum(list(folds.values()), axis=0), 1)

        for patient in np.unique(patients):
            included = [mask[patients == patient].any() for mask in folds.values()]
            self.assertEqual(sum(included), 1)

        # Reordering the input windows must not change a patient's assignment.
        permutation = np.random.default_rng(19).permutation(len(patients))
        shuffled = split_patients(patients[permutation], seed=42)
        for name, mask in folds.items():
            np.testing.assert_array_equal(shuffled[name], mask[permutation])


class TrainingTests(unittest.TestCase):
    def test_changed_test_references_do_not_change_penalty_selection(self):
        # Run the full evaluator twice on imaginary records. Only the held-out
        # pressure values change, so only the final test errors may change.
        subject = np.repeat(np.arange(1, 13), 2)
        case = np.arange(1, len(subject) + 1)
        seconds = np.arange(1000) / 100
        frequency = 1 + np.arange(len(subject)) / 50
        ppg = np.sin(2 * np.pi * frequency[:, None] * seconds)
        targets = np.column_stack([110.0 + subject, 60.0 + subject])
        changed = targets.copy()
        changed[split_patients(subject)["test"]] += 25
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            def run(reference):
                np.savez(work / "prepared.npz", ppg=ppg, bp=reference, subject=subject, case=case)
                return evaluate(work, seed=42)
            original = run(targets)
            perturbed = run(changed)
        self.assertEqual(original["selected_alpha"], perturbed["selected_alpha"])
        self.assertEqual(original["validation_mean_mae_mmhg_by_alpha"],
                         perturbed["validation_mean_mae_mmhg_by_alpha"])
        self.assertNotEqual(original["test_patient_macro_mae_mmhg"],
                            perturbed["test_patient_macro_mae_mmhg"])

    def test_absolute_error_gives_each_patient_equal_weight(self):
        # Three windows from the first patient have mean absolute errors (3, 4).
        # The second patient's only window has errors (9, 8). Equal weight gives
        # (6, 6), which differs from pooling the four windows.
        reference = np.tile([110.0, 70.0], (4, 1))
        errors = np.array([[-1, 2], [3, -4], [-5, 6], [9, -8]])
        result = patient_macro_mae(reference + errors, reference, np.array([0, 0, 0, 1]))
        np.testing.assert_allclose(result, [6.0, 6.0])

    def test_equal_patient_fit_and_frozen_scaling(self):
        # The last feature has zero variance. Patient 0 has two observations and
        # patient 1 has one, so the patient-weighted first-column center is 4.5.
        features = np.array([[0.0, 3.0], [2.0, 3.0], [8.0, 3.0]])
        targets = np.array([[100.0, 60.0], [110.0, 75.0], [130.0, 85.0]])
        patients = np.array([0, 0, 1])
        fit = fit_ridge(features, targets, patients, alpha=1.0)
        np.testing.assert_allclose(fit.center, [4.5, 3.0])
        self.assertTrue(np.all(np.isfinite(fit.scale)) and np.all(fit.scale > 0))

        # Duplicating every window of one patient does not give that patient
        # extra influence in either standardization or the ridge objective.
        repeated = [0, 1, 0, 1, 0, 1, 2]
        fit_repeated = fit_ridge(features[repeated], targets[repeated], patients[repeated], alpha=1.0)
        np.testing.assert_allclose(fit_repeated.center, fit.center)
        np.testing.assert_allclose(fit_repeated.scale, fit.scale)
        np.testing.assert_allclose(fit_repeated.predict(features), fit.predict(features))

        # A new extreme value in a test batch cannot change previously fitted
        # scaling or predictions for the original test rows.
        before = fit.predict(features)
        mixed_batch = np.vstack([features, [1000.0, -900.0]])
        after = fit.predict(mixed_batch)
        self.assertTrue(np.isfinite(after).all())
        np.testing.assert_allclose(after[: len(features)], before)
        np.testing.assert_allclose(fit.center, [4.5, 3.0])

    def test_features_use_only_the_samples_in_each_ppg_window(self):
        seconds = np.arange(1000) / 100
        first = (1.0 + np.sin(2 * np.pi * 1.2 * seconds)) / 2.0
        second = (1.0 + np.sin(2 * np.pi * 2.0 * seconds)) / 2.0
        windows = np.stack([first, second])
        features = ppg_features(windows)
        self.assertEqual(features.ndim, 2)
        self.assertEqual(len(features), 2)
        self.assertTrue(np.isfinite(features).all())
        self.assertFalse(np.allclose(features[0], features[1]))
        np.testing.assert_allclose(features[:1], ppg_features(windows[:1]))
        # This column could be a label or an identifier appended to the PPG.
        # Accept only the 1,000 signal samples specified by the protocol.
        with self.assertRaises(ValueError):
            ppg_features(np.column_stack([windows, [11.0, 12.0]]))


if __name__ == "__main__":
    unittest.main()
