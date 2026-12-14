"""Offline checks for chronological updating, paired holdouts and retention arithmetic."""

import unittest

import numpy as np
import torch

from run import fit_source, summarize, trajectory
from synthetic import Batch, Day, make_data


class SummaryTests(unittest.TestCase):
    def test_patient_date_and_window_weights_and_retention_scope(self):
        # Two fictional people have two and three update dates. Their dates
        # have different window counts, so pooling all windows gives a different result.
        schedules = [
            ([4, 1], {"pre": [10, 8], "post": [6, 4], "final": [9, 4]}),
            ([1, 3, 2], {"pre": [5, 9, 7], "post": [4, 5, 6], "final": [3, 10, 6]}),
        ]
        people, paths = [], []
        for window_counts, errors in schedules:
            # Calibration dates are never part of the score.
            calibration = Batch(torch.zeros(1, 1, 128), torch.tensor([[110.0, 70.0]]))
            days = [Day(calibration, calibration) for _ in range(3)]
            predictions = {phase: [] for phase in errors}
            for day, n_windows in enumerate(window_counts):
                labels = torch.tensor([[110.0, 70.0]]).repeat(n_windows, 1)
                holdout = Batch(torch.zeros(n_windows, 1, 128), labels)
                days.append(Day(calibration, holdout))
                for phase, magnitudes in errors.items():
                    # Alternate sign to distinguish MAE from mean signed error.
                    signs = np.where(np.arange(n_windows) % 2, -1, 1)[:, None]
                    residuals = signs * np.array([1, 2]) * magnitudes[day]
                    predictions[phase].append(labels.numpy() + residuals)
            people.append(days)
            paths.append(predictions)

        actual = summarize(people, paths)
        # SBP means across dates are (9, 7) before and (5, 5) after updating.
        # Earlier-date post means are (6, 4.5), final means are (9, 6.5).
        # The last post/final pair for each person is excluded from both retention means.
        expected_sbp = {
            "pre": 8.0,
            "post": 5.0,
            "post_minus_pre": -3.0,
            "earlier_post": 5.25,
            "earlier_final": 7.75,
            "earlier_final_minus_post": 2.5,
        }
        for metric, sbp in expected_sbp.items():
            with self.subTest(metric=metric):
                np.testing.assert_allclose(actual[metric], [sbp, 2 * sbp])


class TrajectoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        old_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.addClassCleanup(torch.set_num_threads, old_threads)
        source, people = make_data(42)
        cls.source = fit_source(source, 42)
        cls.days = people[0]

    def test_holdout_labels_never_change_predictions_or_source_weights(self):
        # Change labels only. For four genuine update methods, a correct evaluation
        # can change reported errors but must never change any fitted prediction.
        altered = list(self.days[:3])
        for day in self.days[3:]:
            altered.append(Day(day.fit, Batch(day.holdout.x, day.holdout.y + 25)))
        initial = {name: value.detach().clone() for name, value in self.source.state_dict().items()}
        for method in ("finetune", "ewc", "lwf", "lora"):
            with self.subTest(method=method):
                predictions = trajectory(self.source, self.days, method, 42)
                other = trajectory(self.source, altered, method, 42)
                for phase in ("pre", "post", "final"):
                    self.assertEqual(len(predictions[phase]), len(self.days) - 3)
                    self.assertEqual(len(other[phase]), len(predictions[phase]))
                    for actual, perturbed, day in zip(predictions[phase], other[phase], self.days[3:]):
                        self.assertEqual(actual.shape, tuple(day.holdout.y.shape))
                        self.assertTrue(np.isfinite(actual).all())
                        np.testing.assert_allclose(actual, perturbed, rtol=0, atol=1e-6)
                self.assertTrue(any(not np.allclose(a, b, rtol=0, atol=1e-6)
                                    for a, b in zip(predictions["pre"], predictions["post"])))
                # No later fit separates the final date's post and final scores.
                np.testing.assert_allclose(predictions["final"][-1], predictions["post"][-1],
                                           rtol=0, atol=1e-6)
                for name, value in self.source.state_dict().items():
                    torch.testing.assert_close(value, initial[name], rtol=0, atol=0)

    def test_later_fitting_labels_cannot_change_an_earlier_score(self):
        changed = list(self.days)
        later = changed[4]  # Second update; its pre predictions must already be locked.
        changed[4] = Day(Batch(later.fit.x, later.fit.y + 20), later.holdout)
        before = trajectory(self.source, self.days, "finetune", 42)
        after = trajectory(self.source, changed, "finetune", 42)
        for phase, index in (("pre", 0), ("post", 0), ("pre", 1)):
            with self.subTest(phase=phase, update_index=index):
                np.testing.assert_allclose(before[phase][index], after[phase][index],
                                           rtol=0, atol=1e-6)
        # Positive control: the perturbation does affect the fit once that date arrives.
        self.assertFalse(np.allclose(before["post"][1], after["post"][1], rtol=0, atol=1e-6))


if __name__ == "__main__":
    unittest.main()
