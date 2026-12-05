"""Synthetic checks for sample-weighted objectives and aggregate-only export."""
from pathlib import Path
import json
import tempfile
import unittest

from loss_ratios import penalty_units, summarize_run


def loss_fixture(root, zero=False):
    tasks = [0., 0.] if zero else [10., 2.]
    weighted = [0., 0.] if zero else [1., 1.]
    ratio = None if zero else 1 / 6
    unit = {'epochs_executed': 2, 'n_fit': 2, 'fitting_keys_sha256': 'synthetic_fit', 'validation_keys_sha256': 'synthetic_val', 'best_epoch': 1, 'fit_cumulative_weighted_to_task_ratio': ratio}
    rows, cumulative_task, cumulative_penalty = [], 0., 0.
    for i, (task, penalty) in enumerate(zip(tasks, weighted), 1):
        cumulative_task += task; cumulative_penalty += penalty
        rows.append(dict(subject_id='synthetic_A', unit='k3', epoch=i, n_objective_samples=2, method='ewc', bn_policy='frozen', later_test_labels_used_for_selection=False,
            fitting_keys_sha256='synthetic_fit', validation_keys_sha256='synthetic_val', task_loss_sum=task, unweighted_penalty_sum=penalty / 2, weighted_penalty_sum=penalty, total_loss_sum=task + penalty,
            task_loss=task / 2, unweighted_penalty=penalty / 4, weighted_penalty=penalty / 2, total_loss=(task + penalty) / 2,
            fit_cumulative_weighted_to_task_ratio=cumulative_penalty / cumulative_task if cumulative_task else None))
    path = root / 'training_losses.jsonl'
    path.write_text(''.join(json.dumps(r) + '\n' for r in rows))
    run = {'config_id': 'synthetic_config', 'config': {'task': 'calibration', 'method': 'ewc', 'bn_policy': 'frozen', 'method_params': {'coefficient': 2.}, 'training': {'epochs': 100}}}
    return path, run, {('synthetic_A', 'k3'): unit}, rows


class ObjectiveTests(unittest.TestCase):
    def test_ratio_of_sums_not_mean_epoch_ratios(self):
        with tempfile.TemporaryDirectory(prefix='synthetic_guard_fixture_') as tmp:
            path, run, completed, _ = loss_fixture(Path(tmp))
            result = penalty_units(path, run, completed)[0]
            self.assertAlmostEqual(result['weighted_to_task_ratio'], 1 / 6)
            self.assertNotAlmostEqual(result['weighted_to_task_ratio'], (.1 + .5) / 2)
            self.assertEqual(result['task_loss_exposure_mean'], 3.)
            self.assertEqual(result['selected_epoch'], 1)
            self.assertEqual(result['epochs_executed'], 2)

    def test_zero_task_ratio_stays_undefined(self):
        with tempfile.TemporaryDirectory(prefix='synthetic_guard_fixture_') as tmp:
            path, run, completed, _ = loss_fixture(Path(tmp), zero=True)
            self.assertIsNone(penalty_units(path, run, completed)[0]['weighted_to_task_ratio'])

    def test_missing_epoch_wrong_coefficient_and_ratio_rejected(self):
        for mode in ('missing', 'coefficient', 'ratio'):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory(prefix='synthetic_guard_fixture_') as tmp:
                path, run, completed, rows = loss_fixture(Path(tmp))
                if mode == 'missing': rows.pop()
                elif mode == 'coefficient': run['config']['method_params']['coefficient'] = 3
                else: rows[-1]['fit_cumulative_weighted_to_task_ratio'] = .3
                path.write_text(''.join(json.dumps(r) + '\n' for r in rows))
                with self.assertRaises(ValueError): penalty_units(path, run, completed)


class SummaryTests(unittest.TestCase):
    def test_summary_uses_all_executed_epochs_and_excludes_fit_identifiers(self):
        for zero in (False, True):
            with self.subTest(zero=zero), tempfile.TemporaryDirectory() as tmp:
                directory = Path(tmp)
                _, run, completed, _ = loss_fixture(directory, zero=zero)
                run.update(status="completed", pilot=False, completed_units=1)
                units = [dict(record, subject_id=subject, unit=unit) for (subject, unit), record in completed.items()]
                (directory / "run_metadata.json").write_text(json.dumps(run), encoding="utf-8")
                (directory / "completed_units.json").write_text(json.dumps(units), encoding="utf-8")
                summary, = summarize_run(directory)
                self.assertEqual(summary["fit_units"], 1)
                self.assertEqual(summary["undefined_ratios"], int(zero))
                self.assertEqual(summary["ratio_median"], None if zero else 1 / 6)
                self.assertNotIn("subject_id", summary)
                self.assertNotIn("synthetic_A", json.dumps(summary))
                (directory / "completed_units.json").write_text(json.dumps(units * 2), encoding="utf-8")
                with self.assertRaises(ValueError):
                    summarize_run(directory)


if __name__ == "__main__":
    unittest.main()
