"""Synthetic checks of the recovered-fit reconciliation. No study data required."""
import copy
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

import verify_fedformer as recovery


class FitRecoveryTests(unittest.TestCase):
    def test_partition_requires_disjoint_complete_source_units(self):
        saved = {("example-a", 1), ("example-a", 3)}
        pending = {("example-b", 1)}
        expected = saved | pending
        recovery.check_partition(saved, pending, [saved, pending], expected)
        for units in ([saved], [saved, pending, pending], [expected]):
            with self.subTest(units=units), self.assertRaises(ValueError):
                recovery.check_partition(saved, pending, units, expected)
        with self.assertRaises(ValueError):
            recovery.fit_keys([("example-a", 1), ("example-a", "1")])

    def test_ordered_csv_derivation_only_changes_run_id(self):
        sources = [dict(run_id="first", window_uid="example-x", sbp_pred="100.50"),
                   dict(run_id="second", window_uid="example-y", sbp_pred="102.25")]
        derived = [dict(row, run_id="joined") for row in sources]
        recovery.compare_rows(iter(derived), iter(sources), "joined", 2)
        for altered in (derived[:1], derived[::-1], derived + derived[1:],
                        [dict(derived[0], sbp_pred="100.5"), derived[1]],
                        [dict(derived[0], run_id="other"), derived[1]]):
            with self.subTest(altered=altered), self.assertRaises(ValueError):
                recovery.compare_rows(altered, sources, "joined", 2)

    def test_audit_binds_fit_identity_and_all_source_bytes(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            plan = {"canonical_manifest_sha256": "example-manifest", "checkpoint_sha256": "example-checkpoint",
                    "config_sha256": "example-config", "construction_seed": 42, "inference_seed": 42,
                    "optimization_seed": 42, "implementation_sha256": {n: "sample" for n in recovery.RUN_CODE}}
            for name in recovery.OUTPUTS:
                (root / name).write_bytes(b"")
            (root / "completed_fits.json").write_text(json.dumps([
                {"subject_id": "example", "k": 3, "epochs_executed": 21, "n_validation": 1}]))
            log = [json.dumps({"subject_id": "example", "k": 3, "epoch": i, "stopping": i == 21})
                   for i in range(1, 22)]
            (root / "training_losses.jsonl").write_text("\n".join(log) + "\n")
            metadata = root / "run_metadata.json"
            run = dict(plan, status="completed", pilot=False, cohort="C86", model={"name": recovery.MODEL},
                       run_id="example-unit", completed_fits=1, same_fit_used_for_both_test_protocols=True,
                       epochs_limit=100, output_hashes={n: recovery.file_sha256(root / n) for n in recovery.OUTPUTS})
            metadata.write_text(json.dumps(run))
            audit = root / "audit.json"
            audit.write_text(json.dumps(dict(status="passed", pilot=False, run_id=run["run_id"],
                                              run_metadata_sha256=recovery.file_sha256(metadata),
                                              canonical_manifest_sha256=plan["canonical_manifest_sha256"],
                                              completed_personal_fits=1)))
            keys = {("example", 3)}
            self.assertEqual(recovery.checked_run(root, audit, keys, plan), run)
            with self.assertRaises(ValueError):
                recovery.checked_run(root, audit, {("different", 1)}, plan)
            (root / "training_losses.jsonl").write_bytes(b"changed")
            with self.assertRaises(ValueError):
                recovery.checked_run(root, audit, keys, plan)

    def test_metrics_bind_test_identity_and_method_inventory(self):
        group = ("remaining_dates", "example", 1)
        groups = {group: (1, recovery.keys_sha256(["example-window"]))}
        template = dict(protocol=group[0], subject_id=group[1], k="1", model=recovery.MODEL,
                        run_id="joined", optimization_seed="42", n_test="1", test_keys_sha256=groups[group][1],
                        sbp_mae="2.0", dbp_mae="4.0", mean_mae="3.0")
        rows = [dict(template, method=method) for method in recovery.METHODS]
        values = recovery.load_metrics(rows, groups, recovery.MODEL, "joined")
        np.testing.assert_equal(values[(*group, "personal_mean")], [2.0, 4.0, 3.0])
        for changed in (rows[:-1], rows + rows[:1],
                        [dict(rows[0], test_keys_sha256="wrong")] + rows[1:],
                        [dict(rows[0], mean_mae="100.0")] + rows[1:]):
            with self.assertRaises(ValueError):
                recovery.load_metrics(changed, groups, recovery.MODEL, "joined")

    def test_personal_means_must_match_within_each_fit(self):
        first = ("remaining_dates", "example-a", 1, "personal_mean")
        second = ("remaining_dates", "example-b", 1, "personal_mean")
        baseline = {first: np.array([1., 3., 2.]), second: np.array([3., 1., 2.])}
        recovery.compare_personal(baseline, copy.deepcopy(baseline))
        with self.assertRaises(ValueError):
            recovery.compare_personal(baseline, {first: baseline[second], second: baseline[first]})


if __name__ == "__main__":
    unittest.main()
