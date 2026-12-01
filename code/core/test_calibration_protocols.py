"""CPU tests for calibration control and shared prepared-source identity."""
from __future__ import annotations

import tempfile
import unittest
import json
from collections import defaultdict
from unittest.mock import patch
from types import SimpleNamespace
import sys
from pathlib import Path

import numpy as np

from canonical_manifest import export
from manifest_data import subject_arrays
from protocol_io import read_csv, read_json, write_json, csv_writer, file_sha256, keys_sha256
from revision_model_factory import FACTORIES
from run_calibration_ft import StoppingRule, fit_seed
from test_protocols import fixture


def fake_prediction_ledger(manifest, output):
    """Synthetic ledger tests the auditor; it is not a model experiment."""
    from run_calibration_ft import PRED_FIELDS, METRIC_FIELDS
    output.mkdir()
    windows = {r["window_uid"]: r for r in read_csv(manifest / "windows.csv.gz")}
    members = defaultdict(lambda: defaultdict(list))
    for row in read_csv(manifest / "rq3_membership.csv.gz"):
        if row["subject_id"] == "long" and int(row["k"]) in [1, 3]:
            members[(row["protocol"], int(row["k"]))][row["role"]].append(row["window_uid"])
    fits = []
    metric_rows = []
    loss_rows = []
    for k in [1, 3]:
        roles = members[("remaining_dates", k)]
        fits.append({"subject_id": "long", "k": k, "effective_fit_seed": fit_seed(42, "long", k), "n_fit": len(roles["fit"]),
                     "n_validation": len(roles.get("validation", [])), "fit_keys_sha256": keys_sha256(roles["fit"]),
                     "validation_keys_sha256": keys_sha256(roles.get("validation", [])), "epochs_executed": 2, "best_epoch": 2,
                     "test_protocols": {protocol: {"test_keys_sha256": keys_sha256(members[(protocol, k)]["test"])} for protocol in ["remaining_dates", "fixed22plus"]}})
        for epoch in [1, 2]:
            loss_rows.append({"subject_id": "long", "k": k, "epoch": epoch, "validation_mae": 6 - epoch if k > 1 else None,
                              "improved": k > 1, "stopping": False, "later_test_labels_used_for_selection": False})
    with csv_writer(output / "predictions.csv.gz", PRED_FIELDS) as writer:
        for (protocol, k), roles in members.items():
            personal = np.asarray([[float(windows[u]["sbp"]), float(windows[u]["dbp"])] for u in roles["fit"] + roles.get("validation", [])], dtype=np.float32).astype(np.float64).mean(axis=0)
            for method, constant in [("personal_mean", personal), ("frozen_source", np.asarray([100., 60.])), ("finetune", np.asarray([112., 72.]))]:
                targets = np.asarray([[float(windows[u]["sbp"]), float(windows[u]["dbp"])] for u in roles["test"]], dtype=np.float32).astype(np.float64)
                error = np.abs(targets - constant)
                metric_rows.append({"run_id": "synthetic", "model": "resnet1d", "method": method, "protocol": protocol, "cohort": "C86",
                    "subject_id": "long", "k": k, "optimization_seed": 42, "n_fit": len(roles["fit"]), "n_validation": len(roles.get("validation", [])),
                    "n_test": len(roles["test"]), "fit_keys_sha256": keys_sha256(roles["fit"]), "validation_keys_sha256": keys_sha256(roles.get("validation", [])),
                    "test_keys_sha256": keys_sha256(roles["test"]), "sbp_mae": float(error[:, 0].mean()), "dbp_mae": float(error[:, 1].mean()),
                    "mean_mae": float(error.mean()), "sbp_sum_abs_error": float(error[:, 0].sum()), "dbp_sum_abs_error": float(error[:, 1].sum()),
                    "best_epoch": 2 if method == "finetune" else "", "epochs_executed": 2 if method == "finetune" else ""})
                for i, uid in enumerate(roles["test"]):
                    win = windows[uid]
                    writer.writerow({"run_id": "synthetic", "model": "resnet1d", "method": method, "protocol": protocol, "cohort": "C86",
                        "subject_id": "long", "k": k, "optimization_seed": 42, "effective_fit_seed": fit_seed(42, "long", k), "window_uid": uid,
                        "recorded_date": win["recorded_date"], "reference_event_id": "", "label_available_time": "",
                        "sbp": targets[i, 0], "dbp": targets[i, 1], "sbp_pred": constant[0], "dbp_pred": constant[1]})
    with csv_writer(output / "participant_k_metrics.csv", METRIC_FIELDS) as writer:
        writer.writerows(metric_rows)
    write_json(output / "completed_fits.json", fits)
    (output / "training_losses.jsonl").write_text("".join(json.dumps(r) + "\n" for r in loss_rows), encoding="utf-8")
    run = {"status": "completed", "same_fit_used_for_both_test_protocols": True, "run_id": "synthetic", "pilot": True,
           "canonical_manifest_sha256": file_sha256(manifest / "manifest_metadata.json"), "participants": ["long"], "k_values": [1, 3],
           "model": {"name": "resnet1d"}, "cohort": "C86", "optimization_seed": 42, "completed_fits": 2,
           "config": {"calibration_scaling": {"training": {"early_stopping": {}}}}}
    run["output_hashes"] = {name: file_sha256(output / name) for name in ["predictions.csv.gz", "participant_k_metrics.csv", "completed_fits.json", "training_losses.jsonl"]}
    write_json(output / "run_metadata.json", run)


class CalibrationTests(unittest.TestCase):
    def test_min_delta_and_patience_use_validation_only(self):
        rule = StoppingRule(patience=2, min_delta=.005, min_epochs=1)
        self.assertEqual(rule.observe(1, 5.0), (True, False))
        self.assertEqual(rule.observe(2, 4.998), (False, False))
        self.assertEqual(rule.observe(3, 4.997), (False, True))
        self.assertEqual(rule.best_epoch, 1)
        self.assertEqual(rule.observe(4, 4.99), (True, False))
        self.assertEqual(rule.best_epoch, 4)

    def test_optimization_fit_seed_does_not_define_split(self):
        self.assertEqual(fit_seed(42, "x", 1), fit_seed(42, "x", 1))
        self.assertNotEqual(fit_seed(42, "x", 1), fit_seed(43, "x", 1))
        self.assertNotEqual(fit_seed(42, "x", 1), fit_seed(42, "x", 3))
        self.assertEqual(len(FACTORIES), 13)

    def test_factory_keeps_src_before_tsl_package(self):
        from revision_model_factory import build_model
        previous = list(sys.path)
        try:
            with patch("revision_model_factory.importlib.import_module", return_value=SimpleNamespace(build_resnet1d=lambda params: params)):
                result = build_model("/synthetic/repo", {"name": "resnet1d", "params": {"checked": True}})
                self.assertEqual(result, {"checked": True})
                self.assertLess(sys.path.index(str(Path('/synthetic/repo/src'))), sys.path.index(str(Path('/synthetic/repo/Time-Series-Library'))))
        finally:
            sys.path[:] = previous

    def test_prepared_array_loader_honors_c86_row_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "source"
            fixture(data)
            output = root / "manifest"
            export(data, output, development_size=1, enforce_reference_counts=False)
            rows = [r for r in read_csv(output / "windows.csv.gz") if r["subject_id"] == "short" and r["in_c86"] == "1"]
            selected, x, y = subject_arrays(rows, data, "c86_position")
            self.assertEqual(x.shape, (16, 1, 1000))
            self.assertEqual(y.shape, (16, 2))
            self.assertEqual({r["source_file_name"] for r in selected}, {"a2.pkl"})
            self.assertEqual(x.dtype, np.float32)
            self.assertTrue(np.allclose(y[0], [110, 70]))
            rows[0]["sbp"] = "111"
            with self.assertRaisesRegex(ValueError, "identity mismatch"):
                subject_arrays(rows, data, "c86_position")

    def test_calibration_auditor_and_fixed_prediction_reuse(self):
        from audit_calibration_run import audit
        from run_calibration_ft import PRED_FIELDS, METRIC_FIELDS
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source"
            fixture(source)
            manifest, output = root / "manifest", root / "run"
            export(source, manifest, development_size=1, enforce_reference_counts=False)
            fake_prediction_ledger(manifest, output)
            self.assertEqual(audit(manifest, output)["status"], "passed")
            predictions = read_csv(output / "predictions.csv.gz")
            changed_group = None
            for row in predictions:
                if row["protocol"] == "fixed22plus" and row["method"] == "finetune":
                    row["sbp_pred"] = str(float(row["sbp_pred"]) + 1)
                    changed_group = (row["protocol"], row["k"], row["method"])
                    break
            with csv_writer(output / "predictions.csv.gz", PRED_FIELDS) as writer:
                writer.writerows(predictions)
            metric_rows = read_csv(output / "participant_k_metrics.csv")
            subset = [r for r in predictions if (r["protocol"], r["k"], r["method"]) == changed_group]
            errors = np.abs(np.asarray([[float(r["sbp_pred"]), float(r["dbp_pred"])] for r in subset]) - np.asarray([[float(r["sbp"]), float(r["dbp"])] for r in subset]))
            for row in metric_rows:
                if (row["protocol"], row["k"], row["method"]) == changed_group:
                    row.update({"sbp_mae": errors[:, 0].mean(), "dbp_mae": errors[:, 1].mean(), "mean_mae": errors.mean(),
                                "sbp_sum_abs_error": errors[:, 0].sum(), "dbp_sum_abs_error": errors[:, 1].sum()})
            with csv_writer(output / "participant_k_metrics.csv", METRIC_FIELDS) as writer:
                writer.writerows(metric_rows)
            run = read_json(output / "run_metadata.json")
            for name in run["output_hashes"]:
                run["output_hashes"][name] = file_sha256(output / name)
            write_json(output / "run_metadata.json", run)
            # Even after hashes/metrics are updated, a second differing forward pass is rejected.
            with self.assertRaises(AssertionError):
                audit(manifest, output)


if __name__ == "__main__":
    unittest.main()
