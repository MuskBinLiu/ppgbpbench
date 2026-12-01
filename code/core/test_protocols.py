"""Focused synthetic checks; never reads the study's raw dataset."""
from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from canonical_manifest import day_split, export
from protocol_io import csv_writer, file_sha256, read_csv, read_json, write_json
from validate_manifests import validate


def fixture(path):
    path.mkdir()
    for filename, sid, dates in [("a1.pkl", "short", range(4)), ("a2.pkl", "short", range(4, 8)), ("b.pkl", "long", range(23))]:
        rows = []
        for day in dates:
            for window in range(4):
                rows.append({"subject_id": sid, "window_id": day * 10 + window, "measure_utc": 1735689600 + day * 86400,
                             "sbp_fix": 110.0 + window, "dbp_fix": 70.0 + window,
                             "ppg_filter_norm": np.linspace(-1, 1, 1000, dtype=np.float32) + 0.01 * window})
        pd.DataFrame(rows).to_pickle(path / filename)


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="ppgbp_protocol_test_")
        self.root = Path(self.tmp.name)
        self.data = self.root / "source"
        fixture(self.data)
        self.out = self.root / "manifest"
        self.meta = export(self.data, self.out, development_size=1, enforce_reference_counts=False)

    def tearDown(self):
        self.tmp.cleanup()

    def test_export_and_independent_validation(self):
        receipt = validate(self.out, verify_source_files=True)
        self.assertEqual(receipt["status"], "passed")
        self.assertEqual(receipt["l86_participants"], 2)
        self.assertEqual(receipt["development_participants"], 1)
        self.assertEqual(receipt["c22_participants"], 1)
        windows = read_csv(self.out / "windows.csv.gz")
        self.assertEqual(len(windows), (8 + 23) * 4)
        c86 = [r for r in windows if r["in_c86"] == "1"]
        self.assertEqual(len(c86), (4 + 23) * 4)
        self.assertEqual(self.meta["development_selection"]["selected_subjects"], ["short"])
        self.assertEqual(self.meta["c22_subjects"], ["long"])

    def test_split_has_no_optimization_rng_dependency(self):
        before = day_split(101, 42, 3, .3)
        np.random.seed(999)
        np.random.random(500)
        after = day_split(101, 42, 3, .3)
        self.assertTrue(np.array_equal(before[0], after[0]))
        self.assertTrue(np.array_equal(before[1], after[1]))
        self.assertEqual(int(after[1].sum()), 30)
        self.assertFalse((after[0] & after[1]).any())

    def test_fixed22plus_reuses_fit_and_holds_same_tests(self):
        rows = read_csv(self.out / "rq3_membership.csv.gz")
        groups = {}
        for row in rows:
            groups.setdefault((row["protocol"], row["subject_id"], int(row["k"]), row["role"]), []).append(row["window_uid"])
        fixed = [groups[("fixed22plus", "long", k, "test")] for k in [1, 3, 7, 14, 21]]
        self.assertTrue(all(ids == fixed[0] for ids in fixed))
        for k in [1, 3, 7, 14, 21]:
            for role in ["fit", "validation"]:
                self.assertEqual(groups.get(("fixed22plus", "long", k, role), []), groups.get(("remaining_dates", "long", k, role), []))

    def test_future_label_membership_rejected_even_if_file_hash_updated(self):
        path = self.out / "rq3_membership.csv.gz"
        rows = read_csv(path)
        for row in rows:
            if row["protocol"] == "fixed22plus" and row["role"] == "test":
                row["role"] = "fit"
                break
        with csv_writer(path, list(rows[0])) as writer:
            writer.writerows(rows)
        meta = read_json(self.out / "manifest_metadata.json")
        meta["artifacts"][path.name]["sha256"] = file_sha256(path)
        write_json(self.out / "manifest_metadata.json", meta)
        with self.assertRaises(AssertionError):
            validate(self.out)

    def test_changed_source_and_frozen_overwrite_rejected(self):
        with self.assertRaises(FileExistsError):
            export(self.data, self.out, development_size=1, enforce_reference_counts=False)
        (self.data / "b.pkl").write_bytes(b"changed source")
        with self.assertRaises(AssertionError):
            validate(self.out, verify_source_files=True)

    def test_index_branch_change_rejected(self):
        write_json(self.data / "_dataset_index.json", {})
        with self.assertRaisesRegex(ValueError, "Index exists"):
            export(self.data, self.root / "new_manifest", development_size=1, enforce_reference_counts=False)


if __name__ == "__main__":
    unittest.main()
