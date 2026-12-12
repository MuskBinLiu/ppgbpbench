import csv
import json
import tempfile
import unittest
from pathlib import Path

from merge_tables import (CONTRASTS, METHODS, MODELS, PROTOCOLS, direction_counts,
                          index_estimates, input_rows, write_tables)


def aggregates():
    """Construct aggregate cells with no participant, window or clinical data."""
    output = []
    for model in MODELS:
        for protocol, budgets in PROTOCOLS.items():
            for k, (people, windows) in budgets.items():
                for target in ("SBP", "DBP", "Mean"):
                    # Using the same errors for every model makes the intended
                    # directions easy to check: 3 − 3 = 0 and 3 − 4 = −1 mmHg.
                    values = dict(zip(METHODS, (3.0, 3.0, 4.0)))
                    for field, names in (("method", METHODS), ("contrast", CONTRASTS)):
                        for name in names:
                            if field == "method":
                                x = values[name]
                            else:
                                left, right = name.split(" minus ")
                                x = values[left] - values[right]
                            output.append(dict(model=model, protocol=protocol, k=k, target=target,
                                               n_participants=people, n_test_windows=windows,
                                               estimate=x, ci_lower=x - 0.25, ci_upper=x + 0.25,
                                               **{field: name}))
    return output


class TestTables(unittest.TestCase):
    def test_complete_files_order_and_zero_boundaries(self):
        rows = aggregates()
        # The point estimate for FT minus personal mean is zero in this
        # fixture. End its interval at zero to exercise the inclusive boundary.
        for row in rows:
            if row.get("contrast") == "finetune minus personal_mean":
                row["ci_upper"] = 0.0
        # Scramble the natural input order. Output tables should still list
        # the manuscript's model order and contain every expected budget.
        cells = index_estimates(reversed(rows))
        self.assertEqual(direction_counts(cells, "remaining_dates", (1,))["point_ties"], 13)
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "out"
            write_tables(cells, dest)
            for file, n in (("remaining_dates.csv", 78), ("fixed22plus_model_budgets.csv", 65)):
                with (dest / file).open(newline="") as stream:
                    rows = list(csv.DictReader(stream))
                self.assertEqual(len(rows), n)
                self.assertEqual(rows[0]["model"], "resnet1d")
                self.assertEqual(rows[-1]["model"], "mamba2")
            data = json.loads((dest / "comparison_counts.json").read_text())
            self.assertEqual(data["fixed22plus"]["all"]["interval_includes_zero"], 65)
            self.assertEqual(data["remaining_dates"]["all"]["finetune_below_frozen_source"], 78)
            with self.assertRaises(FileExistsError):
                write_tables(cells, dest)

    def test_rejects_missing_duplicate_wrong_counts_and_invalid_intervals(self):
        rows = aggregates()
        # Break one condition at a time: missing cell, duplicate cell,
        # unexpected test-window coverage, or lower bound above upper bound.
        for bad in (rows[:-1], rows + rows[:1], [dict(rows[0], n_test_windows=1)] + rows[1:],
                    [dict(rows[0], ci_lower=99)] + rows[1:]):
            with self.subTest(size=len(bad)), self.assertRaises(ValueError):
                index_estimates(bad)

    def test_rejects_unpaired_difference_or_changed_shared_mean(self):
        # The stored difference must agree with its two method estimates.
        # The personal-mean interval must also match across architectures
        # because it uses the same reference labels and participant draws.
        for name, field, delta in (("finetune minus personal_mean", "estimate", .1),
                                   ("personal_mean", "ci_lower", .1)):
            rows = aggregates()
            selection = [r for r in rows if r["model"] == "mamba2" and r["k"] == 21
                         and r["protocol"] == "fixed22plus" and r.get("method", r.get("contrast")) == name]
            for row in selection:
                row[field] += delta
            with self.subTest(name=name), self.assertRaises(ValueError):
                index_estimates(rows)

    def test_k21_requires_equal_point_estimates_even_with_consistent_contrasts(self):
        rows = aggregates()
        # Shift the method and both of its contrasts together. Their arithmetic
        # stays consistent, isolating the cross-protocol check: after 21 dates
        # of calibration both protocols evaluate the same date-22-onward windows.
        for row in rows:
            if row["model"] == "mamba2" and row["k"] == 21 and row["protocol"] == "fixed22plus":
                if row.get("method") == "finetune" or row.get("contrast", "").startswith("finetune minus"):
                    row["estimate"] += .1
        with self.assertRaisesRegex(ValueError, "same test set"):
            index_estimates(rows)

    def test_original_resnet_field_names_and_paired_scope(self):
        # The earlier ResNet output has different keys for counts and method
        # contrasts. Normalize it only when it records the same paired design.
        data = dict(summary=[], paired_method_differences=[dict(
            aggregation="equal_participant_window_MAE", units="mmHg", resamples=2000,
            pairing="same_participant_budget_and_canonical_window_UID_labels",
            n_test_unique=10, contrast="finetune_minus_personal_mean")])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "example.json"
            path.write_text(json.dumps(data))
            first, = input_rows(path)
            self.assertEqual((first["model"], first["contrast"], first["n_test_windows"]),
                             ("resnet1d", "finetune minus personal_mean", 10))
            data["paired_method_differences"][0]["pairing"] = "independent"
            path.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                input_rows(path)


if __name__ == "__main__":
    unittest.main()
