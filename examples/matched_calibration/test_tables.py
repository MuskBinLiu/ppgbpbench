"""Verify that the public model summaries reproduce the archived manuscript CSVs."""

import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


EXAMPLE = Path(__file__).resolve().parent
REPOSITORY = EXAMPLE.parent.parent
BUILDER = REPOSITORY / "code" / "calibration_statistics_complete" / "merge_tables.py"
EXPECTED = {
    "remaining_dates.csv": "daed8cb9ce6fde73e420626a20299eae60e2d16aa5d875abf95ce95721152036",
    "fixed22plus_model_budgets.csv": "a435af531bd53e383a085a5664b7b948a3addedd007caebbf0c8f508341d6151",
}


class CalibrationTableTests(unittest.TestCase):
    def test_public_summaries_reproduce_both_tables(self):
        with tempfile.TemporaryDirectory() as scratch:
            output = Path(scratch) / "tables"
            # Invoke the reader-facing command. Exact file hashes check values,
            # row ordering, numeric formatting, and the original CSV headers.
            subprocess.run(
                [sys.executable, str(BUILDER), "--output", str(output),
                 str(EXAMPLE / "model_estimates.json")],
                check=True,
            )
            for name, expected_hash in EXPECTED.items():
                with self.subTest(table=name):
                    digest = hashlib.sha256((output / name).read_bytes()).hexdigest()
                    self.assertEqual(digest, expected_hash)


if __name__ == "__main__":
    unittest.main()
