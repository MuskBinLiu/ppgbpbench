import csv
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from datetime import datetime, timezone

SCRIPT = Path(__file__).with_name("audit.py")

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def digest(keys):
    return hashlib.sha256(json.dumps(keys, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()

def csv_write(path, rows):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "wt", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def json_write(p, value):
    p.write_text(json.dumps(value), encoding="utf-8")

class CoverageTest(unittest.TestCase):
    def test_counts_and_prediction_sequence_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest, run, out = root / "manifest", root / "run", root / "run" / "full_run"
            manifest.mkdir(); out.mkdir(parents=True)
            dates = {1: "2020-01-01", 2: "2020-01-02", 3: "2020-01-03", 4: "2020-01-04", 5: "2020-01-06"}
            specs = [("c1", 1, 0, "calibration"), ("c2", 2, 0, "calibration"), ("c3", 3, 0, "calibration"),
                     ("u4", 4, 0, "train"), ("t4a", 4, 0, "test"), ("t4b", 4, 1, "test"),
                     ("u5", 5, 0, "train"), ("t5", 5, 0, "test")]
            windows, membership = [], []
            for uid, day, hour, role in specs:
                timestamp = int(datetime.fromisoformat(dates[day]).replace(tzinfo=timezone.utc).timestamp()) + 3600 * hour
                windows.append(dict(window_uid=uid, subject_id="synthetic", l86_date_index=day, recorded_date=dates[day], source_measure_utc=timestamp))
                membership.append(dict(window_uid=uid, subject_id="synthetic", date_index=day, recorded_date=dates[day], role=role))
            csv_write(manifest / "windows.csv.gz", windows)
            csv_write(manifest / "rq4_membership.csv.gz", membership)
            tests = [["t4a", "t4b"], ["t5"]]
            csv_write(manifest / "rq4_steps.csv", [dict(subject_id="synthetic", day_index=j, recorded_date=dates[j+3], test_keys_sha256=digest(tests[j-1]), n_test=len(tests[j-1])) for j in (1, 2)])
            json_write(manifest / "manifest_metadata.json", {"synthetic": True})
            events, predictions = [], []
            for j, prior in [(1, ["c1", "c2", "c3"]), (2, ["c1", "c2", "c3", "u4"])]:
                shared = dict(subject_id="synthetic", day_index=j)
                events.extend([dict(shared, event="pre_update_predictions_locked", state_sha256="s"+str(j-1), current_date_labels_used_for_model_fitting=False, prior_training_keys_sha256=digest(prior), test_keys_sha256=digest(tests[j-1])),
                               dict(shared, event="update_begin"), dict(shared, event="post_update_predictions_locked", state_sha256="s"+str(j), test_keys_sha256=digest(tests[j-1]))])
                for phase in ("pre_update", "post_update"):
                    predictions.extend(dict(shared, method="resnet_ft", phase=phase, window_uid=key) for key in tests[j-1])
            (out / "events.jsonl").write_text("".join(json.dumps(x)+"\n" for x in events), encoding="utf-8")
            csv_write(out / "predictions.csv.gz", predictions)
            def seal():
                json_write(out / "run_metadata.json", dict(status="completed", pilot=False, canonical_manifest_sha256=sha(manifest / "manifest_metadata.json"), output_hashes={name: sha(out / name) for name in ("events.jsonl", "predictions.csv.gz")}))
                json_write(run / "full_audit.json", dict(status="passed", canonical_manifest_sha256=sha(manifest / "manifest_metadata.json"), run_metadata_sha256=sha(out / "run_metadata.json")))
            seal()
            receipt = root / "receipt.json"
            command = [sys.executable, str(SCRIPT), "--manifest", str(manifest), "--run", str(run), "--receipt", str(receipt), "--expected-windows", "8", "--expected-steps", "2"]
            result = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            summary = json.loads(receipt.read_text(encoding="utf-8"))["coverage"]
            for name, retained, total in [("all_steps_pre_update", 3, 3), ("all_steps_post_update", 1, 3), ("next_prepared_day_pre_update", 2, 2), ("next_prepared_day_post_update", 1, 2)]:
                self.assertEqual((summary[name]["retained_test_windows"], summary[name]["original_test_windows"]), (retained, total))
            self.assertEqual(summary["all_steps_post_update"]["subject_prepared_time_groups"], 1)
            predictions[0]["window_uid"] = "t4b"
            csv_write(out / "predictions.csv.gz", predictions)
            seal()
            result = subprocess.run(command, capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0, "resealed but incorrect prediction sequence must fail")
            optimized = subprocess.run([sys.executable, "-O", *command[1:]], capture_output=True, text=True)
            self.assertNotEqual(optimized.returncode, 0, "optimized execution must not disable checks")

if __name__ == "__main__":
    unittest.main()
