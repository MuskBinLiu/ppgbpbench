"""CPU-only independent prediction-key, baseline and event-order audit."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from protocol_io import file_sha256, iter_csv, keys_sha256, read_csv, read_json, write_json


def audit(manifest_dir, run_dir):
    manifest_dir, run_dir = Path(manifest_dir), Path(run_dir)
    meta = read_json(manifest_dir / "manifest_metadata.json")
    run = read_json(run_dir / "run_metadata.json")
    assert run["status"] == "completed"
    assert run["canonical_manifest_sha256"] == file_sha256(manifest_dir / "manifest_metadata.json")
    for name, digest in run["output_hashes"].items():
        assert file_sha256(run_dir / name) == digest, name
    windows = {r["window_uid"]: r for r in iter_csv(manifest_dir / "windows.csv.gz")}
    membership = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for r in iter_csv(manifest_dir / "rq4_membership.csv.gz"):
        membership[r["subject_id"]][int(r["date_index"])][r["role"]].append(r["window_uid"])
    steps = {(r["subject_id"], int(r["day_index"])): r for r in read_csv(manifest_dir / "rq4_steps.csv")}
    groups = defaultdict(list)
    prediction_rows = 0
    for r in iter_csv(run_dir / "predictions.csv.gz"):
        assert r["run_id"] == run["run_id"]
        assert int(r["optimization_seed"]) == run["optimization_seed"]
        key = (r["subject_id"], int(r["day_index"]), r["phase"], r["method"])
        win = windows[r["window_uid"]]
        assert r["subject_id"] == win["subject_id"] and r["recorded_date"] == win["recorded_date"]
        assert int(r["split_seed"]) == int(steps[key[:2]]["split_seed"])
        for bp in ["sbp", "dbp"]:
            assert float(r[bp]) == float(np.float32(float(win[bp])))
            assert np.isfinite(float(r[bp + "_pred"]))
        assert r.get("reference_event_id", "") == win["reference_event_id"]
        assert r.get("label_available_time", "") == win["label_available_time"]
        groups[key].append(r)
        prediction_rows += 1
    metrics = {(r["subject_id"], int(r["day_index"]), r["phase"], r["method"]): r
               for r in read_csv(run_dir / "participant_date_metrics.csv")}
    assert set(groups) == set(metrics)
    for key, rows in groups.items():
        uids = [r["window_uid"] for r in rows]
        assert len(uids) == len(set(uids))
        expected = steps[key[:2]]
        assert keys_sha256(uids) == expected["test_keys_sha256"] == metrics[key]["test_keys_sha256"]
        assert len(uids) == int(expected["n_test"]) == int(metrics[key]["n_test"])
        targets = np.asarray([[float(r["sbp"]), float(r["dbp"])] for r in rows])
        predicted = np.asarray([[float(r["sbp_pred"]), float(r["dbp_pred"])] for r in rows])
        error = np.abs(predicted - targets)
        assert np.allclose([error[:, 0].mean(), error[:, 1].mean(), error.mean()],
                           [float(metrics[key][name]) for name in ["sbp_mae", "dbp_mae", "mean_mae"]], rtol=0, atol=1e-10)
    event_order = defaultdict(list)
    with (run_dir / "events.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            e = json.loads(line)
            if e["event"] in ["pre_update_predictions_locked", "update_begin", "post_update_predictions_locked"]:
                event_order[(e["subject_id"], int(e["day_index"]))].append(e["event"])
                assert e.get("test_keys_sha256", steps[(e["subject_id"], int(e["day_index"]))]["test_keys_sha256"]) == steps[(e["subject_id"], int(e["day_index"]))]["test_keys_sha256"]
    checked_steps = sorted({key[:2] for key in groups})
    for sid, j in checked_steps:
        assert event_order[(sid, j)] == ["pre_update_predictions_locked", "update_begin", "post_update_predictions_locked"]
        for phase in ["pre_update", "post_update"]:
            assert (sid, j, phase, "resnet_ft") in groups
        date_index = j + meta["protocol"]["calibration_days"]
        days = membership[sid]
        calibration = [uid for i in sorted(days) if i <= meta["protocol"]["calibration_days"] for uid in days[i]["calibration"]]
        past = calibration + [uid for i in sorted(days) if meta["protocol"]["calibration_days"] < i < date_index for uid in days[i].get("train", [])]
        latest = days[date_index - 1].get("train", days[date_index - 1].get("calibration", []))
        for phase, method, keys in [("pre_update", "history_train_mean", past),
                                    ("pre_update", "initial_calibration_mean", calibration),
                                    ("pre_update", "latest_labelled_date_mean", latest),
                                    ("post_update", "same_date_train_mean", days[date_index].get("train", []))]:
            if not keys:
                assert (sid, j, phase, method) not in groups
                continue
            expected_mean = np.asarray([[float(windows[uid]["sbp"]), float(windows[uid]["dbp"])] for uid in keys], dtype=np.float32).astype(np.float64).mean(axis=0)
            rows = groups[(sid, j, phase, method)]
            assert np.allclose([[float(r["sbp_pred"]), float(r["dbp_pred"])] for r in rows], expected_mean, rtol=0, atol=1e-10)
    return {"schema": "ppgbpbench.ft-prepost-audit.v1", "status": "passed", "run_id": run["run_id"], "pilot": run["pilot"],
            "canonical_manifest_sha256": run["canonical_manifest_sha256"], "run_metadata_sha256": file_sha256(run_dir / "run_metadata.json"),
            "prediction_rows": prediction_rows, "participant_date_records": len(checked_steps), "paired_prediction_groups": len(groups),
            "checks": ["current-run canonical test keys and target labels", "pre/post model coverage", "prediction-to-metric recomputation", "logical pre/update/post event order", "constant baselines use only the specified label histories", "fixed split seeds distinct from optimization seed"],
            "not_established": ["historical old test identities", "raw-sample or independent-cuff disjointness", "clinical prospective validity", "actual cuff label availability"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-dir", required=True)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--receipt", required=True)
    args = parser.parse_args()
    result = audit(args.manifest_dir, args.run_dir)
    write_json(args.receipt, result)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
