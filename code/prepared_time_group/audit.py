"""Reproduce aggregate FT prepared-record-time-group coverage.

This does not identify raw recordings, sessions, or reference events. It only
compares subject plus prepared source_measure_utc to all previously used
individualization keys (and current update keys for post-update predictions).
No participant identifiers or actual times are written or printed.
"""
import argparse
from collections import defaultdict
from datetime import date, datetime, timezone
from pathlib import Path
import csv
import gzip
import hashlib
import json



def file_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def keys_sha(keys):
    data = json.dumps(keys, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(data.encode()).hexdigest()


def read_csv(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    if not __debug__:
        raise RuntimeError("Do not use Python optimization: audit checks use assert")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True, help="directory containing canonical manifest files")
    parser.add_argument("--run", type=Path, required=True, help="directory containing full_audit.json and full_run/")
    parser.add_argument("--receipt", type=Path, required=True, help="aggregate JSON output in an authorized location")
    parser.add_argument("--expected-windows", type=int, default=208734)
    parser.add_argument("--expected-steps", type=int, default=1862)
    args = parser.parse_args()
    manifest, run, output = args.manifest, args.run, args.run / "full_run"
    protected_inputs = [manifest / name for name in ("manifest_metadata.json", "windows.csv.gz", "rq4_membership.csv.gz", "rq4_steps.csv")]
    protected_inputs += [run / "full_audit.json", output / "run_metadata.json", output / "predictions.csv.gz", output / "events.jsonl", Path(__file__)]
    if args.receipt.resolve() in {path.resolve() for path in protected_inputs}:
        parser.error("Receipt must not overwrite an input or this script")
    metadata = json.loads((output / "run_metadata.json").read_text(encoding="utf-8"))
    audit = json.loads((run / "full_audit.json").read_text(encoding="utf-8"))
    assert metadata["status"] == "completed" and metadata["pilot"] is False
    assert audit["status"] == "passed"
    assert audit["run_metadata_sha256"] == file_sha(output / "run_metadata.json")
    assert metadata["canonical_manifest_sha256"] == file_sha(manifest / "manifest_metadata.json") == audit["canonical_manifest_sha256"]
    for name, digest in metadata["output_hashes"].items():
        path = (output / name).resolve()
        try:
            path.relative_to(output.resolve())
        except ValueError:
            raise ValueError("output hash entry escapes run directory")
        if args.receipt.resolve() == path:
            parser.error("Receipt must not overwrite a hashed run output")
        assert file_sha(path) == digest

    windows = read_csv(manifest / "windows.csv.gz")
    by_uid = {row["window_uid"]: row for row in windows}
    assert len(by_uid) == len(windows) == args.expected_windows
    roles = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    days = defaultdict(dict)
    for row in windows:
        subject, index, day = row["subject_id"], int(row["l86_date_index"]), row["recorded_date"]
        assert datetime.fromtimestamp(float(row["source_measure_utc"]), timezone.utc).date().isoformat() == day
        if index in days[subject]:
            assert days[subject][index] == day
        days[subject][index] = day
    for row in read_csv(manifest / "rq4_membership.csv.gz"):
        subject, index, key = row["subject_id"], int(row["date_index"]), row["window_uid"]
        assert by_uid[key]["subject_id"] == subject and by_uid[key]["recorded_date"] == row["recorded_date"]
        roles[subject][index][row["role"]].append(key)
    steps = read_csv(manifest / "rq4_steps.csv")
    assert len(steps) == args.expected_steps
    events = defaultdict(list)
    for line in (output / "events.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        events[(row["subject_id"], int(row["day_index"]))].append(row)

    results = defaultdict(lambda: {"subjects": set(), "steps": set(), "groups": set(), "retained": 0, "total": 0})
    expected_predictions = {}
    for step in steps:
        subject, j = step["subject_id"], int(step["day_index"])
        # The first three recorded dates initialize the model. Update step 1
        # therefore corresponds to recorded date 4, even if calendar dates have gaps.
        index = j + 3
        assert step["recorded_date"] == days[subject][index]
        ev = events[(subject, j)]
        names = [item["event"] for item in ev]
        a, b, c = (names.index(name) for name in ("pre_update_predictions_locked", "update_begin", "post_update_predictions_locked"))
        assert a < b < c
        pre, post = ev[a], ev[c]
        assert pre["current_date_labels_used_for_model_fitting"] is False
        prior = []
        for previous in range(1, index):
            prior.extend(roles[subject][previous].get("calibration" if previous <= 3 else "train", []))
        assert prior and keys_sha(prior) == pre["prior_training_keys_sha256"]
        test = roles[subject][index].get("test", [])
        current = roles[subject][index].get("train", [])
        assert keys_sha(test) == pre["test_keys_sha256"] == post["test_keys_sha256"] == step["test_keys_sha256"]
        assert len(test) == int(step["n_test"])
        assert not (set(test) & (set(prior) | set(current)))
        if j > 1:
            prior_post = [e for e in events[(subject, j - 1)] if e["event"] == "post_update_predictions_locked"]
            assert len(prior_post) == 1 and prior_post[0]["state_sha256"] == pre["state_sha256"]
        # Different window IDs can share a prepared measurement timestamp. Before
        # the update, compare test times with earlier fits. After the update,
        # include the current date’s training windows in that comparison.
        prior_times = {by_uid[key]["source_measure_utc"] for key in prior}
        post_times = prior_times | {by_uid[key]["source_measure_utc"] for key in current}
        gap = (date.fromisoformat(days[subject][index]) - date.fromisoformat(days[subject][index - 1])).days
        assert gap >= 1
        for phase, fit_times in (("pre_update", prior_times), ("post_update", post_times)):
            expected_predictions[(subject, j, phase)] = test
            subsets = ("all_steps", "next_prepared_day") if gap == 1 else ("all_steps",)
            for subset in subsets:
                result = results[(subset, phase)]
                result["total"] += len(test)
                for key in test:
                    source_time = by_uid[key]["source_measure_utc"]
                    # Count windows whose prepared timestamp is new to this patient’s fit
                    # history. The set counts distinct groups even if several windows survive.
                    if source_time not in fit_times:
                        result["subjects"].add(subject)
                        result["steps"].add((subject, j))
                        result["groups"].add((subject, source_time))
                        result["retained"] += 1

    predictions = defaultdict(list)
    for row in read_csv(output / "predictions.csv.gz"):
        if row["method"] == "resnet_ft" and row["phase"] in ("pre_update", "post_update"):
            predictions[(row["subject_id"], int(row["day_index"]), row["phase"])].append(row["window_uid"])
    assert set(predictions) == set(expected_predictions)
    assert all(keys == expected_predictions[key] for key, keys in predictions.items())

    summary = {}
    for (subset, phase), result in sorted(results.items()):
        summary[f"{subset}_{phase}"] = {
            "participants": len(result["subjects"]), "participant_dates": len(result["steps"]),
            "subject_prepared_time_groups": len(result["groups"]),
            "retained_test_windows": result["retained"], "original_test_windows": result["total"],
        }
    inputs = [manifest / name for name in ("manifest_metadata.json", "windows.csv.gz", "rq4_membership.csv.gz", "rq4_steps.csv")]
    inputs += [run / "full_audit.json", output / "run_metadata.json", output / "predictions.csv.gz", output / "events.jsonl"]
    receipt = {
        "schema": "ppgbpbench.prepared-time-group-ft-coverage.v1",
        "status": "input_checks_passed",
        "expected_windows": args.expected_windows, "expected_steps": args.expected_steps,
        "scope": "Retrospective ResNet FT replay only; prepared subject and source_measure_utc groups are not verified raw recording sessions or cuff events.",
        "method": "For each step reconstruct all prior three-date calibration and subsequent train keys; add current train keys post-update; retain test windows whose prepared timestamp is absent from that subject's accumulated fitting keys. Compare full saved ResNet FT prediction key sequences.",
        "checks": {"steps": len(steps), "prediction_step_phases": len(predictions), "prior_training_hashes": True, "test_hashes": True, "previous_model_state_chain": True, "run_and_output_hashes": True, "prepared_date_derived_from_source_measure_utc": True},
        "coverage": summary,
        "limits": [
            "The pre-update result is structural: prepared dates derive from the same timestamp, so prior dates cannot share that timestamp.",
            "Coverage does not establish a valid sample for performance inference.",
            "A prepared time group is not evidence of physical recording or session independence, independent reference events, prospective evaluation, or true acquisition time.",
            "The FT runner has no individualization validation/early stopping; the source checkpoint's complete training, selection and identity history has not been independently established.",
            "Raw-waveform audit retained aggregate candidate matches, not an exhaustive per-window raw-file mapping; cross-file signal reuse or same-session multiple files cannot be excluded.",
        ],
        "input_sha256": {f"input_{index + 1}": file_sha(path) for index, path in enumerate(inputs)},
        "script_sha256": file_sha(Path(__file__)),
    }
    args.receipt.write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": receipt["status"], "checks": receipt["checks"], "coverage": summary}, indent=2))


if __name__ == "__main__":
    main()
