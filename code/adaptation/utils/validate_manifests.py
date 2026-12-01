"""Independent CPU structural/causal checks of the frozen revision manifests."""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

from protocol_io import file_sha256, iter_csv, keys_sha256, read_csv, read_json, write_json


def validate(directory, verify_source_files=False, allow_synthetic=False):
    directory = Path(directory)
    meta = read_json(directory / "manifest_metadata.json")
    if meta["status"] != "ready_for_validation":
        raise ValueError("Manifest coverage is blocked: " + str(meta.get("coverage_errors")))
    for name, info in meta["artifacts"].items():
        if file_sha256(directory / name) != info["sha256"]:
            raise ValueError("Frozen artifact hash mismatch: " + name)
    windows = {}
    l86_subjects = defaultdict(list)
    c86_subjects = defaultdict(list)
    for row in iter_csv(directory / "windows.csv.gz"):
        uid = row["window_uid"]
        if uid in windows:
            raise ValueError("Duplicate UID")
        windows[uid] = row
        l86_subjects[row["subject_id"]].append(row)
        if row["in_c86"] == "1":
            c86_subjects[row["subject_id"]].append(row)
        if row["reference_event_id"] or row["label_available_time"]:
            raise ValueError("This version has no verified event/time source: cannot silently populate fields")
    for sid, rows in l86_subjects.items():
        assert [int(r["l86_position"]) for r in rows] == list(range(len(rows)))
        assert {r["development_role"] for r in rows} in [{"development"}, {"evaluation"}]
    development = set(meta["development_selection"]["selected_subjects"])
    evaluation = set(meta["evaluation_subjects"])
    assert development.isdisjoint(evaluation)
    assert development | evaluation == set(l86_subjects) == set(c86_subjects)
    c22 = set(meta["c22_subjects"])
    assert c22 <= evaluation
    for sid in development:
        assert max(int(r["c86_date_index"]) for r in c86_subjects[sid]) < 22
    for sid in c22:
        assert max(int(r["c86_date_index"]) for r in c86_subjects[sid]) >= 22
    days = defaultdict(lambda: defaultdict(list))
    for row in iter_csv(directory / "rq4_membership.csv.gz"):
        win = windows[row["window_uid"]]
        assert row["subject_id"] == win["subject_id"] and row["recorded_date"] == win["recorded_date"]
        assert int(row["date_index"]) == int(win["l86_date_index"])
        days[(row["subject_id"], int(row["date_index"]))][row["role"]].append(row["window_uid"])
        if row["role"] == "calibration":
            assert int(row["date_index"]) <= meta["protocol"]["calibration_days"]
        else:
            assert int(row["stream_day_index"]) == int(row["date_index"]) - meta["protocol"]["calibration_days"]
            assert int(row["split_seed"]) == meta["protocol"]["split_seed"] + int(row["stream_day_index"]) - 1
    n_members = sum(len(ids) for roles in days.values() for ids in roles.values())
    assert n_members == len(windows)
    steps = read_csv(directory / "rq4_steps.csv")
    step_map = {(r["subject_id"], int(r["day_index"])): r for r in steps}
    assert len(step_map) == len(steps)
    all_test = {uid for roles in days.values() for uid in roles.get("test", [])}
    all_train = {uid for roles in days.values() for role in ["calibration", "train"] for uid in roles.get(role, [])}
    assert all_test.isdisjoint(all_train)
    assert all_test | all_train == set(windows)
    for sid in sorted(l86_subjects):
        history = []
        n_dates = max(int(r["l86_date_index"]) for r in l86_subjects[sid])
        for date_index in range(1, n_dates + 1):
            roles = days[(sid, date_index)]
            if date_index <= meta["protocol"]["calibration_days"]:
                assert set(roles) == {"calibration"}
                history.append(roles["calibration"])
                continue
            assert set(roles) <= {"train", "test"} and "test" in roles
            train, test = roles.get("train", []), roles["test"]
            assert set(train).isdisjoint(test)
            step = step_map[(sid, date_index - meta["protocol"]["calibration_days"])]
            assert keys_sha256(train) == step["train_keys_sha256"] and keys_sha256(test) == step["test_keys_sha256"]
            assert int(step["n_current_date_train"]) == len(train) and int(step["n_test"]) == len(test)
            expected_test_count = max(1, int((len(train) + len(test)) * meta["protocol"]["test_fraction"]))
            assert len(test) == expected_test_count
            recent = history[-(meta["protocol"]["history_days"] - 1):] if meta["protocol"]["history_days"] > 1 else []
            update_pool = [uid for keys in recent for uid in keys] + train
            assert keys_sha256(update_pool) == step["update_pool_keys_sha256"] and len(update_pool) == int(step["n_train"])
            assert set(update_pool).isdisjoint(all_test)
            assert all(int(windows[uid]["l86_date_index"]) <= date_index for uid in update_pool)
            history.append(train)
    rq3_groups = defaultdict(lambda: defaultdict(list))
    for row in iter_csv(directory / "rq3_membership.csv.gz"):
        uid = row["window_uid"]
        win = windows[uid]
        assert win["in_c86"] == "1" and row["subject_id"] == win["subject_id"]
        assert row["recorded_date"] == win["recorded_date"] and row["date_index"] == win["c86_date_index"]
        k, date_index = int(row["k"]), int(row["date_index"])
        n_val = max(1, int(0.15 * k)) if k > 1 else 0
        if row["role"] == "fit":
            assert date_index <= k - n_val
        elif row["role"] == "validation":
            assert k - n_val < date_index <= k
        elif row["role"] == "test":
            assert date_index > k
            if row["protocol"] == "fixed22plus":
                assert date_index >= 22 and row["subject_id"] in c22 and k <= 21
        else:
            raise ValueError("Unknown membership role")
        rq3_groups[(row["protocol"], row["subject_id"], k)][row["role"]].append(uid)
    fixed_hashes = defaultdict(set)
    for (protocol, sid, k), roles in rq3_groups.items():
        fit, val, test = (roles.get(name, []) for name in ["fit", "validation", "test"])
        assert fit and test
        assert len(fit) == len(set(fit)) and len(val) == len(set(val)) and len(test) == len(set(test))
        assert set(fit).isdisjoint(val) and set(fit).isdisjoint(test) and set(val).isdisjoint(test)
        if protocol == "fixed22plus":
            fixed_hashes[sid].add(keys_sha256(test))
            assert keys_sha256(test) == meta["c22_test_keys_sha256_by_subject"][sid]
            for role in ["fit", "validation"]:
                assert roles.get(role, []) == rq3_groups[("remaining_dates", sid, k)].get(role, [])
    assert set(fixed_hashes) == c22 and all(len(hashes) == 1 for hashes in fixed_hashes.values())
    if verify_source_files:
        for source in read_csv(directory / "source_inventory.csv"):
            assert file_sha256(Path(meta["data_dir"]) / source["source_file_name"]) == source["source_file_sha256"]
    return {"schema": "ppgbpbench.manifest-validation.v1", "status": "passed", "manifest_metadata_sha256": file_sha256(directory / "manifest_metadata.json"),
            "window_count": len(windows), "l86_participants": len(l86_subjects), "c86_participants": len(c86_subjects),
            "development_participants": len(development), "evaluation_participants": len(evaluation), "c22_participants": len(c22),
            "rq4_date_records": len(steps), "rq4_test_windows": len(all_test), "rq3_participant_budget_protocol_groups": len(rq3_groups),
            "source_file_hashes_rechecked": verify_source_files,
            "checks": ["artifact hashes", "unique windows", "participant disjoint development/evaluation", "C22 retained in evaluation", "RQ4 fixed split and history hashes", "no heldout window enters any update", "RQ3 prefix-only fitting/validation", "C22 same tests for all k and same fitting states as remaining-date task"],
            "not_established": ["raw sample disjointness", "independent cuff-event disjointness", "label availability time", "clinical prospective validity", "identity with old historical test windows"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-dir", required=True)
    parser.add_argument("--verify-source-files", action="store_true")
    parser.add_argument("--receipt")
    args = parser.parse_args()
    receipt = validate(args.manifest_dir, args.verify_source_files)
    if args.receipt:
        write_json(args.receipt, receipt)
    print(json.dumps(receipt))
    return 0


if __name__ == "__main__":
    sys.exit(main())
