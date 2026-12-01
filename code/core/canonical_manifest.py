"""CPU-only canonical L86/C86 manifests; source inputs are never modified.

Requires pandas/numpy. Record dates reproduce the prepared timestamp parsing;
they do not establish cuff event times, label availability or clinical foresight.
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from protocol_io import csv_writer, file_sha256, keys_sha256, object_sha256, read_csv, write_json

DEFAULT_DATA = "./data/ringconn_slim"
K_VALUES = [1, 3, 7, 14, 21, 30]
WINDOW_FIELDS = ["window_uid", "subject_id", "source_file_id", "source_file_name", "source_file_sha256", "source_row_iloc", "source_window_id", "source_measure_utc", "prepared_datetime_ns", "recorded_date", "sbp", "dbp", "l86_position", "l86_date_index", "in_c86", "c86_position", "c86_date_index", "development_role", "in_c22", "reference_event_id", "label_available_time"]
MEMBER_FIELDS = ["protocol", "subject_id", "k", "recorded_date", "date_index", "stream_day_index", "split_seed", "role", "window_uid"]


def day_split(n, split_seed, day_index, test_fraction):
    """The optimization seed is deliberately not an argument."""
    size = max(1, int(n * test_fraction))
    mask = np.zeros(n, dtype=bool)
    mask[np.random.default_rng(split_seed + day_index).choice(n, size=size, replace=False)] = True
    return ~mask, mask


def inspect_source(path):
    before = path.stat()
    digest = file_sha256(path)
    frame = pd.read_pickle(path)
    if not isinstance(frame, pd.DataFrame):
        raise ValueError("Expected a DataFrame: " + str(path))
    required = {"subject_id", "window_id", "measure_utc", "sbp_fix", "dbp_fix", "ppg_filter_norm"}
    if not required.issubset(frame):
        raise ValueError("Missing source fields in " + str(path))
    valid = (frame["ppg_filter_norm"].map(lambda v: len(v) if hasattr(v, "__len__") else -1).eq(1000)
             & pd.to_numeric(frame["sbp_fix"], errors="coerce").between(50, 250)
             & pd.to_numeric(frame["dbp_fix"], errors="coerce").between(30, 150)).to_numpy()
    positions = np.flatnonzero(valid)
    out = frame.iloc[positions][["subject_id", "window_id", "measure_utc", "sbp_fix", "dbp_fix"]].copy()
    raw_count = len(frame)
    del frame
    gc.collect()
    out["subject_id"] = out["subject_id"].astype(str)
    out["_datetime"] = pd.to_datetime(out["measure_utc"].astype(float), unit="s", errors="coerce")
    out["_day_date"] = out["_datetime"].dt.normalize()
    out["source_row_iloc"] = positions
    invalid_times = int(out["_datetime"].isna().sum())
    out = out.dropna(subset=["_datetime"])
    file_id = object_sha256(["source-file-v1", path.name, digest])
    out["source_file_id"] = file_id
    out["source_file_name"] = path.name
    out["source_file_sha256"] = digest
    out["window_uid"] = [object_sha256(["window-v1", file_id, int(pos)]) for pos in out["source_row_iloc"]]
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError("Source changed during export: " + str(path))
    info = {"source_file_name": path.name, "source_file_id": file_id, "source_file_sha256": digest,
            "bytes": before.st_size, "raw_rows": raw_count, "valid_label_and_length_rows": len(positions),
            "invalid_timestamp_rows": invalid_times, "retained_timestamp_rows": len(out),
            "n_subjects": int(out["subject_id"].nunique()), "recorded_dates": int(out["_day_date"].nunique())}
    return out, info


def with_date_positions(frame):
    # Reproduce the archived multi-key sort. The exported positions freeze all ties.
    frame = frame.sort_values(["_datetime", "window_id"]).copy()
    dates = sorted(frame["_day_date"].unique())
    date_map = {day: i + 1 for i, day in enumerate(dates)}
    frame["_date_index"] = frame["_day_date"].map(date_map)
    frame["_position"] = np.arange(len(frame))
    return frame


def choose_development(c86, development_size, selection_seed):
    eligible = sorted(sid for sid, frame in c86.items() if frame["_day_date"].nunique() < 22)
    if len(eligible) < development_size:
        raise ValueError("Insufficient short-record participants for the predeclared development size")
    selected = sorted(np.random.default_rng(selection_seed).choice(eligible, size=development_size, replace=False).tolist())
    return set(selected), {"selection_seed": selection_seed, "development_size": development_size,
                           "eligible_short_record_subjects": eligible, "selected_subjects": selected,
                           "selection_rule": "uniform without replacement among lexicographically sorted C86 IDs with fewer than 22 recorded dates; no BP errors used"}


def export(data_dir, output_dir, development_size=18, selection_seed=42, split_seed=42,
           test_fraction=0.3, calibration_days=3, history_days=7, archived_summary=None,
           enforce_reference_counts=True):
    data_dir, output_dir = Path(data_dir), Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError("Refusing to overwrite a nonempty manifest directory")
    if (data_dir / "_dataset_index.json").exists():
        raise ValueError("Index exists; the verified L86 reference was an allfiles/no-index run. Review and explicitly version the protocol before export.")
    paths = sorted(data_dir.glob("*.pkl"))
    if not paths:
        raise ValueError("No source pickles")
    output_dir.mkdir(parents=True, exist_ok=True)
    inventory, frames = [], []
    c86_candidates = {}
    for i, path in enumerate(paths):
        frame, info = inspect_source(path)
        inventory.append(info)
        frames.append(frame)
        if frame["subject_id"].nunique() != 1:
            raise ValueError("The archived designated-file producer assumes one subject per source file")
        sid = str(frame["subject_id"].iloc[0])
        # The historical producer admitted >=4-date source records before its last-file overwrite.
        if frame["_day_date"].nunique() >= 4:
            c86_candidates[sid] = frame.copy()
        if (i + 1) % 25 == 0:
            print("manifest: inspected %d/%d files" % (i + 1, len(paths)), file=sys.stderr)
    combined = pd.concat(frames, ignore_index=True).sort_values(["_datetime", "window_id"])
    del frames
    l86 = {str(sid): with_date_positions(frame) for sid, frame in combined.groupby("subject_id")
           if frame["_day_date"].nunique() >= 4}
    c86 = {sid: with_date_positions(frame) for sid, frame in sorted(c86_candidates.items()) if sid in l86}
    if set(l86) != set(c86):
        raise ValueError("L86/C86 participant identities differ; requires protocol reconciliation")
    dev_ids, development = choose_development(c86, development_size, selection_seed)
    c22_ids = {sid for sid, frame in c86.items() if frame["_day_date"].nunique() >= 22}
    if dev_ids & c22_ids:
        raise AssertionError("Development selection must retain all C22 participants in evaluation")
    selected_c86 = {}
    for frame in c86.values():
        for uid, position, date_index in zip(frame["window_uid"], frame["_position"], frame["_date_index"]):
            selected_c86[uid] = (int(position), int(date_index))
    all_rows = []
    for sid, frame in sorted(l86.items()):
        for _, row in frame.iterrows():
            cpos = selected_c86.get(row["window_uid"])
            all_rows.append({"window_uid": row["window_uid"], "subject_id": sid,
                "source_file_id": row["source_file_id"], "source_file_name": row["source_file_name"],
                "source_file_sha256": row["source_file_sha256"], "source_row_iloc": int(row["source_row_iloc"]),
                "source_window_id": str(row["window_id"]), "source_measure_utc": str(row["measure_utc"]),
                "prepared_datetime_ns": int(row["_datetime"].value), "recorded_date": str(row["_day_date"].date()),
                "sbp": float(row["sbp_fix"]), "dbp": float(row["dbp_fix"]), "l86_position": int(row["_position"]),
                "l86_date_index": int(row["_date_index"]), "in_c86": int(cpos is not None),
                "c86_position": cpos[0] if cpos else "", "c86_date_index": cpos[1] if cpos else "",
                "development_role": "development" if sid in dev_ids else "evaluation", "in_c22": int(sid in c22_ids),
                "reference_event_id": "", "label_available_time": ""})
    if len({r["window_uid"] for r in all_rows}) != len(all_rows):
        raise AssertionError("Duplicate canonical window_uid")
    dataset_id = object_sha256(["canonical-ring-v1", [[i["source_file_name"], i["source_file_sha256"]] for i in inventory]])
    with csv_writer(output_dir / "windows.csv.gz", WINDOW_FIELDS) as writer:
        writer.writerows(all_rows)
    with csv_writer(output_dir / "source_inventory.csv", list(inventory[0])) as writer:
        writer.writerows(inventory)
    stream_steps, stream_membership = [], []
    with csv_writer(output_dir / "rq4_membership.csv.gz", MEMBER_FIELDS) as writer:
        for sid, frame in sorted(l86.items()):
            dates = sorted(frame["_day_date"].unique())
            past_train = []
            for date_index, day in enumerate(dates, 1):
                day_frame = frame[frame["_day_date"] == day]
                uids = day_frame["window_uid"].tolist()
                if date_index <= calibration_days:
                    for uid in uids:
                        writer.writerow(dict(zip(MEMBER_FIELDS, ["rq4_prepost", sid, "", str(pd.Timestamp(day).date()), date_index, "", "", "calibration", uid])))
                    past_train.append(uids)
                    continue
                j = date_index - calibration_days - 1
                train_mask, test_mask = day_split(len(uids), split_seed, j, test_fraction)
                train_keys = day_frame.iloc[train_mask]["window_uid"].tolist()
                test_keys = day_frame.iloc[test_mask]["window_uid"].tolist()
                history_keys = [uid for keys in (past_train[-(history_days - 1):] if history_days > 1 else []) for uid in keys]
                pool_keys = history_keys + train_keys
                if not pool_keys:
                    raise ValueError("Empty model training pool; requires explicit protocol handling")
                stream_steps.append({"subject_id": sid, "recorded_date": str(pd.Timestamp(day).date()), "day_index": j + 1,
                    "split_seed": split_seed + j, "n_train": len(pool_keys), "n_current_date_train": len(train_keys),
                    "n_test": len(test_keys), "train_keys_sha256": keys_sha256(train_keys),
                    "test_keys_sha256": keys_sha256(test_keys), "update_pool_keys_sha256": keys_sha256(pool_keys)})
                for role, keys in [("train", train_keys), ("test", test_keys)]:
                    for uid in keys:
                        writer.writerow(dict(zip(MEMBER_FIELDS, ["rq4_prepost", sid, "", str(pd.Timestamp(day).date()), date_index, j + 1, split_seed + j, role, uid])))
                past_train.append(train_keys)
    with csv_writer(output_dir / "rq4_steps.csv", list(stream_steps[0])) as writer:
        writer.writerows(stream_steps)
    k_counts = {k: {"participants": 0, "test_windows": 0} for k in K_VALUES}
    fixed_test_hashes = {}
    with csv_writer(output_dir / "rq3_membership.csv.gz", MEMBER_FIELDS) as writer:
        for sid, frame in sorted(c86.items()):
            n_dates = int(frame["_date_index"].max())
            for k in K_VALUES:
                if n_dates <= k:
                    continue
                n_val = max(1, int(0.15 * k)) if k > 1 else 0
                k_counts[k]["participants"] += 1
                k_counts[k]["test_windows"] += int((frame["_date_index"] > k).sum())
                for protocol in ["remaining_dates"] + (["fixed22plus"] if sid in c22_ids and k <= 21 else []):
                    test_keys = []
                    for _, row in frame.iterrows():
                        date_index = int(row["_date_index"])
                        if date_index <= k - n_val:
                            role = "fit"
                        elif date_index <= k:
                            role = "validation"
                        elif protocol == "remaining_dates" or date_index >= 22:
                            role = "test"
                            test_keys.append(row["window_uid"])
                        else:
                            continue  # The unused prefix gap is unavailable to this k.
                        writer.writerow(dict(zip(MEMBER_FIELDS, [protocol, sid, k, str(row["_day_date"].date()), date_index, "", "", role, row["window_uid"]])))
                    if protocol == "fixed22plus":
                        key_hash = keys_sha256(test_keys)
                        if sid in fixed_test_hashes and fixed_test_hashes[sid] != key_hash:
                            raise AssertionError("Fixed-test identities changed with k")
                        fixed_test_hashes[sid] = key_hash
    coverage_errors = []
    observed = {"l86_participants": len(l86), "l86_windows": len(all_rows), "rq4_records": len(stream_steps),
                "rq4_test_windows": sum(s["n_test"] for s in stream_steps), "c86_participants": len(c86),
                "c86_windows": len(selected_c86), "c22_participants": len(c22_ids)}
    if enforce_reference_counts:
        targets = {"l86_participants": 86, "l86_windows": 208734, "rq4_records": 1862, "rq4_test_windows": 51864,
                   "c86_participants": 86, "c86_windows": 132677, "c22_participants": 45}
        coverage_errors += [{"field": key, "expected": value, "observed": observed[key]} for key, value in targets.items() if observed[key] != value]
        for k, n, count in zip(K_VALUES, [86, 86, 69, 52, 45, 16], [122339, 108141, 82547, 49400, 26224, 8189]):
            if k_counts[k] != {"participants": n, "test_windows": count}:
                coverage_errors.append({"field": "rq3_k" + str(k), "expected": {"participants": n, "test_windows": count}, "observed": k_counts[k]})
    if archived_summary:
        archived = {(r["subject_id"], r["day"]): r for r in read_csv(archived_summary)}
        current = {(r["subject_id"], r["recorded_date"]): r for r in stream_steps}
        if set(archived) != set(current):
            coverage_errors.append({"field": "archived_participant_date_key_sets", "missing": sorted(set(archived) - set(current)), "unexpected": sorted(set(current) - set(archived))})
        for key in set(archived) & set(current):
            for field in ["n_train", "n_test", "day_index"]:
                if int(archived[key][field]) != current[key][field]:
                    coverage_errors.append({"field": field, "subject_id": key[0], "date": key[1], "expected": int(archived[key][field]), "observed": current[key][field]})
    metadata = {"schema": "ppgbpbench.canonical-ring-manifests.v1", "status": "ready_for_validation" if not coverage_errors else "coverage_mismatch_blocked",
        "dataset_version_id": dataset_id, "data_dir": str(data_dir), "observed": observed, "coverage_errors": coverage_errors,
        "rq3_k_counts": k_counts, "development_selection": development, "evaluation_subjects": sorted(set(l86) - dev_ids),
        "c22_subjects": sorted(c22_ids), "c22_test_keys_sha256_by_subject": fixed_test_hashes,
        "protocol": {"calibration_days": calibration_days, "history_days": history_days, "history_policy": "train_only", "split_seed": split_seed,
            "test_fraction": test_fraction, "k_values": K_VALUES, "validation_date_rule": "k=1: none; otherwise last max(1,floor(0.15*k)) dates of first k",
            "c86_selection": "lexicographic last source file per participant among valid source records with at least four prepared dates; explicit new candidate reconstruction",
            "datetime_parsing": "pandas to_datetime(measure_utc.astype(float), unit=s, errors=coerce), then normalize; UTC-naive prepared-date semantics",
            "source_validmask": "signal length=1000; sbp_fix in [50,250]; dbp_fix in [30,150]; parseable measure_utc",
            "canonical_uid": "SHA256 compact JSON [window-v1, SHA256([source-file-v1, relative basename, content SHA256]), zero-based source iloc]",
            "order": "archived pandas multi-key _datetime/window_id sort; resulting explicit positions are frozen in windows.csv.gz",
            "optimization_seed": "not used in manifest construction; must be a separate runner parameter"},
        "numpy_version": np.__version__, "pandas_version": pd.__version__, "exporter_sha256": file_sha256(Path(__file__)),
        "implementation_sha256": {name: file_sha256(Path(__file__).parent / name) for name in ["canonical_manifest.py", "protocol_io.py", "validate_manifests.py"]},
        "archived_summary_sha256": file_sha256(archived_summary) if archived_summary else None,
        "scientific_boundaries": {"historical_exact_test_ids_verified": False, "reference_event_mapping_verified": False,
            "label_availability_verified": False, "raw_signal_interval_disjointness_verified": False,
            "prospective_clinical_interpretation": False,
            "development_split": "participant disjoint, selected by record coverage; not a random sample of the entire population"}}
    metadata["artifacts"] = {p.name: {"sha256": file_sha256(p), "bytes": p.stat().st_size} for p in sorted(output_dir.iterdir()) if p.is_file()}
    write_json(output_dir / "manifest_metadata.json", metadata)
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default=DEFAULT_DATA)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--archived-continual-summary")
    parser.add_argument("--development-size", type=int, default=18)
    parser.add_argument("--selection-seed", type=int, default=42)
    parser.add_argument("--split-seed", type=int, default=42)
    args = parser.parse_args()
    meta = export(args.data_dir, args.output_dir, args.development_size, args.selection_seed, args.split_seed,
                  archived_summary=args.archived_continual_summary)
    print(json.dumps({"status": meta["status"], "observed": meta["observed"], "coverage_errors": meta["coverage_errors"]}))
    return 0 if not meta["coverage_errors"] else 2


if __name__ == "__main__":
    sys.exit(main())
