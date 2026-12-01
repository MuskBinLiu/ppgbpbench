"""Independent CPU audit of same-key three-way k-budget comparisons."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from protocol_io import file_sha256, iter_csv, keys_sha256, read_csv, read_json, write_json


def audit(manifest_dir, run_dir):
    manifest_dir, run_dir = Path(manifest_dir), Path(run_dir)
    run = read_json(run_dir / "run_metadata.json")
    assert run["status"] == "completed" and run["same_fit_used_for_both_test_protocols"]
    assert run["canonical_manifest_sha256"] == file_sha256(manifest_dir / "manifest_metadata.json")
    for name, digest in run["output_hashes"].items():
        assert file_sha256(run_dir / name) == digest
    windows = {r["window_uid"]: r for r in iter_csv(manifest_dir / "windows.csv.gz")}
    membership = defaultdict(lambda: defaultdict(list))
    for row in iter_csv(manifest_dir / "rq3_membership.csv.gz"):
        if row["subject_id"] in run["participants"] and int(row["k"]) in run["k_values"]:
            membership[(row["protocol"], row["subject_id"], int(row["k"]))][row["role"]].append(row["window_uid"])
    fits = read_json(run_dir / "completed_fits.json")
    fit_map = {(r["subject_id"], r["k"]): r for r in fits}
    expected_fit_keys = {(sid, k) for protocol, sid, k in membership if protocol == "remaining_dates"}
    assert len(fit_map) == len(fits) == run["completed_fits"] and set(fit_map) == expected_fit_keys
    groups = defaultdict(list)
    frozen_by_uid = {}
    for row in iter_csv(run_dir / "predictions.csv.gz"):
        assert row["run_id"] == run["run_id"] and row["cohort"] == run["cohort"]
        assert row["model"] == run["model"]["name"]
        sid, k = row["subject_id"], int(row["k"])
        assert int(row["optimization_seed"]) == run["optimization_seed"]
        assert int(row["effective_fit_seed"]) == fit_map[(sid, k)]["effective_fit_seed"]
        window = windows[row["window_uid"]]
        assert row["subject_id"] == window["subject_id"] and row["recorded_date"] == window["recorded_date"]
        for bp in ["sbp", "dbp"]:
            assert float(row[bp]) == float(np.float32(float(window[bp])))
            assert np.isfinite(float(row[bp + "_pred"]))
        if row["method"] == "frozen_source":
            predicted = (float(row["sbp_pred"]), float(row["dbp_pred"]))
            if row["window_uid"] in frozen_by_uid:
                assert frozen_by_uid[row["window_uid"]] == predicted
            frozen_by_uid[row["window_uid"]] = predicted
        groups[(row["protocol"], sid, k, row["method"])].append(row)
    metric_rows = read_csv(run_dir / "participant_k_metrics.csv")
    metrics = {(r["protocol"], r["subject_id"], int(r["k"]), r["method"]): r for r in metric_rows}
    assert len(metrics) == len(metric_rows) and set(metrics) == set(groups)
    expected_groups = {(protocol, sid, k, method) for protocol, sid, k in membership for method in ["finetune", "frozen_source", "personal_mean"]}
    assert set(groups) == expected_groups
    for key, rows in groups.items():
        protocol, sid, k, method = key
        roles, metric, fit = membership[key[:3]], metrics[key], fit_map[(sid, k)]
        uids = [r["window_uid"] for r in rows]
        assert uids == roles["test"] and len(uids) == len(set(uids))
        assert keys_sha256(uids) == metric["test_keys_sha256"] == fit["test_protocols"][protocol]["test_keys_sha256"]
        assert len(uids) == int(metric["n_test"])
        assert keys_sha256(roles["fit"]) == metric["fit_keys_sha256"] == fit["fit_keys_sha256"]
        assert keys_sha256(roles.get("validation", [])) == metric["validation_keys_sha256"] == fit["validation_keys_sha256"]
        target = np.asarray([[float(r["sbp"]), float(r["dbp"])] for r in rows])
        predicted = np.asarray([[float(r["sbp_pred"]), float(r["dbp_pred"])] for r in rows])
        error = np.abs(predicted - target)
        assert np.allclose([error[:, 0].mean(), error[:, 1].mean(), error.mean()],
                           [float(metric[x]) for x in ["sbp_mae", "dbp_mae", "mean_mae"]], rtol=0, atol=1e-10)
        if method == "personal_mean":
            keys = roles["fit"] + roles.get("validation", [])
            expected = np.asarray([[float(windows[uid]["sbp"]), float(windows[uid]["dbp"])] for uid in keys], dtype=np.float32).astype(np.float64).mean(axis=0)
            assert np.allclose(predicted, expected, rtol=0, atol=1e-10)
        if protocol == "fixed22plus":
            original = {r["window_uid"]: (r["sbp_pred"], r["dbp_pred"]) for r in groups[("remaining_dates", sid, k, method)]}
            assert all(original[r["window_uid"]] == (r["sbp_pred"], r["dbp_pred"]) for r in rows)
    frozen_fixed_scores = defaultdict(set)
    for (protocol, sid, k, method), metric in metrics.items():
        if protocol == "fixed22plus" and method == "frozen_source":
            frozen_fixed_scores[sid].add((metric["test_keys_sha256"], metric["sbp_mae"], metric["dbp_mae"]))
    assert all(len(scores) == 1 for scores in frozen_fixed_scores.values())
    # Epoch choice must be derived only from the logged prefix validation values.
    from run_calibration_ft import StoppingRule
    logs = defaultdict(list)
    with (run_dir / "training_losses.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            assert row["later_test_labels_used_for_selection"] is False
            logs[(row["subject_id"], row["k"])].append(row)
    cfg = run["config"]["calibration_scaling"]["training"].get("early_stopping", {})
    for key, fit in fit_map.items():
        records = logs[key]
        assert [r["epoch"] for r in records] == list(range(1, fit["epochs_executed"] + 1))
        if fit["n_validation"]:
            stopping = StoppingRule(int(cfg.get("patience", 20)), float(cfg.get("min_delta", .005)), int(cfg.get("min_epochs", 15)))
            for row in records:
                improved, stop = stopping.observe(row["epoch"], row["validation_mae"])
                assert improved == row["improved"] and stop == row["stopping"]
            assert stopping.best_epoch == fit["best_epoch"]
        else:
            assert all(r["validation_mae"] is None for r in records)
            assert fit["best_epoch"] == fit["epochs_executed"]
    return {"schema": "ppgbpbench.calibration-ft-audit.v1", "status": "passed", "run_id": run["run_id"], "pilot": run["pilot"],
            "canonical_manifest_sha256": run["canonical_manifest_sha256"], "run_metadata_sha256": file_sha256(run_dir / "run_metadata.json"),
            "completed_personal_fits": len(fits), "score_groups": len(groups), "prediction_rows": sum(len(rows) for rows in groups.values()),
            "checks": ["all three methods share canonical test keys/targets", "first-k-only fit/validation identities", "personal mean uses fit+validation labels only", "source predictions reused identically across k", "fixed22plus is exactly the same-fit same-prediction subset", "fixed-test no-calibration scores invariant across k", "epoch selection replayed solely from prefix validation logs"],
            "not_established": ["event-level reference mapping", "actual label availability", "clinical prospective validity", "stability across optimization or source-training seeds"]}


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
