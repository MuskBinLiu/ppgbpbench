"""Verify the FEDformer recovery against authorized, independently audited local inputs.

The registered plan, the salvage and final audit receipts and the reference
metrics digest must come from a trusted source. Supply source run/audit pairs
in derivation order. Paths embedded in historical receipts are never followed.
"""
import argparse
import csv
import gzip
import json
from collections import defaultdict
from itertools import chain, zip_longest
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from calibration_statistics_partial.aggregate import COUNTS, KS, METHODS, require, stats
from core.protocol_io import file_sha256, keys_sha256


MODEL = "tsl_fedformer"
OUTPUTS = ("completed_fits.json", "training_losses.jsonl", "participant_k_metrics.csv", "predictions.csv.gz")
ROW_COUNTS = {"predictions.csv.gz": 1583880, "participant_k_metrics.csv": 1737}
RUN_CODE = {"run_calibration_ft.py", "manifest_data.py", "revision_model_factory.py",
            "protocol_io.py", "validate_manifests.py", "run_ft_prepost.py"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def csv_rows(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream, strict=True)


def fit_keys(pairs):
    items = [(subject, int(k)) for subject, k in pairs]
    result = set(items)
    require(len(items) == len(result), "Duplicate participant/budget fit")
    return result


def check_partition(salvaged, pending, sources, expected):
    require(not salvaged & pending and salvaged | pending == expected,
            "Salvaged and pending fits differ from the canonical partition")
    # Each fit is one participant at one calibration budget. Counting rows alone
    # could hide a repeated fit and a missing one in the merged run.
    seen = set()
    for keys in sources:
        require(keys and not keys & seen, "Empty or overlapping source units")
        require(keys <= salvaged or keys <= pending, "A source mixes salvaged and restarted fits")
        seen.update(keys)
    require(seen == expected, "Incomplete source fit coverage")


def compare_rows(merged, originals, merged_id, count):
    """Source order, row counts and decoded CSV fields survive the derivation."""
    n = 0
    for row, source in zip_longest(merged, originals):
        require(row is not None and source is not None, "Derived CSV length changed")
        # The derived run gets its own run ID. All other CSV fields must still
        # match the corresponding source row, including prediction and reference values.
        expected = dict(source, run_id=merged_id)
        require(list(row) == list(expected) and row == expected, "Derived CSV fields or order changed")
        n += 1
    require(n == count, "Derived CSV has an unexpected number of rows")


def canonical_groups(directory, plan):
    metadata = directory / "manifest_metadata.json"
    require(file_sha256(metadata) == plan["canonical_manifest_sha256"], "Canonical manifest digest changed")
    artifacts = read(metadata)["artifacts"]
    for name in ("windows.csv.gz", "rq3_membership.csv.gz"):
        require(file_sha256(directory / name) == artifacts[name]["sha256"], "Canonical input digest changed")
    subjects = {r["subject_id"] for r in csv_rows(directory / "windows.csv.gz") if r["in_c86"] == "1"}
    require(len(subjects) == 86 and sorted(subjects) == plan["all_cohort_subjects"], "Canonical cohort differs")
    groups = defaultdict(lambda: {"test": []})
    for row in csv_rows(directory / "rq3_membership.csv.gz"):
        if row["subject_id"] in subjects and row["role"] == "test":
            groups[(row["protocol"], row["subject_id"], int(row["k"]))]["test"].append(row["window_uid"])
    for protocol, budgets in (("remaining_dates", KS), ("fixed22plus", KS[:-1])):
        for k in budgets:
            selected = {s: group["test"] for (p, s, budget), group in groups.items() if p == protocol and budget == k}
            required = COUNTS[k] if protocol == "remaining_dates" else (45, 26224)
            require((len(selected), sum(map(len, selected.values()))) == required, "Canonical test coverage differs")
            # Every fixed-test budget must reuse the exact test windows in the same
            # order. Equal window counts alone would miss a patient or window swap.
            if protocol == "fixed22plus":
                baseline = {s: group["test"] for (p, s, b), group in groups.items() if p == protocol and b == 1}
                require(selected == baseline, "Fixed test participants or ordered windows differ")
    require(len(groups) * len(METHODS) == ROW_COUNTS["participant_k_metrics.csv"], "Unexpected canonical groups")
    return groups


def checked_run(directory, audit_path, keys, plan):
    metadata = directory / "run_metadata.json"
    run, audit = read(metadata), read(audit_path)
    require(run["status"] == "completed" and run["pilot"] is False and run["model"]["name"] == MODEL
            and run["cohort"] == "C86" and run["same_fit_used_for_both_test_protocols"] is True
            and run["epochs_limit"] == 100, "Run scope or fitting policy differs")
    for name in ("canonical_manifest_sha256", "config_sha256", "checkpoint_sha256",
                 "optimization_seed", "construction_seed", "inference_seed"):
        require(run[name] == plan[name], "Run provenance differs from the registered plan")
    require(set(run["implementation_sha256"]) == RUN_CODE and
            all(run["implementation_sha256"][name] == plan["implementation_sha256"][name] for name in RUN_CODE),
            "Run implementation differs from the registered plan")
    require(audit["status"] == "passed" and audit["pilot"] is False and audit["run_id"] == run["run_id"]
            and audit["run_metadata_sha256"] == file_sha256(metadata)
            and audit["canonical_manifest_sha256"] == plan["canonical_manifest_sha256"]
            and audit["completed_personal_fits"] == run["completed_fits"] == len(keys),
            "Independent audit does not bind this run and fit inventory")
    require(set(run["output_hashes"]) == set(OUTPUTS), "Unexpected run output inventory")
    for name in OUTPUTS:
        require(file_sha256(directory / name) == run["output_hashes"][name], "Audited run output changed")
    fits = read(directory / "completed_fits.json")
    require(fit_keys((r["subject_id"], r["k"]) for r in fits) == keys, "Completed fit identities differ")
    final_epochs = {}
    with (directory / "training_losses.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            log = json.loads(line)
            key = (log["subject_id"], int(log["k"]))
            prior = final_epochs.get(key)
            require(key in keys and log["epoch"] == (prior["epoch"] + 1 if prior else 1),
                    "Missing, duplicate, or unrelated training epoch")
            final_epochs[key] = log
    require(set(final_epochs) == keys, "Missing training history")
    for fit in fits:
        last = final_epochs[(fit["subject_id"], int(fit["k"]))]
        epochs = fit["epochs_executed"]
        require(last["epoch"] == epochs and 1 <= epochs <= run["epochs_limit"] and
                (epochs == run["epochs_limit"] or (fit["n_validation"] > 0 and last["stopping"] is True)),
                "Truncated fitting history cannot count as a completed fit")
    return run


def load_metrics(rows, groups, model, run_id=None):
    values = {}
    for row in rows:
        group = (row["protocol"], row["subject_id"], int(row["k"]))
        key = (*group, row["method"])
        require(key not in values and group in groups and row["method"] in METHODS, "Invalid metric group")
        count, ordered_digest = groups[group]
        require(row["model"] == model and row["optimization_seed"] == "42" and int(row["n_test"]) == count
                and row["test_keys_sha256"] == ordered_digest and (run_id is None or row["run_id"] == run_id),
                "Metric provenance or ordered test windows differ")
        vector = np.asarray([float(row[field]) for field in ("sbp_mae", "dbp_mae", "mean_mae")])
        require(np.isfinite(vector).all() and (vector >= 0).all() and abs(vector[2] - vector[:2].mean()) < 1e-10,
                "Invalid per-fit MAE")
        values[key] = vector
    require(len(values) == len(groups) * len(METHODS), "Missing per-fit metric groups")
    return values


def compare_personal(fed, reference):
    require(set(fed) == set(reference), "Model metric groups differ")
    for key, value in fed.items():
        if key[-1] == "personal_mean":
            require(np.allclose(value, reference[key], rtol=0, atol=1e-10), "Matched personal mean differs")


def verify(args):
    plan, salvage, merge = map(read, (args.plan, args.salvage_receipt, args.merge_audit))
    require(plan["registered_model"]["benchmark_model_key"] == MODEL and plan["k_values"] == KS
            and all(plan[k] == 42 for k in ("optimization_seed", "construction_seed", "inference_seed")),
            "Wrong registered plan")
    groups = canonical_groups(args.manifest_dir, plan)
    expected = {(s, k) for p, s, k in groups if p == "remaining_dates"}
    require(expected == fit_keys(plan["expected_full_fit_keys"]) and len(expected) == 354, "Plan fits differ")
    require(salvage["schema"] == "ppgbpbench.fedformer-salvage.v1" and salvage["status"] == "passed"
            and salvage["original_job_status_unchanged"] is True and salvage["training_performed"] is False
            and all(salvage[k] == plan[k] for k in ("canonical_manifest_sha256", "config_sha256",
                                                     "checkpoint_sha256", "optimization_seed")),
            "Unexpected salvage receipt")
    saved, pending = fit_keys(salvage["completed_fit_keys"]), fit_keys(salvage["pending_fit_keys"])
    require((len(saved), len(pending)) == (276, 78), "Unexpected salvage/restart distribution")
    derived = args.merged_run / "derivation.json"
    require(merge["status"] == "passed" and merge["coverage"] == "complete_C86_six_budgets"
            and merge["eligible_for_full_cohort_primary_tables"] is True and merge["original_job_status_unchanged"] is True
            and (merge["completed_personal_fits"], merge["verified_salvaged_fits"], merge["new_personal_fits"]) == (354, 276, 78)
            and merge["derivation_sha256"] == file_sha256(derived)
            and merge["independent_audit_sha256"] == file_sha256(args.final_audit), "Merged receipt differs")
    derivation = read(derived)
    units = derivation["source_units"]
    require(derivation["schema"] == "ppgbpbench.fedformer-recovery-derivation.v1"
            and derivation["original_job_status_unchanged"] is True and derivation["output_row_counts"] == ROW_COUNTS
            and len(args.source) == len(units), "Incomplete recovery derivation")
    unit_keys = [fit_keys(u["completed_fit_keys"]) for u in units]
    check_partition(saved, pending, unit_keys, expected)
    saved_bindings = {u["run_metadata_sha256"]: (u["audit_sha256"], frozenset(fit_keys(u["completed_fit_keys"])))
                      for u in salvage["units"]}
    actual_bindings = {u["run_metadata_sha256"]: (u["audit_sha256"], frozenset(keys))
                       for u, keys in zip(units, unit_keys) if keys <= saved}
    require(saved_bindings == actual_bindings, "Salvaged source lineage changed")
    for (directory, audit), unit, keys in zip(args.source, units, unit_keys):
        require(file_sha256(audit) == unit["audit_sha256"]
                and file_sha256(directory / "run_metadata.json") == unit["run_metadata_sha256"],
                "Source run/audit differs from derivation order")
        run = checked_run(directory, audit, keys, plan)
        require(run["output_hashes"] == unit["output_hashes"], "Source file hashes differ from derivation")
    run = checked_run(args.merged_run, args.final_audit, expected, plan)
    final = read(args.final_audit)
    require(run["derived_artifact"] is True and run["original_job_status_unchanged"] is True
            and final["prediction_rows"] == ROW_COUNTS["predictions.csv.gz"]
            and final["score_groups"] == ROW_COUNTS["participant_k_metrics.csv"], "Incomplete final independent audit")
    for name, count in ROW_COUNTS.items():
        originals = chain.from_iterable(csv_rows(directory / name) for directory, _ in args.source)
        compare_rows(csv_rows(args.merged_run / name), originals, run["run_id"], count)
    group_keys = {k: (len(g["test"]), keys_sha256(g["test"])) for k, g in groups.items()}
    require(file_sha256(args.reference_metrics) == args.reference_sha256, "Audited ViT1D metric digest changed")
    reference = load_metrics(csv_rows(args.reference_metrics), group_keys, "vit1d")
    fed = load_metrics(csv_rows(args.merged_run / "participant_k_metrics.csv"), group_keys, MODEL, run["run_id"])
    require(file_sha256(args.reference_metrics) == args.reference_sha256 and
            file_sha256(args.merged_run / "participant_k_metrics.csv") == run["output_hashes"]["participant_k_metrics.csv"],
            "Metric input changed during verification")
    # The personal-mean baseline ignores model weights. FEDformer and the
    # reference model must therefore reproduce it on the same participant and windows.
    compare_personal(fed, reference)
    return fed, groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("plan", "manifest-dir", "salvage-receipt", "merge-audit", "final-audit", "merged-run", "reference-metrics"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--reference-sha256", required=True, help="Trusted SHA-256 of independently audited ViT1D metrics")
    parser.add_argument("--source", nargs=2, action="append", required=True, type=Path, metavar=("UNIT_DIR", "AUDIT"))
    parser.add_argument("--estimates", type=Path, help="New JSON file for 198 anonymous estimates and paired contrasts")
    args = parser.parse_args()
    values, groups = verify(args)
    if args.estimates:
        estimates = stats(MODEL, values, groups)
        with args.estimates.open("x", encoding="utf-8") as stream:
            json.dump(estimates, stream, indent=2, allow_nan=False)
            stream.write("\n")
    print("Verified 276 salvaged and 78 restarted fits across six calibration budgets.")


if __name__ == "__main__":
    main()
