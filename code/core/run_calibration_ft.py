"""Manifest-bound full FT at each k; one fit scores both remaining and fixed tests.

Participant development/evaluation roles are fixed before model results. This
runner never selects hyperparameters using E68 later-date test results.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import random
import sys
import time
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd

from manifest_data import subject_arrays
from protocol_io import csv_writer, file_sha256, iter_csv, keys_sha256, object_sha256, read_json, write_json
from revision_model_factory import build_model
from run_ft_prepost import load_config, state_hash
from validate_manifests import validate

PRED_FIELDS = ["run_id", "model", "method", "protocol", "cohort", "subject_id", "k", "optimization_seed", "effective_fit_seed", "window_uid", "recorded_date", "reference_event_id", "label_available_time", "sbp", "dbp", "sbp_pred", "dbp_pred"]
METRIC_FIELDS = ["run_id", "model", "method", "protocol", "cohort", "subject_id", "k", "optimization_seed", "n_fit", "n_validation", "n_test", "fit_keys_sha256", "validation_keys_sha256", "test_keys_sha256", "sbp_mae", "dbp_mae", "mean_mae", "sbp_sum_abs_error", "dbp_sum_abs_error", "best_epoch", "epochs_executed"]


def fit_seed(optimization_seed, subject_id, k):
    return int(object_sha256(["calibration-optimization-v1", optimization_seed, subject_id, k])[:8], 16)


class StoppingRule:
    """Match the archived qualifying-improvement/patience rule without test data."""
    def __init__(self, patience=20, min_delta=.005, min_epochs=15):
        self.patience, self.min_delta, self.min_epochs = patience, min_delta, min_epochs
        self.best = None
        self.best_epoch = 0
        self.no_improvement = 0

    def observe(self, epoch_one_based, validation_mae):
        improved = self.best is None or self.best - validation_mae > self.min_delta
        if improved:
            self.best, self.best_epoch, self.no_improvement = validation_mae, epoch_one_based, 0
        else:
            self.no_improvement += 1
        # The archived implementation uses the zero-based epoch >= min_epochs.
        stop = epoch_one_based - 1 >= self.min_epochs and self.no_improvement >= self.patience
        return improved, stop


@contextmanager
def singleton_batchnorm_eval(model, batch_n, torch):
    modules = []
    if batch_n == 1:
        for module in model.modules():
            if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
                modules.append((module, module.training))
                module.eval()
    try:
        yield
    finally:
        for module, mode in modules:
            module.train(mode)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--manifest-dir", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--cohort", choices=["C86", "D18", "E68"], default="C86")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--optimization-seed", type=int, default=42)
    parser.add_argument("--construction-seed", type=int, default=42)
    parser.add_argument("--inference-seed", type=int, default=42)
    parser.add_argument("--ks", type=int, nargs="+", default=[1, 3, 7, 14, 21, 30])
    parser.add_argument("--subjects", nargs="+")
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--epoch-cap", type=int)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--save-checkpoints", action="store_true")
    args = parser.parse_args()
    import torch
    from torch.utils.data import DataLoader, TensorDataset
    if args.num_shards < 1 or not 0 <= args.shard_index < args.num_shards:
        raise ValueError("Invalid fixed participant shard")
    if args.epoch_cap is not None and args.epoch_cap < 1:
        raise ValueError("epoch-cap must be positive")
    if args.threads < 1:
        raise ValueError("threads must be positive")
    if not set(args.ks) <= {1, 3, 7, 14, 21, 30}:
        raise ValueError("Unregistered k budget")
    output = Path(args.output_dir)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Refusing to overwrite a nonempty calibration run")
    output.mkdir(parents=True, exist_ok=True)
    manifest = Path(args.manifest_dir)
    receipt = validate(manifest)
    meta = read_json(manifest / "manifest_metadata.json")
    config = load_config(args.config)
    cs = config["calibration_scaling"]
    if cs["method"] != "finetune":
        raise ValueError("Initial calibration runner implements full FT only")
    train_config = cs["training"]
    early = train_config.get("early_stopping", {})
    if float(early.get("val_ratio", .15)) != .15:
        raise ValueError("The canonical validation split is frozen at ratio .15")
    epochs = int(train_config["epochs"])
    if args.epoch_cap is not None:
        epochs = min(epochs, args.epoch_cap)
    batch_size = int(train_config["batch_size"])
    torch.set_num_threads(args.threads)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("No CUDA; CPU fallback is not automatic")
    checkpoint_sha = file_sha256(args.checkpoint)
    if cs.get("expected_checkpoint_sha256") and checkpoint_sha != cs["expected_checkpoint_sha256"]:
        raise ValueError("The supplied source checkpoint does not match the predeclared configuration hash")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    initial = checkpoint.get("model_state_dict", checkpoint.get("state_dict", checkpoint))
    initial = {name[7:] if name.startswith("module.") else name: value for name, value in initial.items()}
    subjects = defaultdict(list)
    for row in iter_csv(manifest / "windows.csv.gz"):
        if row["in_c86"] == "1":
            subjects[row["subject_id"]].append(row)
    ids = sorted(subjects)
    if args.cohort == "D18":
        ids = [sid for sid in ids if sid in meta["development_selection"]["selected_subjects"]]
    elif args.cohort == "E68":
        ids = [sid for sid in ids if sid in meta["evaluation_subjects"]]
    if args.subjects:
        if set(args.subjects) - set(ids):
            raise ValueError("Pilot subjects outside the selected cohort")
        ids = [sid for sid in ids if sid in args.subjects]
    ids = ids[args.shard_index::args.num_shards]
    if not ids:
        raise ValueError("Empty participant shard")
    memberships = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for row in iter_csv(manifest / "rq3_membership.csv.gz"):
        if row["subject_id"] in ids and int(row["k"]) in args.ks:
            memberships[(row["subject_id"], int(row["k"]))][row["protocol"]][row["role"]].append(row["window_uid"])
    pilot = bool(args.pilot or args.subjects or args.epoch_cap is not None)
    run = {"schema": "ppgbpbench.calibration-ft.v1", "status": "running", "run_id": args.run_id,
        "pilot": pilot, "eligible_for_primary_tables": not pilot, "cohort": args.cohort, "participants": ids,
        "model": config["model"], "config": config, "config_sha256": file_sha256(args.config),
        "checkpoint_sha256": checkpoint_sha, "canonical_manifest_sha256": file_sha256(manifest / "manifest_metadata.json"),
        "manifest_validation": receipt, "optimization_seed": args.optimization_seed, "construction_seed": args.construction_seed,
        "inference_seed": args.inference_seed, "k_values": sorted(set(args.ks)), "epochs_limit": epochs,
        "device": str(device), "torch_version": torch.__version__, "numpy_version": np.__version__, "pandas_version": pd.__version__,
        "tf32_enabled": False, "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "shard": {"index": args.shard_index, "count": args.num_shards, "policy": "lexicographic participant IDs strided before training"},
        "precision": "float32 inputs/targets; float64 score aggregation", "bn_policy": "FT updates BN except singleton training batches use eval as in archived calibration code; prediction always eval",
        "model_selection": "only the frozen first-k validation subset; k1 uses final fixed epoch without later-date selection",
        "same_fit_used_for_both_test_protocols": True, "fixed_test_predictions": "subset of the same remaining-date predictions; no second forward pass or refit",
        "inference_policy": "batch size 1; UID-specific fixed inference RNG in a restored-RNG context; controls batch-dependent periods and stochastic attention across k",
        "inference_batch_size": 1,
        "scientific_boundaries": meta["scientific_boundaries"],
        "implementation_sha256": {name: file_sha256(Path(__file__).parent / name) for name in ["run_calibration_ft.py", "manifest_data.py", "revision_model_factory.py", "protocol_io.py", "validate_manifests.py", "run_ft_prepost.py"]}}
    write_json(output / "run_metadata.json", run)
    started = time.monotonic()
    complete_fits = []
    all_metrics = []
    losses = (output / "training_losses.jsonl").open("w", encoding="utf-8")

    def seed_all(seed):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed)

    def construct():
        # Construction RNG is held fixed separately from stochastic fitting.
        seed_all(args.construction_seed)
        model = build_model(args.repo, config["model"])
        model.load_state_dict(initial, strict=True)
        return model.to(device)

    try:
        with csv_writer(output / "predictions.csv.gz", PRED_FIELDS) as prediction_writer, csv_writer(output / "participant_k_metrics.csv", METRIC_FIELDS) as metric_writer:
            for sid in ids:
                rows, x, y = subject_arrays(subjects[sid], meta["data_dir"], "c86_position")
                lookup = {row["window_uid"]: i for i, row in enumerate(rows)}
                tx, ty = torch.from_numpy(x), torch.from_numpy(y)

                def ix(keys):
                    return torch.as_tensor([lookup[key] for key in keys], dtype=torch.long)

                def predict(model, keys):
                    model.eval()
                    loader = DataLoader(TensorDataset(tx[ix(keys)]), batch_size=1, shuffle=False, num_workers=0)
                    values = []
                    python_state, numpy_state = random.getstate(), np.random.get_state()
                    cuda_devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
                    try:
                        with torch.random.fork_rng(devices=cuda_devices), torch.inference_mode():
                            for uid, (bx,) in zip(keys, loader):
                                per_window_seed = int(object_sha256(["per-window-inference-v1", args.inference_seed, sid, uid])[:8], 16)
                                seed_all(per_window_seed)
                                values.append(model(bx.to(device)).detach().cpu().numpy())
                    finally:
                        random.setstate(python_state)
                        np.random.set_state(numpy_state)
                    result = np.concatenate(values)
                    if result.shape != (len(keys), 2) or not np.isfinite(result).all():
                        raise ValueError("Invalid calibration predictions")
                    return result

                frozen = construct()
                seed_all(int(object_sha256(["frozen-inference", args.inference_seed, sid])[:8], 16))
                all_keys = [row["window_uid"] for row in rows]
                before = state_hash(frozen)
                frozen_predictions = predict(frozen, all_keys)
                if state_hash(frozen) != before:
                    raise AssertionError("Frozen inference modified state")
                del frozen
                for k in sorted(set(args.ks)):
                    key = (sid, k)
                    if key not in memberships:
                        continue
                    protocols = memberships[key]
                    remaining = protocols["remaining_dates"]
                    fit_keys, val_keys, test_keys = (remaining.get(name, []) for name in ["fit", "validation", "test"])
                    if not fit_keys or not test_keys:
                        raise AssertionError("Missing fit/test membership")
                    if set(fit_keys + val_keys) & set(test_keys):
                        raise AssertionError("Calibration/test identity overlap")
                    if "fixed22plus" in protocols:
                        for role in ["fit", "validation"]:
                            if protocols["fixed22plus"].get(role, []) != remaining.get(role, []):
                                raise AssertionError("Fixed-test comparison attempted a different fit")
                    model = construct()
                    effective_seed = fit_seed(args.optimization_seed, sid, k)
                    seed_all(effective_seed)
                    generator = torch.Generator().manual_seed(effective_seed)
                    loader = DataLoader(TensorDataset(tx[ix(fit_keys)], ty[ix(fit_keys)]), batch_size=min(batch_size, len(fit_keys)), shuffle=True, generator=generator, num_workers=0)
                    optimizer = torch.optim.AdamW(model.parameters(), lr=float(train_config["lr"]), weight_decay=float(train_config.get("weight_decay", 0)))
                    stopping = StoppingRule(int(early.get("patience", 20)), float(early.get("min_delta", .005)), int(early.get("min_epochs", 15)))
                    best_state = None
                    executed = 0
                    for epoch in range(1, epochs + 1):
                        model.train()
                        loss_sum, n = 0.0, 0
                        for bx, by in loader:
                            bx, by = bx.to(device), by.to(device)
                            optimizer.zero_grad(set_to_none=True)
                            with singleton_batchnorm_eval(model, len(bx), torch):
                                loss = torch.nn.functional.l1_loss(model(bx), by)
                            if not torch.isfinite(loss):
                                raise ValueError("Nonfinite calibration task loss")
                            loss.backward()
                            optimizer.step()
                            loss_sum += float(loss.detach().cpu()) * len(bx)
                            n += len(bx)
                        executed = epoch
                        val_mae = None
                        improved = stop = False
                        if val_keys:
                            validation_predictions = predict(model, val_keys)
                            val_mae = float(np.abs(validation_predictions.astype(np.float64) - y[[lookup[v] for v in val_keys]].astype(np.float64)).mean())
                            improved, stop = stopping.observe(epoch, val_mae)
                            if improved:
                                best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
                        losses.write(json.dumps({"subject_id": sid, "k": k, "epoch": epoch, "task_loss": loss_sum / n, "validation_mae": val_mae, "improved": improved, "stopping": stop, "later_test_labels_used_for_selection": False}) + "\n")
                        losses.flush()
                        if stop:
                            break
                    if best_state is not None:
                        model.load_state_dict(best_state, strict=True)
                    best_epoch = stopping.best_epoch if val_keys else executed
                    selected_state_sha = state_hash(model)
                    # Evaluate all remaining dates once; fixed22+ uses the saved subset.
                    learned_remaining = predict(model, test_keys)
                    if state_hash(model) != selected_state_sha:
                        raise AssertionError("Test inference modified selected state")
                    learned_lookup = {uid: learned_remaining[i] for i, uid in enumerate(test_keys)}
                    personal_mean = y[[lookup[uid] for uid in fit_keys + val_keys]].astype(np.float64).mean(axis=0)
                    fit_record = {"subject_id": sid, "k": k, "effective_fit_seed": effective_seed, "n_fit": len(fit_keys), "n_validation": len(val_keys),
                        "fit_keys_sha256": keys_sha256(fit_keys), "validation_keys_sha256": keys_sha256(val_keys), "best_epoch": best_epoch,
                        "epochs_executed": executed, "selected_state_sha256": selected_state_sha, "test_protocols": {}}
                    for protocol, roles in protocols.items():
                        keys = roles["test"]
                        target = y[[lookup[uid] for uid in keys]].astype(np.float64)
                        variants = {"finetune": np.asarray([learned_lookup[uid] for uid in keys]),
                            "frozen_source": frozen_predictions[[lookup[uid] for uid in keys]],
                            "personal_mean": np.tile(personal_mean, (len(keys), 1))}
                        fit_record["test_protocols"][protocol] = {"n_test": len(keys), "test_keys_sha256": keys_sha256(keys)}
                        for method, predicted in variants.items():
                            predicted = predicted.astype(np.float64)
                            error = np.abs(predicted - target)
                            metric = {"run_id": args.run_id, "model": config["model"]["name"], "method": method, "protocol": protocol,
                                "cohort": args.cohort, "subject_id": sid, "k": k, "optimization_seed": args.optimization_seed,
                                "n_fit": len(fit_keys), "n_validation": len(val_keys), "n_test": len(keys), "fit_keys_sha256": keys_sha256(fit_keys),
                                "validation_keys_sha256": keys_sha256(val_keys), "test_keys_sha256": keys_sha256(keys),
                                "sbp_mae": float(error[:, 0].mean()), "dbp_mae": float(error[:, 1].mean()), "mean_mae": float(error.mean()),
                                "sbp_sum_abs_error": float(error[:, 0].sum()), "dbp_sum_abs_error": float(error[:, 1].sum()),
                                "best_epoch": best_epoch if method == "finetune" else "", "epochs_executed": executed if method == "finetune" else ""}
                            metric_writer.writerow(metric)
                            all_metrics.append(metric)
                            for i, uid in enumerate(keys):
                                row = rows[lookup[uid]]
                                prediction_writer.writerow({"run_id": args.run_id, "model": config["model"]["name"], "method": method,
                                    "protocol": protocol, "cohort": args.cohort, "subject_id": sid, "k": k, "optimization_seed": args.optimization_seed,
                                    "effective_fit_seed": effective_seed, "window_uid": uid, "recorded_date": row["recorded_date"],
                                    "reference_event_id": row["reference_event_id"], "label_available_time": row["label_available_time"],
                                    "sbp": float(target[i, 0]), "dbp": float(target[i, 1]), "sbp_pred": float(predicted[i, 0]), "dbp_pred": float(predicted[i, 1])})
                    complete_fits.append(fit_record)
                    prediction_writer.flush()
                    metric_writer.flush()
                    write_json(output / "completed_fits.json", complete_fits)
                    if args.save_checkpoints:
                        checkpoint_dir = output / "selected_checkpoints"
                        checkpoint_dir.mkdir(exist_ok=True)
                        torch.save({"model_state_dict": model.state_dict(), "model_config": config["model"], "subject_id": sid, "k": k,
                            "canonical_manifest_sha256": run["canonical_manifest_sha256"], "source_checkpoint_sha256": checkpoint_sha,
                            "optimization_seed": args.optimization_seed, "fit_record": fit_record}, checkpoint_dir / ("subject_" + sid + "_k" + str(k) + ".pt"))
                    print("completed calibration %s k=%d (%d epochs, selected %d)" % (sid, k, executed, best_epoch), file=sys.stderr)
                    del model, optimizer
                    gc.collect()
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                del x, y, tx, ty
                gc.collect()
        expected_fits = {(sid, k) for sid in ids for k in set(args.ks) if (sid, k) in memberships}
        if {(row["subject_id"], row["k"]) for row in complete_fits} != expected_fits:
            raise AssertionError("Incomplete participant/k fitting coverage")
        losses.flush()
        run.update({"status": "completed", "elapsed_seconds": time.monotonic() - started, "completed_fits": len(complete_fits),
                    "metric_rows": len(all_metrics), "current_run_keys_match_canonical": True,
                    "output_hashes": {name: file_sha256(output / name) for name in ["predictions.csv.gz", "participant_k_metrics.csv", "completed_fits.json", "training_losses.jsonl"]}})
        write_json(output / "run_metadata.json", run)
        write_json(output / "run_status.json", {"status": "completed", "run_id": args.run_id, "pilot": pilot, "completed_fits": len(complete_fits)})
    except Exception as exc:
        run.update({"status": "failed", "error": type(exc).__name__ + ": " + str(exc)})
        write_json(output / "run_metadata.json", run)
        write_json(output / "run_status.json", {"status": "failed", "run_id": args.run_id, "error": run["error"]})
        raise
    finally:
        losses.close()


if __name__ == "__main__":
    main()
