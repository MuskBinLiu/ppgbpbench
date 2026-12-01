"""Isolated ResNet FT trajectory: predict pre-update, update once, predict post.

Writes actual window keys and states. It does not establish independent cuff
events or label availability; prepared-date order is retrospective unless the
acquisition evidence separately supports a stronger interpretation.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from protocol_io import csv_writer, file_sha256, iter_csv, keys_sha256, object_sha256, read_csv, read_json, write_json
from validate_manifests import validate

PRED_FIELDS = ["protocol", "run_id", "method", "optimization_seed", "effective_subject_seed", "split_seed", "phase", "subject_id", "recorded_date", "day_index", "window_uid", "reference_event_id", "label_available_time", "sbp", "dbp", "sbp_pred", "dbp_pred"]
METRIC_FIELDS = ["run_id", "method", "optimization_seed", "phase", "subject_id", "recorded_date", "day_index", "n_test", "test_keys_sha256", "sbp_mae", "dbp_mae", "mean_mae", "sbp_sum_abs_error", "dbp_sum_abs_error"]


def load_config(path):
    text = Path(path).read_text(encoding="utf-8-sig")
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        import yaml
        return yaml.safe_load(text)


def state_hash(model):
    h = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        value = tensor.detach().cpu().contiguous().numpy()
        h.update(name.encode())
        h.update(str(value.dtype).encode())
        h.update(str(value.shape).encode())
        h.update(value.tobytes())
    return h.hexdigest()


def subject_seed(optimization_seed, subject_id):
    return int(object_sha256(["optimization-seed-v1", optimization_seed, subject_id])[:8], 16)


def main():

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--manifest-dir", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--cohort", choices=["L86", "D18", "E68"], default="L86")
    parser.add_argument("--optimization-seed", type=int, default=42)
    parser.add_argument("--subjects", nargs="+")
    parser.add_argument("--max-stream-dates", type=int)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--save-final-checkpoints", action="store_true")
    args = parser.parse_args()
    import torch
    from torch.utils.data import DataLoader, TensorDataset
    if args.max_stream_dates is not None and args.max_stream_dates < 1:
        raise ValueError("max-stream-dates must be positive")
    if args.threads < 1:
        raise ValueError("threads must be positive")
    out = Path(args.output_dir)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("Refusing to overwrite a nonempty run directory")
    out.mkdir(parents=True, exist_ok=True)
    manifest = Path(args.manifest_dir)
    receipt = validate(manifest, verify_source_files=False)
    meta = read_json(manifest / "manifest_metadata.json")
    config = load_config(args.config)
    cl = config["continual"]
    if cl["method"] != "finetune" or cl.get("history_policy") != "train_only":
        raise ValueError("The initial harness supports only explicit finetune/train_only configurations")
    if config["model"]["name"] != "resnet1d":
        raise ValueError("Initial FT pilot is restricted to ResNet1D; no architecture substitution")
    for config_key, manifest_key in [("calibration_days", "calibration_days"), ("sliding_window_days", "history_days"), ("test_frac", "test_fraction")]:
        if float(cl[config_key]) != float(meta["protocol"][manifest_key]):
            raise ValueError("Configuration/manifest mismatch: " + config_key)
    sys.path.insert(0, str(Path(args.repo) / "src"))
    from models.adapters.resnet1d import build_resnet1d
    torch.set_num_threads(args.threads)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if hasattr(torch.backends.cuda.matmul, "allow_tf32"):
        torch.backends.cuda.matmul.allow_tf32 = False
    if hasattr(torch.backends.cudnn, "allow_tf32"):
        torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; no silent CPU fallback")
    checkpoint_sha = file_sha256(args.checkpoint)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    initial_state = checkpoint.get("model_state_dict", checkpoint.get("state_dict", checkpoint))
    initial_state = {key[7:] if key.startswith("module.") else key: value for key, value in initial_state.items()}
    windows_by_subject = defaultdict(list)
    for row in iter_csv(manifest / "windows.csv.gz"):
        windows_by_subject[row["subject_id"]].append(row)
    ids = sorted(windows_by_subject)
    if args.cohort == "D18":
        ids = [sid for sid in ids if sid in meta["development_selection"]["selected_subjects"]]
    elif args.cohort == "E68":
        ids = [sid for sid in ids if sid in meta["evaluation_subjects"]]
    if args.subjects:
        absent = set(args.subjects) - set(ids)
        if absent:
            raise ValueError("Requested subjects outside the selected cohort: " + str(sorted(absent)))
        ids = [sid for sid in ids if sid in args.subjects]
    if not ids:
        raise ValueError("No participants selected")
    membership = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for row in iter_csv(manifest / "rq4_membership.csv.gz"):
        if row["subject_id"] in ids:
            membership[row["subject_id"]][int(row["date_index"])][row["role"]].append(row["window_uid"])
    steps = {(r["subject_id"], int(r["day_index"])): r for r in read_csv(manifest / "rq4_steps.csv")}
    pilot = bool(args.subjects or args.max_stream_dates is not None)
    run_meta = {"schema": "ppgbpbench.ft-prepost-run.v1", "run_id": args.run_id, "status": "running", "pilot": pilot,
        "eligible_for_primary_tables": not pilot, "cohort": args.cohort, "participants": ids,
        "config_path": str(args.config), "config_sha256": file_sha256(args.config), "config": config,
        "checkpoint_path": str(args.checkpoint), "initialization_checkpoint_sha256": checkpoint_sha,
        "canonical_manifest_sha256": file_sha256(manifest / "manifest_metadata.json"), "manifest_validation": receipt,
        "script_sha256": file_sha256(Path(__file__)), "optimization_seed": args.optimization_seed,
        "effective_subject_seed_rule": "SHA256([optimization-seed-v1, optimization_seed, subject_id]) first 8 hex digits; separate from fixed manifest split seeds",
        "device": str(device), "precision": "float32", "torch_version": torch.__version__, "numpy_version": np.__version__, "pandas_version": pd.__version__,
        "bn_mode": "update during full FT; eval/frozen during both prediction phases", "deterministic_algorithms": "enabled, warn_only=True; no bitwise reproducibility guarantee",
        "input_preparation": "Read stored ppg_filter_norm, cast float32, no new filtering/resampling/normalization/augmentation",
        "history_policy": "train_only; current date train portion plus up to six preceding date training portions",
        "pre_update_primary_baseline": "mean of all previously visible calibration/train labels; no prior heldout labels",
        "scientific_boundaries": meta["scientific_boundaries"],
        "label_access_semantics": "Logical model fitting/selection boundary; retrospective source pickle/manifest storage already contains labels. Raw acquisition/availability times remain unverified."}
    write_json(out / "run_metadata.json", run_meta)
    event_file = (out / "events.jsonl").open("w", encoding="utf-8")
    epoch_file = (out / "training_losses.jsonl").open("w", encoding="utf-8")
    all_metrics = []
    started = time.monotonic()
    train_cfg = cl["training"]
    batch_size = int(train_cfg["batch_size"])
    epochs = int(train_cfg["epochs_per_day"])
    learning_rate = float(train_cfg["lr"])
    decay = float(train_cfg.get("weight_decay", 0.0))

    def event(value):
        event_file.write(json.dumps(value, allow_nan=False) + "\n")
        event_file.flush()

    try:
        with csv_writer(out / "predictions.csv.gz", PRED_FIELDS) as prediction_writer, csv_writer(out / "participant_date_metrics.csv", METRIC_FIELDS) as metric_writer:
            for sid in ids:
                effective_seed = subject_seed(args.optimization_seed, sid)
                random.seed(effective_seed)
                np.random.seed(effective_seed)
                torch.manual_seed(effective_seed)
                if device.type == "cuda":
                    torch.cuda.manual_seed_all(effective_seed)
                generator = torch.Generator().manual_seed(effective_seed)
                model = build_resnet1d(config["model"]["params"])
                model.load_state_dict(initial_state, strict=True)
                model.to(device)
                rows = sorted(windows_by_subject[sid], key=lambda r: int(r["l86_position"]))
                uid_to_index = {row["window_uid"]: i for i, row in enumerate(rows)}
                source_groups = defaultdict(list)
                for i, row in enumerate(rows):
                    source_groups[row["source_file_name"]].append((i, row))
                x = np.empty((len(rows), 1, 1000), dtype=np.float32)
                y = np.asarray([[float(r["sbp"]), float(r["dbp"])] for r in rows], dtype=np.float32)
                for filename, selected in source_groups.items():
                    source_path = Path(meta["data_dir"]) / filename
                    expected_hashes = {row["source_file_sha256"] for _, row in selected}
                    if expected_hashes != {file_sha256(source_path)}:
                        raise ValueError("Source file changed: " + filename)
                    source = pd.read_pickle(source_path)
                    for i, row in selected:
                        raw = source.iloc[int(row["source_row_iloc"])]
                        if str(raw["subject_id"]) != sid or not np.allclose([float(raw["sbp_fix"]), float(raw["dbp_fix"])], [float(row["sbp"]), float(row["dbp"])], rtol=0, atol=1e-10):
                            raise ValueError("Source row/manifest label identity mismatch")
                        waveform = np.asarray(raw["ppg_filter_norm"], dtype=np.float32)
                        if waveform.shape != (1000,) or not np.isfinite(waveform).all():
                            raise ValueError("Invalid prepared waveform")
                        x[i, 0] = waveform
                    del source
                tensors_x, tensors_y = torch.from_numpy(x), torch.from_numpy(y)

                def indices(keys):
                    return torch.as_tensor([uid_to_index[key] for key in keys], dtype=torch.long)

                def train(keys, date_index):
                    if not keys:
                        raise ValueError("Empty update pool")
                    ix = indices(keys)
                    loader = DataLoader(TensorDataset(tensors_x[ix], tensors_y[ix]), batch_size=min(batch_size, len(keys)), shuffle=True, generator=generator, num_workers=0)
                    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=decay)
                    model.train()
                    for epoch in range(epochs):
                        loss_sum, count = 0.0, 0
                        for bx, by in loader:
                            bx, by = bx.to(device), by.to(device)
                            optimizer.zero_grad(set_to_none=True)
                            predicted = model(bx)
                            loss = torch.nn.functional.l1_loss(predicted, by)
                            if not torch.isfinite(loss):
                                raise ValueError("Nonfinite task loss")
                            loss.backward()
                            optimizer.step()
                            loss_sum += float(loss.detach().cpu()) * len(bx)
                            count += len(bx)
                        epoch_file.write(json.dumps({"subject_id": sid, "date_index": date_index, "epoch": epoch + 1, "n_train": len(keys), "task_loss": loss_sum / count, "weighted_penalty": 0.0}) + "\n")
                    epoch_file.flush()

                def predict(keys):
                    ix = indices(keys)
                    loader = DataLoader(TensorDataset(tensors_x[ix]), batch_size=min(batch_size, len(keys)), shuffle=False, num_workers=0)
                    model.eval()
                    results = []
                    with torch.inference_mode():
                        for (bx,) in loader:
                            results.append(model(bx.to(device)).detach().cpu().numpy())
                    predicted = np.concatenate(results)
                    if predicted.shape != (len(keys), 2) or not np.isfinite(predicted).all():
                        raise ValueError("Invalid predictions")
                    return predicted

                def export_prediction(keys, predicted, method, phase, step):
                    target = y[[uid_to_index[key] for key in keys]].astype(np.float64)
                    predicted = np.asarray(predicted, dtype=np.float64)
                    error = np.abs(predicted - target)
                    day_metrics = {"run_id": args.run_id, "method": method, "optimization_seed": args.optimization_seed,
                        "phase": phase, "subject_id": sid, "recorded_date": step["recorded_date"], "day_index": int(step["day_index"]),
                        "n_test": len(keys), "test_keys_sha256": keys_sha256(keys), "sbp_mae": float(error[:, 0].mean()),
                        "dbp_mae": float(error[:, 1].mean()), "mean_mae": float(error.mean()),
                        "sbp_sum_abs_error": float(error[:, 0].sum()), "dbp_sum_abs_error": float(error[:, 1].sum())}
                    metric_writer.writerow(day_metrics)
                    all_metrics.append(day_metrics)
                    for i, key in enumerate(keys):
                        prediction_writer.writerow({"protocol": "rq4_prepost", "run_id": args.run_id, "method": method,
                            "optimization_seed": args.optimization_seed, "effective_subject_seed": effective_seed, "split_seed": int(step["split_seed"]),
                            "phase": phase, "subject_id": sid, "recorded_date": step["recorded_date"], "day_index": int(step["day_index"]),
                            "window_uid": key, "reference_event_id": rows[uid_to_index[key]]["reference_event_id"],
                            "label_available_time": rows[uid_to_index[key]]["label_available_time"],
                            "sbp": float(target[i, 0]), "dbp": float(target[i, 1]), "sbp_pred": float(predicted[i, 0]), "dbp_pred": float(predicted[i, 1])})

                days = membership[sid]
                calibration = meta["protocol"]["calibration_days"]
                past_train = [days[i]["calibration"] for i in range(1, calibration + 1)]
                initial_keys = [key for group in past_train for key in group]
                all_test = {key for roles in days.values() for key in roles.get("test", [])}
                if set(initial_keys) & all_test:
                    raise AssertionError("Calibration/test overlap")
                train(initial_keys, 0)
                seen_training = list(initial_keys)
                initial_mean = y[[uid_to_index[key] for key in initial_keys]].astype(np.float64).mean(axis=0)
                processed = 0
                for date_index in sorted(i for i in days if i > calibration):
                    if args.max_stream_dates is not None and processed >= args.max_stream_dates:
                        break
                    step = steps[(sid, date_index - calibration)]
                    current_train = days[date_index].get("train", [])
                    test_keys = days[date_index]["test"]
                    recent = past_train[-(meta["protocol"]["history_days"] - 1):] if meta["protocol"]["history_days"] > 1 else []
                    update_keys = [key for group in recent for key in group] + current_train
                    if keys_sha256(test_keys) != step["test_keys_sha256"] or keys_sha256(update_keys) != step["update_pool_keys_sha256"]:
                        raise AssertionError("Runner/manifest key disagreement")
                    if set(update_keys) & all_test:
                        raise AssertionError("An evaluation key entered model updating")
                    before = state_hash(model)
                    pre_predictions = predict(test_keys)
                    if state_hash(model) != before:
                        raise AssertionError("Pre-update evaluation changed model buffers/state")
                    export_prediction(test_keys, pre_predictions, "resnet_ft", "pre_update", step)
                    history_mean = y[[uid_to_index[key] for key in seen_training]].astype(np.float64).mean(axis=0)
                    latest_mean = y[[uid_to_index[key] for key in past_train[-1]]].astype(np.float64).mean(axis=0) if past_train[-1] else None
                    for method, mean in [("history_train_mean", history_mean), ("initial_calibration_mean", initial_mean), ("latest_labelled_date_mean", latest_mean)]:
                        if mean is not None:
                            export_prediction(test_keys, np.tile(mean, (len(test_keys), 1)), method, "pre_update", step)
                    prediction_writer.flush()
                    metric_writer.flush()
                    event({"event": "pre_update_predictions_locked", "subject_id": sid, "day_index": int(step["day_index"]), "state_sha256": before,
                           "test_keys_sha256": step["test_keys_sha256"], "prior_training_keys_sha256": keys_sha256(seen_training), "current_date_labels_used_for_model_fitting": False})
                    event({"event": "update_begin", "subject_id": sid, "day_index": int(step["day_index"]), "update_pool_keys_sha256": step["update_pool_keys_sha256"]})
                    train(update_keys, date_index)
                    after = state_hash(model)
                    post_predictions = predict(test_keys)
                    if state_hash(model) != after:
                        raise AssertionError("Post-update evaluation changed model buffers/state")
                    export_prediction(test_keys, post_predictions, "resnet_ft", "post_update", step)
                    if current_train:
                        current_mean = y[[uid_to_index[key] for key in current_train]].astype(np.float64).mean(axis=0)
                        export_prediction(test_keys, np.tile(current_mean, (len(test_keys), 1)), "same_date_train_mean", "post_update", step)
                    else:
                        event({"event": "baseline_undefined_empty_current_train", "subject_id": sid, "day_index": int(step["day_index"])})
                    prediction_writer.flush()
                    metric_writer.flush()
                    event({"event": "post_update_predictions_locked", "subject_id": sid, "day_index": int(step["day_index"]), "state_sha256": after, "test_keys_sha256": step["test_keys_sha256"]})
                    past_train.append(current_train)
                    seen_training.extend(current_train)
                    processed += 1
                if args.save_final_checkpoints:
                    torch.save({"model_state_dict": model.state_dict(), "subject_id": sid, "config": config,
                        "canonical_manifest_sha256": run_meta["canonical_manifest_sha256"], "optimization_seed": args.optimization_seed,
                        "training_keys_sha256": keys_sha256(seen_training), "completed_stream_dates": processed}, out / ("subject_" + sid + "_final.pt"))
                print("completed subject %s (%d stream dates)" % (sid, processed), file=sys.stderr)
                del model, x, y, tensors_x, tensors_y
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
        expected_steps = {(sid, day_index): step for (sid, day_index), step in steps.items()
                          if sid in ids and (args.max_stream_dates is None or day_index <= args.max_stream_dates)}
        for phase in ["pre_update", "post_update"]:
            observed_steps = {(r["subject_id"], r["day_index"]): r for r in all_metrics
                              if r["method"] == "resnet_ft" and r["phase"] == phase}
            if set(observed_steps) != set(expected_steps):
                raise AssertionError("Completed model prediction coverage differs from canonical steps")
            for key, expected_step in expected_steps.items():
                if observed_steps[key]["test_keys_sha256"] != expected_step["test_keys_sha256"] or observed_steps[key]["n_test"] != int(expected_step["n_test"]):
                    raise AssertionError("Final prediction coverage/key mismatch")
        event_file.flush()
        epoch_file.flush()
        run_meta["status"] = "completed"
        run_meta["current_run_test_keys_match_canonical"] = True
        run_meta["completed_participant_date_records"] = len(expected_steps)
        run_meta["completed_test_windows_per_model_phase"] = sum(int(r["n_test"]) for r in expected_steps.values())
        run_meta["elapsed_seconds"] = time.monotonic() - started
        run_meta["metric_rows"] = len(all_metrics)
        run_meta["completed_participants"] = len(ids)
        run_meta["output_hashes"] = {name: file_sha256(out / name) for name in ["predictions.csv.gz", "participant_date_metrics.csv", "events.jsonl", "training_losses.jsonl"]}
        write_json(out / "run_metadata.json", run_meta)
        write_json(out / "run_status.json", {"status": "completed", "pilot": pilot, "run_id": args.run_id, "output_hashes": run_meta["output_hashes"]})
    except Exception as exc:
        run_meta["status"] = "failed"
        run_meta["error"] = type(exc).__name__ + ": " + str(exc)
        write_json(out / "run_metadata.json", run_meta)
        write_json(out / "run_status.json", {"status": "failed", "run_id": args.run_id, "error": run_meta["error"]})
        raise
    finally:
        event_file.close()
        epoch_file.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
