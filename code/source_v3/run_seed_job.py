"""A06v3 from-scratch fit, then separate frozen-best true-patient test scoring."""
from __future__ import annotations
import argparse
import csv
import datetime as dt
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
from identity import read, require, sha, write
from common import activate, checked_preflight, load_campaign, selected_epoch


def cuda():
    import torch
    require(bool(os.environ.get('CUDA_VISIBLE_DEVICES')) and torch.cuda.is_available() and torch.cuda.device_count() == 1, 'Exactly one assigned CUDA GPU; no automatic CPU fallback')
    require(all(int(os.environ.get(k, value)) == int(value) for k, value in [('WORLD_SIZE', '1'), ('RANK', '0'), ('LOCAL_RANK', '0')]), 'Independent source fits require one rank0 process')
    return torch


def train(stage, queue, job):
    preflight = checked_preflight(stage, queue)
    require(os.environ.get('PYTHONHASHSEED') == str(job['optimization_seed']), 'Set optimization PYTHONHASHSEED before Python starts')
    torch = cuda()
    output = Path(job['output_dir'])
    require(not output.exists(), 'All12v3fits must start in new outputs; no old/partial weight reuse or resume')
    output.mkdir(parents=True)
    config = read(stage / job['config'])
    write(output / 'fit_started.json', {'schema': 'ppgbpbench.A06-v3-source-fit-start.v1', 'utc': dt.datetime.now(dt.timezone.utc).isoformat(),
        'job': job, 'queue_sha256': sha(stage / 'queue.json'), 'preflight_sha256': sha(stage / 'preflight.json'), 'config_sha256': job['config_sha256'],
        'identity_manifest_sha256': queue['identity_manifest_sha256'], 'windows_manifest_sha256': preflight['windows_manifest_sha256'],
        'optimization_seed': job['optimization_seed'], 'split_seed': 42, 'initialization': 'from_scratch', 'legacy_fit_or_checkpoint_reused': False,
        'cuda_visible_devices': os.environ['CUDA_VISIBLE_DEVICES'], 'source_test_selection': False, 'true_patient_disjoint': True,
        'gpu_name': torch.cuda.get_device_name(0), 'torch_version': torch.__version__, 'torch_cuda': torch.version.cuda})
    activate(stage)
    from patient_dataset import install_registry
    install_registry()
    from training.train import run_training
    started = time.perf_counter()
    history = run_training(config, resume_path=None)
    # Confirm the saved weights belong to the epoch selected by validation
    # MAE. The separate score command reads this decision before opening test data.
    checkpoint = torch.load(output / 'best.pt', map_location='cpu', weights_only=False)
    epoch, metric = selected_epoch(history['val_mean_mae'])
    require(checkpoint['epoch'] == epoch and math.isclose(checkpoint['best_metric'], metric, rel_tol=0, abs_tol=1e-8), 'Selected checkpoint differs from validation-only history')
    require(checkpoint['config'] == config, 'Checkpoint configuration changed')
    write(output / 'selection_frozen.json', {'schema': 'ppgbpbench.A06-v3-source-selection.v1', 'utc': dt.datetime.now(dt.timezone.utc).isoformat(),
        'job_id': job['id'], 'best_checkpoint_sha256': sha(output / 'best.pt'), 'config_sha256': job['config_sha256'], 'history_sha256': sha(output / 'history.json'),
        'identity_manifest_sha256': queue['identity_manifest_sha256'], 'windows_manifest_sha256': preflight['windows_manifest_sha256'],
        'selection_partition': 'true_patient_grouped_source_val', 'selection_metric': 'mean(SBP_MAE,DBP_MAE)', 'minimum_improvement': .005,
        'best_epoch': epoch, 'best_validation_mean_mae': metric, 'epochs_run': len(history['val_mean_mae']),
        'optimization_seed': job['optimization_seed'], 'split_seed': 42, 'fit_wall_seconds': time.perf_counter() - started,
        'source_test_metrics_used_for_selection': False, 'legacy_fit_or_checkpoint_reused': False,
        'test_scoring_policy': 'Separate command only after this selection receipt; stride4 in newly materialized patient-test order.'})


def score(stage, queue, job):
    preflight = checked_preflight(stage, queue)
    torch = cuda()
    output, config = Path(job['output_dir']), read(stage / job['config'])
    selection = read(output / 'selection_frozen.json')
    require(selection['best_checkpoint_sha256'] == sha(output / 'best.pt') and selection['config_sha256'] == job['config_sha256'] and selection['history_sha256'] == sha(output / 'history.json'), 'Frozen validation checkpoint/history/config changed')
    require(selection['selection_partition'] == 'true_patient_grouped_source_val' and selection['source_test_metrics_used_for_selection'] is False, 'Wrong source selection boundary')
    require(selection['identity_manifest_sha256'] == queue['identity_manifest_sha256'] and selection['windows_manifest_sha256'] == preflight['windows_manifest_sha256'], 'Scoring split identity changed')
    require(not (output / 'source_test_predictions.csv.gz').exists() and not (output / 'source_test_metrics.json').exists(), 'No repeated/overwritten test score output')
    activate(stage)
    import numpy as np
    from torch.utils.data import DataLoader, Subset
    from patient_dataset import build_patient_dataset
    from training.factories import build_model_registry
    from data.collate import collate_bp_samples
    params = dict(config['dataset']['params'], split='test')
    dataset = build_patient_dataset(params)
    # Use every fourth window in the new patient-held-out partition's order.
    # Running each model and seed on these same indices makes scores comparable.
    indices = range(0, len(dataset), 4)
    require(len(indices) == preflight['test_subset']['windows'], 'New test stride4 count differs')
    loader = DataLoader(Subset(dataset, indices), batch_size=config['evaluation']['batch_size'], shuffle=False,
                        num_workers=config['training']['num_workers'], pin_memory=True, collate_fn=collate_bp_samples)
    model = build_model_registry().build(config['model']['name'], config['model'].get('params', {})).to('cuda:0')
    checkpoint = torch.load(output / 'best.pt', map_location='cpu', weights_only=False)
    require(checkpoint['config'] == config, 'Scored checkpoint contains another config')
    model.load_state_dict(checkpoint['model_state_dict'], strict=True);model.eval()
    patient_errors, case_ids = {}, set()
    # The two columns are SBP and DBP. Keep sums over all windows and a
    # separate count and absolute-error sums per patient for equal-patient MAE.
    totals = np.zeros((3, 2), dtype=np.float64);key_hash = hashlib.sha256();n = offset = 0
    path = output / 'source_test_predictions.csv.gz'
    with gzip.open(path, 'xt', encoding='utf-8', newline='') as handle, torch.inference_mode():
        writer = csv.writer(handle)
        writer.writerow(['test_partition_index', 'legacy_global_row', 'patient_id', 'caseid', 'window_uid', 'legacy_window_id', 'target_sbp', 'target_dbp', 'pred_sbp', 'pred_dbp'])
        for batch in loader:
            prediction = model(batch['ppg'].to('cuda:0', non_blocking=True)).detach().cpu().numpy().astype(np.float64)
            target = batch['target_bp'].numpy().astype(np.float64)
            require(prediction.shape == target.shape and np.isfinite(prediction).all(), 'Invalid test predictions')
            error = prediction - target
            totals[0] += np.abs(error).sum(axis=0);totals[1] += error.sum(axis=0);totals[2] += (error ** 2).sum(axis=0)
            for i, meta in enumerate(batch['metadata']):
                patient, case = str(meta['patient_id']), str(meta['caseid']);case_ids.add(case)
                identity = [(offset + i) * 4, int(meta['legacy_global_row']), patient, case, meta['window_uid'], str(meta.get('window_id', '')), *target[i].tolist()]
                writer.writerow(identity + prediction[i].tolist())
                # Hash identities and reference labels independently of predictions.
                # All 12 fits should see an identical scoring stream.
                key_hash.update((json.dumps(identity, separators=(',', ':')) + '\n').encode())
                count, a, b = patient_errors.get(patient, (0, 0., 0.))
                patient_errors[patient] = (count + 1, a + abs(error[i, 0]), b + abs(error[i, 1]))
            offset += len(prediction);n += len(prediction)
    require(n == preflight['test_subset']['windows'] and len(patient_errors) == preflight['test_subset']['patients'], 'Actual new patient test cohort differs')
    # First divide each patient's error sums by that patient's window count.
    # Averaging these rows gives each person one vote, even with multiple cases.
    patient_means = np.asarray([[a / count, b / count] for count, a, b in patient_errors.values()]);bias = totals[1] / n
    stats = {'window_weighted_mae': (totals[0] / n).tolist(), 'window_weighted_bias': bias.tolist(),
        'window_weighted_rmse': np.sqrt(totals[2] / n).tolist(), 'window_weighted_error_sd_ddof1': np.sqrt((totals[2] - n * bias ** 2) / (n - 1)).tolist(),
        'true_patient_equal_weight_mae': patient_means.mean(axis=0).tolist()}
    write(output / 'source_test_metrics.json', {'schema': 'ppgbpbench.A06-v3-patient-test-score.v1', 'job_id': job['id'],
        'selection_frozen_sha256': sha(output / 'selection_frozen.json'), 'best_checkpoint_sha256': selection['best_checkpoint_sha256'],
        'identity_manifest_sha256': queue['identity_manifest_sha256'], 'windows_manifest_sha256': preflight['windows_manifest_sha256'],
        'optimization_seed': job['optimization_seed'], 'split_seed': 42, 'windows': n, 'true_patients': len(patient_errors), 'cases': len(case_ids),
        'source_test_stride': 4, 'scoring_key_and_target_sha256': key_hash.hexdigest(), 'predictions_sha256': sha(path), 'metrics': stats,
        'checkpoint_selection_used_test': False, 'legacy_test_counts_reused': False, 'legacy_fit_or_checkpoint_reused': False})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['validate', 'train', 'score'])
    p.add_argument('--stage', type=Path, default=Path(__file__).resolve().parent)
    p.add_argument('--job')
    a = p.parse_args();stage = a.stage.resolve();queue = load_campaign(stage)
    if a.action == 'validate':
        print(json.dumps({'status': 'A06v3_package_configs_and_identity_validated', 'new_fits': 12, 'training_executed': False}))
    else:
        matches = [j for j in queue['jobs'] if j['id'] == a.job]
        require(len(matches) == 1, 'Choose one exact immutable queue job')
        globals()[a.action](stage, queue, matches[0])
