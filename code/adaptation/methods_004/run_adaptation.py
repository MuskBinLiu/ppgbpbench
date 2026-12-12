"""Manifest-bound ResNet adaptation: D18 development, then frozen-setting E68.

Calibration refits independently at each k. Continual initial5/update5 preserves
one state trajectory for same-key pre/post predictions and final retention.
"""
from __future__ import annotations
import argparse
from collections import defaultdict
import gc
import json
import os
from pathlib import Path
import random
import sys
import time
from config_tools import MANIFEST_SHA, SOURCE_SHA, check_role_gate, check_frozen_run_seeds, hash_object, validate_config
from campaign_scope import pilot_for_scope, require_formal_development, primary_eligible

PRED_FIELDS = ['run_id', 'config_id', 'task', 'cohort', 'subject_id', 'method', 'bn_policy', 'phase', 'protocol',
               'k', 'day_index', 'recorded_date', 'optimization_seed', 'effective_fit_seed', 'split_seed', 'window_uid',
               'reference_event_id', 'label_available_time', 'sbp', 'dbp', 'model_target_sbp', 'model_target_dbp',
               'sbp_pred', 'dbp_pred']
METRIC_FIELDS = ['run_id', 'config_id', 'task', 'cohort', 'subject_id', 'method', 'bn_policy', 'phase', 'protocol',
                 'k', 'day_index', 'optimization_seed', 'n_test', 'test_keys_sha256', 'sbp_mae', 'dbp_mae', 'mean_mae',
                 'sbp_sum_abs_error', 'dbp_sum_abs_error']


class StoppingRule:
    def __init__(self, config):
        self.config, self.best, self.best_epoch, self.stale = config, None, 0, 0
    def observe(self, epoch, value):
        improved = self.best is None or self.best - value > self.config['min_delta']
        if improved:
            self.best, self.best_epoch, self.stale = value, epoch, 0
        else:
            self.stale += 1
        return improved, epoch - 1 >= self.config['min_epochs'] and self.stale >= self.config['patience']


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ['repo', 'manifest-dir', 'config', 'checkpoint', 'output-dir', 'run-id']:
        p.add_argument('--' + name, required=True)
    p.add_argument('--utils-dir', default=str(Path(__file__).resolve().parent.parent))
    p.add_argument('--cohort', choices=['D18', 'E68'], required=True)
    p.add_argument('--settings-receipt')
    p.add_argument('--optimization-seed', type=int, default=42)
    p.add_argument('--construction-seed', type=int, default=42)
    p.add_argument('--inference-seed', type=int, default=42)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--threads', type=int, default=2)
    p.add_argument('--ks', type=int, nargs='+', default=[1, 3, 7, 14, 21, 30])
    p.add_argument('--subjects', nargs='+')
    p.add_argument('--epoch-cap', type=int)
    p.add_argument('--max-stream-dates', type=int)
    p.add_argument('--pilot', action='store_true')
    p.add_argument('--save-checkpoints', action='store_true')
    args = p.parse_args()
    if args.threads < 1 or args.epoch_cap is not None and args.epoch_cap < 1:
        raise ValueError('Invalid threads/epoch cap')
    if args.max_stream_dates is not None and args.max_stream_dates < 1:
        raise ValueError('Invalid stream-date cap')
    if not set(args.ks) <= {1, 3, 7, 14, 21, 30}:
        raise ValueError('Unregistered calibration budget')
    utils = Path(args.utils_dir).resolve()
    sys.path.insert(0, str(utils))
    import numpy as np
    import torch
    from torch.utils.data import DataLoader, TensorDataset
    from manifest_data import subject_arrays
    from protocol_io import csv_writer, file_sha256, iter_csv, keys_sha256, read_json, write_json
    from revision_model_factory import build_model
    from validate_manifests import validate
    from methods import Adaptation, snapshot, state_digest
    manifest, output = Path(args.manifest_dir), Path(args.output_dir)
    config = validate_config(read_json(args.config))
    if file_sha256(manifest / 'manifest_metadata.json') != MANIFEST_SHA:
        raise ValueError('Wrong canonical manifest version')
    validation_receipt = validate(manifest, verify_source_files=False)
    meta = read_json(manifest / 'manifest_metadata.json')
    config_sha = file_sha256(args.config)
    frozen = read_json(args.settings_receipt) if args.settings_receipt else None
    allowed = check_role_gate(args.cohort, config, config_sha, meta, frozen)
    check_frozen_run_seeds(args.cohort, frozen, args.optimization_seed, args.construction_seed, args.inference_seed)
    if file_sha256(args.checkpoint) != SOURCE_SHA:
        raise ValueError('Unexpected source checkpoint; historical ResNet initialization must be explicit')
    if output.exists():
        raise FileExistsError('Refusing existing adaptation output directory')
    torch.set_num_threads(args.threads)
    torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic = False, True
    torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = False, False
    torch.use_deterministic_algorithms(True, warn_only=True)
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; no silent CPU fallback')
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    initial = checkpoint.get('model_state_dict', checkpoint.get('state_dict', checkpoint))
    initial = {name[7:] if name.startswith('module.') else name: value for name, value in initial.items()}
    all_subjects = defaultdict(list)
    for row in iter_csv(manifest / 'windows.csv.gz'):
        if config['task'] == 'continual' or row['in_c86'] == '1':
            all_subjects[row['subject_id']].append(row)
    ids = sorted(set(allowed) & set(all_subjects))
    if set(allowed) - set(ids):
        raise ValueError('The declared cohort lacks source records')
    if args.subjects:
        if set(args.subjects) - set(ids):
            raise ValueError('Requested participant outside the explicit development/evaluation cohort')
        ids = [sid for sid in ids if sid in args.subjects]
    if not ids:
        raise ValueError('Empty participant selection')
    pilot = pilot_for_scope(args.cohort, config, args.ks, args.pilot, args.subjects, args.epoch_cap, args.max_stream_dates)
    if args.cohort == 'D18' and not pilot:
        require_formal_development(config, meta)
    output.mkdir(parents=True)
    config_id = hash_object(config)
    implementation = {str(path): file_sha256(path) for path in [Path(__file__), Path(__file__).with_name('methods.py'),
                      Path(__file__).with_name('config_tools.py'), Path(__file__).with_name('campaign_scope.py'),
                      Path(__file__).resolve().parent.parent / 'campaign_registry.json']}
    for name in ['protocol_io.py', 'manifest_data.py', 'revision_model_factory.py', 'validate_manifests.py']:
        implementation[str(utils / name)] = file_sha256(utils / name)
    for name in ['resnet1d.py', '_common_1d.py']:
        path = Path(args.repo) / 'src/models/adapters' / name
        implementation[str(path)] = file_sha256(path)
    run = {'schema': 'ppgbpbench.adaptation-run.v1', 'status': 'running', 'run_id': args.run_id,
           'config_id': config_id, 'config': config, 'config_sha256': config_sha, 'task': config['task'],
           'cohort': args.cohort, 'participants': ids, 'pilot': pilot, 'eligible_for_primary_tables': primary_eligible(pilot, args.cohort, config),
           'optimization_seed': args.optimization_seed, 'construction_seed': args.construction_seed,
           'inference_seed': args.inference_seed, 'checkpoint_sha256': SOURCE_SHA,
           'canonical_manifest_sha256': MANIFEST_SHA, 'manifest_validation': validation_receipt,
           'canonical_protocol': meta['protocol'],
           'frozen_settings_receipt_sha256': file_sha256(args.settings_receipt) if args.settings_receipt else None,
           'implementation_sha256': implementation, 'k_values': sorted(set(args.ks)),
           'max_stream_dates': args.max_stream_dates, 'epoch_cap': args.epoch_cap,
           'device': str(device), 'torch_version': torch.__version__, 'tf32_enabled': False,
           'python_version': sys.version, 'numpy_version': np.__version__, 'torch_cuda': torch.version.cuda,
           'cudnn_version': torch.backends.cudnn.version(), 'deterministic_algorithms': 'enabled with warn_only=True; no bitwise reproducibility guarantee',
           'fit_seed_policy': 'Calibration SHA256([calibration-optimization-v1,optimization_seed,subject,k]); continual initial SHA256([optimization-seed-v1,optimization_seed,subject]) and separately keyed per-update fitting RNG. Method/BN/hyperparameters are absent from the seed keys.',
           'label_policy': 'Predictions retain original canonical SBP/DBP strings; model targets separately record float32 casts. Metrics use original canonical references in float64.',
           'inference_policy': 'batch1, UID-specific restored RNG, eval; both pre/post use the same key order and inference seeds',
           'model_selection': 'Calibration first-k validation only; k1 fixed epoch cap; continual fixed initial5/update5 without validation or test checkpoint selection.',
           'EWC_reference_policy': 'Calibration pretrained anchor; continual first anchor after initial calibration and a new cumulative anchor after every update; sensitivities use fitting keys only.',
           'scientific_boundaries': meta['scientific_boundaries']}
    write_json(output / 'run_metadata.json', run)
    completed, metric_count = [], [0]
    started = time.monotonic()
    losses = (output / 'training_losses.jsonl').open('x', encoding='utf-8')
    events = (output / 'events.jsonl').open('x', encoding='utf-8')
    def event(value):
        events.write(json.dumps(value, allow_nan=False) + '\n')
        events.flush()
    def seed_all(seed):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if device.type == 'cuda':
            torch.cuda.manual_seed_all(seed)
    def construct(adapt, effective_seed):
        seed_all(args.construction_seed)
        model = build_model(args.repo, config['model'])
        model.load_state_dict(initial, strict=True)
        model.to(device)
        seed_all(effective_seed)
        if not adapt:
            return model
        engine = Adaptation(model, config['method'], config['bn_policy'], **config['method_params'])
        return engine
    memberships = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for row in iter_csv(manifest / ('rq3_membership.csv.gz' if config['task'] == 'calibration' else 'rq4_membership.csv.gz')):
        if row['subject_id'] not in ids:
            continue
        if config['task'] == 'calibration':
            if int(row['k']) in args.ks:
                memberships[(row['subject_id'], int(row['k']))][row['protocol']][row['role']].append(row['window_uid'])
        else:
            memberships[row['subject_id']][int(row['date_index'])][row['role']].append(row['window_uid'])
    steps = {(row['subject_id'], int(row['day_index'])): row for row in iter_csv(manifest / 'rq4_steps.csv')} if config['task'] == 'continual' else {}
    try:
        with csv_writer(output / 'predictions.csv.gz', PRED_FIELDS) as pred_writer, csv_writer(output / 'metrics.csv', METRIC_FIELDS) as metric_writer:
            for sid in ids:
                position = 'c86_position' if config['task'] == 'calibration' else 'l86_position'
                rows, x, y = subject_arrays(all_subjects[sid], meta['data_dir'], position)
                lookup = {row['window_uid']: i for i, row in enumerate(rows)}
                reference_y = np.asarray([[float(row['sbp']), float(row['dbp'])] for row in rows], dtype=np.float64)
                tx, ty = torch.from_numpy(x), torch.from_numpy(y)
                def ix(keys):
                    return torch.as_tensor([lookup[uid] for uid in keys], dtype=torch.long)
                def loader(keys, shuffle, seed):
                    if not keys:
                        raise ValueError('Empty fitting/sensitivity keys')
                    return DataLoader(TensorDataset(tx[ix(keys)], ty[ix(keys)]), batch_size=min(config['training']['batch_size'], len(keys)),
                                      shuffle=shuffle, generator=torch.Generator().manual_seed(seed), num_workers=0)
                def predict(model, keys):
                    model.eval()
                    before = state_digest(model)
                    py_state, np_state = random.getstate(), np.random.get_state()
                    cuda_devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == 'cuda' else []
                    values = []
                    try:
                        with torch.random.fork_rng(devices=cuda_devices), torch.inference_mode():
                            for uid in keys:
                                seed_all(int(hash_object(['per-window-inference-v1', args.inference_seed, sid, uid])[:8], 16))
                                values.append(model(tx[lookup[uid]:lookup[uid] + 1].to(device)).detach().cpu().numpy())
                    finally:
                        random.setstate(py_state)
                        np.random.set_state(np_state)
                    result = np.concatenate(values)
                    if result.shape != (len(keys), 2) or not np.isfinite(result).all() or state_digest(model) != before:
                        raise AssertionError('Prediction shape/values/state integrity failure')
                    return result
                def export(keys, predicted, method, phase, protocol, effective_seed, k='', day_index=''):
                    target = reference_y[[lookup[uid] for uid in keys]]
                    predicted = np.asarray(predicted, dtype=np.float64)
                    error = np.abs(predicted - target)
                    metric = {'run_id': args.run_id, 'config_id': config_id, 'task': config['task'], 'cohort': args.cohort,
                              'subject_id': sid, 'method': method, 'bn_policy': config['bn_policy'], 'phase': phase, 'protocol': protocol,
                              'k': k, 'day_index': day_index, 'optimization_seed': args.optimization_seed, 'n_test': len(keys),
                              'test_keys_sha256': keys_sha256(keys), 'sbp_mae': float(error[:, 0].mean()), 'dbp_mae': float(error[:, 1].mean()),
                              'mean_mae': float(error.mean()), 'sbp_sum_abs_error': float(error[:, 0].sum()), 'dbp_sum_abs_error': float(error[:, 1].sum())}
                    metric_writer.writerow(metric)
                    metric_count[0] += 1
                    for i, uid in enumerate(keys):
                        row = rows[lookup[uid]]
                        prediction_row = {key: metric[key] for key in ['run_id', 'config_id', 'task', 'cohort', 'subject_id', 'method', 'bn_policy',
                                              'phase', 'protocol', 'k', 'day_index', 'optimization_seed']}
                        prediction_row.update({
                            'effective_fit_seed': effective_seed, 'window_uid': uid, 'recorded_date': row['recorded_date'],
                            'split_seed': int(steps[(sid, int(day_index))]['split_seed']) if config['task'] == 'continual' else '',
                            'reference_event_id': row['reference_event_id'], 'label_available_time': row['label_available_time'],
                            'sbp': row['sbp'], 'dbp': row['dbp'], 'model_target_sbp': float(y[lookup[uid], 0]),
                            'model_target_dbp': float(y[lookup[uid], 1]), 'sbp_pred': float(predicted[i, 0]), 'dbp_pred': float(predicted[i, 1])})
                        pred_writer.writerow(prediction_row)
                    pred_writer.flush()
                    metric_writer.flush()
                def fit(engine, keys, val_keys, seed, epochs, unit):
                    seed_all(seed)
                    before = snapshot(engine.model)
                    initial_state_sha = state_digest(engine.model)
                    engine.start_fit()
                    optimizer = engine.optimizer(config['training']['lr'], config['training']['weight_decay'])
                    train_loader = loader(keys, True, seed)
                    stopping, best_state = StoppingRule(config['early_stopping']), None
                    cumulative_task = cumulative_penalty = 0.0
                    for epoch in range(1, epochs + 1):
                        terms = engine.train_epoch(train_loader, optimizer)
                        cumulative_task += terms['task_loss_sum']
                        cumulative_penalty += terms['weighted_penalty_sum']
                        val_mae, improved, stop = None, False, False
                        if val_keys:
                            val_mae = float(np.abs(predict(engine.model, val_keys).astype(np.float64) - reference_y[[lookup[uid] for uid in val_keys]]).mean())
                            improved, stop = stopping.observe(epoch, val_mae)
                            if improved:
                                best_state = {name: value.detach().cpu().clone() for name, value in engine.model.state_dict().items()}
                        record = dict(terms, subject_id=sid, unit=unit, method=config['method'], bn_policy=config['bn_policy'], epoch=epoch,
                                      validation_mae=val_mae, improved=improved, stopping=stop,
                                      fit_cumulative_weighted_to_task_ratio=cumulative_penalty / cumulative_task if cumulative_task else None,
                                      fitting_keys_sha256=keys_sha256(keys), validation_keys_sha256=keys_sha256(val_keys),
                                      later_test_labels_used_for_selection=False)
                        losses.write(json.dumps(record, allow_nan=False) + '\n')
                        losses.flush()
                        if stop:
                            break
                    if best_state is not None:
                        engine.model.load_state_dict(best_state, strict=True)
                    return {'subject_id': sid, 'unit': unit, 'effective_fit_seed': seed, 'n_fit': len(keys), 'n_validation': len(val_keys),
                            'fitting_keys_sha256': keys_sha256(keys), 'validation_keys_sha256': keys_sha256(val_keys),
                            'epochs_executed': epoch, 'best_epoch': stopping.best_epoch if val_keys else epoch,
                            'initial_state_sha256': initial_state_sha,
                            'selected_state_sha256': state_digest(engine.model), 'declaration': engine.declaration(),
                            'state_changes': engine.audit_changes(before),
                            'fit_cumulative_weighted_to_task_ratio': cumulative_penalty / cumulative_task if cumulative_task else None}
                # Calibration fits start fresh at each k (number of recorded dates). Both
                # test protocols below reuse that fit, so a change in test coverage does not retrain it.
                if config['task'] == 'calibration':
                    frozen_model = construct(False, args.optimization_seed)
                    source_predictions = predict(frozen_model, [row['window_uid'] for row in rows])
                    del frozen_model
                    for k in sorted(set(args.ks)):
                        protocols = memberships.get((sid, k))
                        if not protocols:
                            continue
                        roles = protocols['remaining_dates']
                        fitting, validation, test = roles['fit'], roles.get('validation', []), roles['test']
                        if set(fitting + validation) & set(test) or k == 1 and validation:
                            raise AssertionError('Invalid prefix-only calibration split')
                        seed = int(hash_object(['calibration-optimization-v1', args.optimization_seed, sid, k])[:8], 16)
                        engine = construct(True, seed)
                        if config['method'] == 'ewc':
                            engine.estimate_reference(loader(fitting, False, seed), keys_sha256(fitting), 'calibration_pretrained_anchor')
                        epochs = min(config['training']['epochs'], args.epoch_cap) if args.epoch_cap else config['training']['epochs']
                        record = fit(engine, fitting, validation, seed, epochs, 'k' + str(k))
                        learned = predict(engine.model, test)
                        learned_map = {uid: learned[i] for i, uid in enumerate(test)}
                        # The personal-mean baseline uses all reference labels observed in the prefix,
                        # including validation windows. The frozen model uses only its source weights.
                        mean = reference_y[[lookup[uid] for uid in fitting + validation]].mean(axis=0)
                        record['test_protocols'] = {}
                        for protocol, membership in protocols.items():
                            if membership['fit'] != fitting or membership.get('validation', []) != validation:
                                raise AssertionError('Fixed-test protocol attempted a different fit')
                            keys = membership['test']
                            record['test_protocols'][protocol] = {'keys_sha256': keys_sha256(keys), 'n_test': len(keys)}
                            export(keys, [learned_map[uid] for uid in keys], config['method'], 'post_calibration', protocol, seed, k=k)
                            export(keys, source_predictions[[lookup[uid] for uid in keys]], 'frozen_source', 'post_calibration', protocol, seed, k=k)
                            export(keys, np.tile(mean, (len(keys), 1)), 'personal_mean', 'post_calibration', protocol, seed, k=k)
                        completed.append(record)
                        write_json(output / 'completed_units.json', completed)
                        if args.save_checkpoints:
                            torch.save({'model_state_dict': engine.model.state_dict(), 'config': config, 'unit': record,
                                        'source_checkpoint_sha256': SOURCE_SHA, 'manifest_sha256': MANIFEST_SHA}, output / (sid + '_k' + str(k) + '.pt'))
                        del engine
                        gc.collect()
                        if device.type == 'cuda':
                            torch.cuda.empty_cache()
                else:
                    seed = int(hash_object(['optimization-seed-v1', args.optimization_seed, sid])[:8], 16)
                    engine = construct(True, seed)
                    # Continual adaptation carries one model forward through this participant's
                    # dates. Initial calibration, each later update, and final retention share it.
                    dates = memberships[sid]
                    calibration_dates = int(meta['protocol']['calibration_days'])
                    past_train = [dates[i]['calibration'] for i in range(1, calibration_dates + 1)]
                    initial_keys = [uid for group in past_train for uid in group]
                    all_test = {uid for roles in dates.values() for uid in roles.get('test', [])}
                    if set(initial_keys) & all_test:
                        raise AssertionError('Initial calibration overlaps a held-out identity')
                    initial_epochs = min(5, args.epoch_cap) if args.epoch_cap else 5
                    initial_record = fit(engine, initial_keys, [], seed, initial_epochs, 'initial_calibration')
                    if config['method'] == 'ewc':
                        engine.estimate_reference(loader(initial_keys, False, seed), keys_sha256(initial_keys), 'continual_after_initial_calibration')
                    initial_record['state_changes']['accumulated_sensitivity_references'] = [r['receipt'] for r in engine.references]
                    initial_record['test_protocols'] = {}
                    completed.append(initial_record)
                    write_json(output / 'completed_units.json', completed)
                    seen_training = list(initial_keys)
                    initial_mean = reference_y[[lookup[uid] for uid in initial_keys]].mean(axis=0)
                    processed = []
                    state_seed = seed
                    for date_index in sorted(i for i in dates if i > calibration_dates):
                        if args.max_stream_dates is not None and len(processed) >= args.max_stream_dates:
                            break
                        day_index = date_index - calibration_dates
                        step = steps[(sid, day_index)]
                        current_train, test = dates[date_index].get('train', []), dates[date_index]['test']
                        history_days = int(meta['protocol']['history_days'])
                        recent = past_train[-(history_days - 1):] if history_days > 1 else []
                        update = [uid for group in recent for uid in group] + current_train
                        if keys_sha256(update) != step['update_pool_keys_sha256'] or keys_sha256(test) != step['test_keys_sha256']:
                            raise AssertionError('Continual trajectory differs from the canonical split')
                        if set(update) & all_test:
                            raise AssertionError('A held-out identity entered continual updating')
                        before = state_digest(engine.model)
                        # Record the pre-update score before fitting on today's training windows.
                        # The post-update score will use these same held-out window identities.
                        pre = predict(engine.model, test)
                        export(test, pre, config['method'], 'pre_update', 'rq4_prepost', state_seed, day_index=day_index)
                        history_mean = reference_y[[lookup[uid] for uid in seen_training]].mean(axis=0)
                        export(test, np.tile(history_mean, (len(test), 1)), 'history_train_mean', 'pre_update', 'rq4_prepost', seed, day_index=day_index)
                        export(test, np.tile(initial_mean, (len(test), 1)), 'initial_calibration_mean', 'pre_update', 'rq4_prepost', seed, day_index=day_index)
                        if past_train[-1]:
                            latest_mean = reference_y[[lookup[uid] for uid in past_train[-1]]].mean(axis=0)
                            export(test, np.tile(latest_mean, (len(test), 1)), 'latest_labelled_date_mean', 'pre_update', 'rq4_prepost', seed, day_index=day_index)
                        event({'event': 'pre_update_predictions_locked', 'subject_id': sid, 'day_index': day_index,
                               'method': config['method'], 'state_sha256': before, 'test_keys_sha256': keys_sha256(test),
                               'prior_training_keys_sha256': keys_sha256(seen_training),
                               'current_date_labels_used_for_model_fitting': False})
                        event({'event': 'update_begin', 'subject_id': sid, 'day_index': day_index,
                               'fitting_keys_sha256': keys_sha256(update)})
                        update_seed = int(hash_object(['adaptation-continual-update-v1', args.optimization_seed, sid, day_index])[:8], 16)
                        update_epochs = min(5, args.epoch_cap) if args.epoch_cap else 5
                        record = fit(engine, update, [], update_seed, update_epochs, 'day' + str(day_index))
                        if config['method'] == 'ewc':
                            engine.estimate_reference(loader(update, False, update_seed), keys_sha256(update), 'continual_after_day' + str(day_index))
                        record['state_changes']['accumulated_sensitivity_references'] = [r['receipt'] for r in engine.references]
                        after = state_digest(engine.model)
                        record['pre_update_state_sha256'] = before
                        record['post_update_state_sha256'] = after
                        record['test_protocols'] = {'rq4_prepost': {'keys_sha256': keys_sha256(test), 'n_test': len(test)}}
                        export(test, predict(engine.model, test), config['method'], 'post_update', 'rq4_prepost', update_seed, day_index=day_index)
                        if current_train:
                            current_mean = reference_y[[lookup[uid] for uid in current_train]].mean(axis=0)
                            export(test, np.tile(current_mean, (len(test), 1)), 'same_date_train_mean', 'post_update', 'rq4_prepost', seed, day_index=day_index)
                        event({'event': 'post_update_predictions_locked', 'subject_id': sid, 'day_index': day_index,
                               'state_sha256': after, 'test_keys_sha256': keys_sha256(test)})
                        completed.append(record)
                        write_json(output / 'completed_units.json', completed)
                        past_train.append(current_train)
                        seen_training.extend(current_train)
                        processed.append((day_index, test))
                        state_seed = update_seed
                    # Revisit each earlier test set with the final model to measure retention.
                    # Comparing this result with its original post-update score keeps the test set fixed.
                    final_state = state_digest(engine.model)
                    for day_index, test in processed:
                        export(test, predict(engine.model, test), config['method'], 'retention_final', 'rq4_prepost', state_seed, day_index=day_index)
                    event({'event': 'trajectory_complete', 'subject_id': sid, 'processed_stream_dates': len(processed),
                           'final_state_sha256': final_state, 'heldout_labels_used_for_fitting_or_selection': False})
                    if args.save_checkpoints:
                        torch.save({'model_state_dict': engine.model.state_dict(), 'config': config, 'subject_id': sid,
                                    'source_checkpoint_sha256': SOURCE_SHA, 'manifest_sha256': MANIFEST_SHA,
                                    'final_state_sha256': final_state}, output / (sid + '_continual_final.pt'))
                    del engine
                    gc.collect()
                    if device.type == 'cuda':
                        torch.cuda.empty_cache()
                del tx, ty, x, y
                gc.collect()
        run.update(status='completed', completed_units=len(completed), metric_rows=metric_count[0], elapsed_seconds=time.monotonic() - started,
                   output_hashes={name: file_sha256(output / name) for name in ['predictions.csv.gz', 'metrics.csv', 'training_losses.jsonl', 'events.jsonl', 'completed_units.json']})
        write_json(output / 'run_metadata.json', run)
        write_json(output / 'run_status.json', {'status': 'completed', 'pilot': pilot, 'eligible_for_primary_tables': primary_eligible(pilot, args.cohort, config)})
    except Exception as exc:
        run.update(status='failed', error=type(exc).__name__ + ': ' + str(exc))
        write_json(output / 'run_metadata.json', run)
        write_json(output / 'run_status.json', {'status': 'failed', 'error': run['error']})
        raise
    finally:
        losses.close()
        events.close()


if __name__ == '__main__':
    main()
