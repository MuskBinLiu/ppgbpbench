"""CPU-only full13 fixed-setting C86 analysis; no partial scientific output.

The original ResNet validator/math module is SHA-pinned and never modified.
No Torch, checkpoint deserialization, training, network or synthetic-output mode.
"""
from __future__ import annotations

import argparse
import copy
import csv
import datetime as dt
import gzip
import hashlib
import importlib.util
import itertools
import json
from pathlib import Path, PurePosixPath
import runpy
import sys
from types import SimpleNamespace
import uuid

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
KS = [1, 3, 7, 14, 21, 30]
FIXED_KS = KS[:-1]
METHODS = ['finetune', 'frozen_source', 'personal_mean']
TARGETS = ['SBP', 'DBP', 'Mean']
NEW_MODELS = ['vit1d', 'tsl_itransformer', 'tsl_film', 'tsl_autoformer', 'tsl_dlinear', 'tsl_fedformer',
              'tsl_frets', 'tsl_informer', 'tsl_patchtst', 'tsl_timemixer', 'tsl_timesnet', 'mamba2']
ALL_MODELS = ['resnet1d'] + NEW_MODELS
CODE = ['run_calibration_ft.py', 'manifest_data.py', 'revision_model_factory.py', 'audit_calibration_run.py',
        'protocol_io.py', 'validate_manifests.py', 'run_ft_prepost.py', 'revision_model_factory_v2.py']
PINS = {
    'math_script': '83b8456a8607140abde070b9208487589d1183ec39a5b5054d7825bc3ff10bff',
    'queue': '10dca039f485d4405c68ac43d8a35d58b94f27aeb788ca6e8f5265d1df9a4ade',
    'equivalence_receipt': '5bea8d9fd43e65a8e3aaeb58ba5a537dcbaf6899b982d7b991a73da6811e3138',
    'resnet_statistics_audit': 'b9ba15bbe58bab53abb747086c077c0e41c14c69cf8cb3bcbadf6e9bcbb1a230',
    'canonical_manifest': 'ae5a73ab75caa2176fe6dc0e8ee96ddb6b57c695fb9358c8bd4b164ed8bff0bc',
    'source_snapshot': '873d77bef6d202d467fdf9f10c0c6aa23135230585018a1522e929e9f5e3a2a0',
}
FIXED_TRAINING = {'epochs': 100, 'early_stopping': {'patience': 20, 'min_delta': .005, 'min_epochs': 15, 'val_ratio': .15},
                  'batch_size': 32, 'lr': .001, 'weight_decay': 0.0}
EXPECTED_COVERAGE = dict(zip(KS, [(86, 122339), (86, 108141), (69, 82547), (52, 49400), (45, 26224), (16, 8189)]))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def object_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode('utf-8')).hexdigest()


def iter_csv(path):
    opener = gzip.open if str(path).endswith('.gz') else open
    with opener(path, 'rt', encoding='utf-8-sig', newline='') as f:
        yield from csv.DictReader(f)


def relative_file(directory, name):
    p = PurePosixPath(name)
    require(not p.is_absolute() and '..' not in p.parts, 'Unsafe package path')
    result = (Path(directory) / Path(*p.parts)).resolve()
    require(Path(directory).resolve() in result.parents, 'Package path escapes')
    return result


def rebased(path, remote_root, local_root):
    p = PurePosixPath(path).relative_to(PurePosixPath(remote_root))
    require(p.parts and '..' not in p.parts, 'Unsafe downloaded path mapping')
    return Path(local_root).joinpath(*p.parts)


class Ledger:
    def __init__(self):
        self.files = {}

    def bind(self, path, expected=None):
        p = Path(path).resolve()
        digest = sha(p)
        require(expected is None or digest == expected, 'Input SHA mismatch: ' + str(p))
        prior = self.files.get(str(p))
        require(prior is None or prior['sha256'] == digest, 'Input changed during analysis')
        self.files[str(p)] = {'sha256': digest, 'bytes': p.stat().st_size}
        return digest

    def recheck(self):
        for path, info in self.files.items():
            require(sha(path) == info['sha256'], 'Bound input changed before output commit: ' + path)


def load_math(path):
    require(sha(path) == PINS['math_script'], 'Original ResNet validator/math source changed')
    spec = importlib.util.spec_from_file_location('pinned_original_resnet_statistics', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def validate_complete_campaign(terminal, queue):
    require(terminal['schema'] == 'ppgbpbench.calibration12-worker-status.v1' and terminal['status'] == 'succeeded', 'Twelve-model campaign is not actually complete')
    require(terminal['queue_sha256'] == PINS['queue'] and queue['model_order'] == NEW_MODELS, 'Wrong registered campaign')
    rows = terminal['completed_models']
    require([v['model'] for v in rows] == NEW_MODELS and len({v['model'] for v in rows}) == 12, 'Full13 gate requires every model including Mamba')
    require(terminal['new_formal_fits'] == 4248 and terminal['technical_pilot_fits'] == 24 and terminal['original_resnet_fits_audited'] == 354 and terminal['potential_all13_personal_fits'] == 4602, 'Complete13 fit inventory differs')
    require(terminal['all13_synthesis_requires_separate_ResNet_equivalence_receipt'] is True, 'Original ResNet provenance boundary missing')
    for row, registered in zip(rows, queue['models']):
        require(row['formal_fits'] == 354 and row['pilot_fits'] == 2 and row['checkpoint_sha256'] == registered['checkpoint_sha256'], 'Partial/pilot or different checkpoint model')
    return {v['model']: v for v in rows}


def validate_equivalence(receipt, queue, model_manifest):
    require(receipt['remote_exit_code'] == 0, 'ResNet equivalence process failed')
    result = receipt['result']
    require(result['schema'] == 'ppgbpbench.resnet-factory-provenance-technical-audit.v1' and result['status'] == 'passed_provenance_and_synthetic_CPU_technical_comparison', 'No actual ResNet equivalence proof')
    require(result['original_run_used_v2_claimed'] is False and result['actual_training_runs_executed'] == 0, 'Original ResNet must retain original factory identity')
    old, pins = queue['reused_resnet'], result['registered_pins']
    resnet = model_manifest['resnet1d']
    for key, expected in [('plan', old['plan_sha256']), ('original_config', old['config_sha256']), ('checkpoint', old['checkpoint_sha256']),
                          ('v2_config', resnet['calibration_config_sha256']), ('snapshot_manifest', queue['source_snapshot_manifest_sha256']),
                          ('v2_bundle', queue['calibration13_bundle_manifest_sha256'])]:
        require(pins[key] == expected, 'Equivalence proof uses another ' + key)
    deps = result['source_dependency_checks']
    require({v['relative_path'] for v in deps} == {'src/models/adapters/resnet1d.py', 'src/models/adapters/_common_1d.py'}, 'Incomplete ResNet source equivalence')
    require(all(v['same_sha256'] is True and v['original_mtime_before_job0'] is True and v['original']['sha256'] == v['A06_snapshot']['sha256'] for v in deps), 'ResNet source or prelaunch provenance differs')
    config, technical = result['configuration_check'], result['technical_comparison']
    require(config['effective_model_parameters_equal'] is True and config['calibration_scaling_settings_equal'] is True and config['construction_seed'] == 42, 'ResNet effective configuration is not equivalent')
    require(len(technical['bitwise_equal_digest_checks']) == 10 and all(v is True for v in technical['bitwise_equal_digest_checks'].values()) and technical['same_synthetic_L1_loss'] is True, 'ResNet technical equivalence did not pass')
    return result


def expected_plan(queue, row, subjects, keys, remote_package, local_package):
    key = row['benchmark_model_key']
    root = PurePosixPath(queue['runtime_root'])
    package = PurePosixPath(remote_package)
    output = root / 'models' / key / 'formal'
    bundle = package / 'bundle13'
    implementation = {name: sha(Path(local_package) / 'bundle13' / name) for name in CODE}
    implementation['configs/' + row['calibration_config']] = row['calibration_config_sha256']
    paths = {kind: {'path': str(bundle / 'configs' / row[kind]), 'sha256': row[kind + '_sha256'], 'manifest_relative_path': row[kind]}
             for kind in ['calibration_config', 'saved_source_config']}
    pilot_subject = queue['pilot']['subject']
    pilot = [queue['python'], str(bundle / 'run_calibration_ft.py'), '--repo', str(PurePosixPath(queue['source_stage']) / 'code_snapshot'),
             '--manifest-dir', queue['manifest_dir'], '--config', paths['calibration_config']['path'], '--checkpoint', row['checkpoint_path'],
             '--output-dir', str(root / 'models' / key / 'pilot'), '--run-id', 'technical_' + key + '_D18_' + pilot_subject + '_k1k3_cap2',
             '--cohort', 'D18', '--subjects', pilot_subject, '--ks', '1', '3', '--epoch-cap', '2', '--pilot', '--device', 'cuda:0',
             '--optimization-seed', '42', '--construction-seed', '42', '--inference-seed', '42']
    unit = {'unit_id': 'job00_unit000', 'subjects': subjects, 'native_shard_index': 0, 'native_shard_count': 1,
            'run_dir': str(output / 'job_00/job00_unit000'), 'run_id': 'c86_v2_' + key + '_s42_job00_unit000', 'expected_fit_keys': [list(v) for v in keys]}
    return {'schema': 'ppgbpbench.calibration-shard-plan.v1', 'cohort': 'C86', 'all_cohort_subjects': subjects, 'planned_subjects': subjects, 'k_values': KS,
            'policy': 'stride', 'num_jobs': 1, 'manifest_dir': queue['manifest_dir'], 'canonical_manifest_sha256': queue['canonical_manifest_sha256'],
            'bundle_dir': str(bundle), 'repo': str(PurePosixPath(queue['source_stage']) / 'code_snapshot'),
            'config': paths['calibration_config']['path'], 'config_sha256': row['calibration_config_sha256'],
            'checkpoint': row['checkpoint_path'], 'checkpoint_sha256': row['checkpoint_sha256'], 'implementation_sha256': implementation,
            'controller_sha256': queue['controller_sha256'], 'output_root': str(output), 'optimization_seed': 42, 'construction_seed': 42, 'inference_seed': 42,
            'split_seed_source': 'Frozen canonical manifest; not optimization seed.',
            'primary_scope': 'Original fixed FT setting with exact v2 source checkpoint; no tuning or E68 score selection.',
            'expected_full_fit_keys': [list(v) for v in keys], 'jobs': [{'job_index': 0, 'subjects': subjects, 'units': [unit], 'job_dir': str(output / 'job_00')}],
            'registered_model': row, 'new_inference_policy': queue['inference_policy'], 'not_historical_execution_reconstruction': True,
            'resolved_config_artifacts': paths, 'technical_pilot_command': pilot}


def validate_new_merge(plan, audit, record, expected):
    require(set(plan) == set(expected) | {'created_utc'} and all(plan[k] == v for k, v in expected.items()), 'Immutable materialized model plan differs from reviewed queue')
    require(audit['schema'] == 'ppgbpbench.calibration-shard-merge.v1' and audit['status'] == 'passed' and audit['coverage'] == 'complete_C86_six_budgets' and audit['eligible_for_full_cohort_primary_tables'] is True, 'Single-shard model is partial/nonprimary')
    require(audit['plan_sha256'] == record['plan_sha256'], 'Merge uses another plan')
    for key in ['canonical_manifest_sha256', 'checkpoint_sha256', 'config_sha256', 'optimization_seed', 'k_values']:
        require(audit[key] == expected[key], 'Merge scope differs: ' + key)
    require(audit['completed_subjects'] == expected['all_cohort_subjects'] and audit['missing_subjects'] == [] and audit['missing_job_statuses'] == [], 'Incomplete model participant coverage')
    require(audit['completed_personal_fits'] == 354 and audit['accepted_unit_ids'] == ['job00_unit000'], 'Wrong single-shard fit/unit inventory')
    require(audit['score_groups'] == 1737 and audit['output_row_counts'] == {'predictions.csv.gz': 1583880, 'participant_k_metrics.csv': 1737}, 'Wrong full-model raw coverage')
    require(set(audit['output_sha256']) == {'predictions.csv.gz', 'participant_k_metrics.csv'}, 'Wrong merged output inventory')


def validate_prediction_identity(rows, keys, windows, run_id, effective_seed, registry_name):
    require([v['window_uid'] for v in rows] == keys and len(keys) == len(set(keys)), 'Raw UID order/duplicates differ')
    target, predicted = np.empty((len(rows), 2)), np.empty((len(rows), 2))
    for i, row in enumerate(rows):
        window = windows[row['window_uid']]
        require(row['run_id'] == run_id and row['cohort'] == 'C86' and row['model'] == registry_name and int(row['optimization_seed']) == 42 and int(row['effective_fit_seed']) == effective_seed, 'Raw model/run/seed differs')
        require(row['subject_id'] == window['subject_id'] and row['recorded_date'] == window['date'] and not row['reference_event_id'] and not row['label_available_time'], 'Raw participant/date/availability differs')
        target[i], predicted[i] = [float(row['sbp']), float(row['dbp'])], [float(row['sbp_pred']), float(row['dbp_pred'])]
        require(np.array_equal(target[i], window['target']) and np.isfinite(predicted[i]).all(), 'Canonical float32 label differs or nonfinite prediction')
    return target, predicted


def validate_training_logs(fits, path, training=FIXED_TRAINING):
    groups = {}
    with Path(path).open(encoding='utf-8') as f:
        for line in f:
            log = json.loads(line)
            groups.setdefault((log['subject_id'], int(log['k'])), []).append(log)
    require(set(groups) == {(v['subject_id'], int(v['k'])) for v in fits}, 'Training log fit inventory differs')
    for fit in fits:
        logs = groups[(fit['subject_id'], int(fit['k']))]
        require([v['epoch'] for v in logs] == list(range(1, fit['epochs_executed'] + 1)), 'Noncontiguous or missing training epochs')
        best, best_epoch, stale = None, 0, 0
        for log in logs:
            require(log['later_test_labels_used_for_selection'] is False and np.isfinite(log['task_loss']), 'Test selection claim or nonfinite task log')
            improved = stop = False
            if fit['n_validation']:
                value = log['validation_mae']
                require(value is not None and np.isfinite(value), 'Missing/nonfinite prefix validation MAE')
                improved = best is None or best - value > training['early_stopping']['min_delta']
                if improved:
                    best, best_epoch, stale = value, log['epoch'], 0
                else:
                    stale += 1
                stop = log['epoch'] - 1 >= training['early_stopping']['min_epochs'] and stale >= training['early_stopping']['patience']
            else:
                require(log['validation_mae'] is None, 'k1 acquired validation labels')
            require(log['improved'] is improved and log['stopping'] is stop, 'Stopping log disagrees with frozen prefix-only rule')
            require(not stop or log is logs[-1], 'Training continued after declared stopping')
        executed = fit['epochs_executed']
        require(1 <= executed <= training['epochs'] and (executed == training['epochs'] or logs[-1]['stopping'] is True), 'Truncated fit is not complete')
        require(fit['best_epoch'] == (best_epoch if fit['n_validation'] else executed), 'Selected epoch differs from prefix validation rule')


class ModelInputs:
    """Standalone one-shard validator; no inheritance/monkeypatch of ResNet."""
    def __init__(self, context, row, record, subjects, keys):
        self.context, self.row, self.record = context, row, record
        self.root = context.root / 'models' / row['benchmark_model_key'] / 'formal'
        self.merged, self.units, self.fits, self.subject_unit = self.root / 'merged_complete', [], {}, {}
        self.bind = context.ledger.bind
        self.plan = read(self.root / 'shard_plan.json')
        self.bind(self.root / 'shard_plan.json', record['plan_sha256'])
        self.audit = read(self.merged / 'merge_audit.json')
        self.bind(self.merged / 'merge_audit.json', record['merge_audit_sha256'])
        expected = expected_plan(context.queue, row, subjects, keys, context.spec['remote_package_dir'], context.package)
        validate_new_merge(self.plan, self.audit, record, expected)
        for name, digest in self.plan['implementation_sha256'].items():
            self.bind(relative_file(context.package / 'bundle13', name), digest)
        job = self.plan['jobs'][0]
        jobdir = rebased(job['job_dir'], self.plan['output_root'], self.root)
        terminal = read(jobdir / 'terminal.json')
        self.bind(jobdir / 'terminal.json')
        self.bind(jobdir / 'job_status.json')
        require(terminal == read(jobdir / 'job_status.json'), 'Single-shard terminal and status differ')
        require(terminal['status'] == 'completed' and terminal['coverage_status'] == 'complete_planned_job' and terminal['plan_sha256'] == record['plan_sha256'] and terminal['job_index'] == 0, 'Single-shard job incomplete')
        require(terminal['completed_subjects'] == subjects and len(terminal['completed_units']) == 1 and len(terminal['steps']) == 2 and all(v['exit_code'] == 0 for v in terminal['steps']), 'Single-shard units/steps/coverage differ')
        unit, item = job['units'][0], terminal['completed_units'][0]
        require(item['unit_id'] == unit['unit_id'] and item['run_dir'] == unit['run_dir'] and item['subjects'] == subjects and all(v['unit_id'] == unit['unit_id'] for v in terminal['steps']), 'Unit declaration differs')
        directory = rebased(unit['run_dir'], self.plan['output_root'], self.root)
        metadata = directory / 'run_metadata.json'
        self.bind(metadata, item['run_metadata_sha256'])
        run = read(metadata)
        audit_path = rebased(item['audit_path'], self.plan['output_root'], self.root)
        self.bind(audit_path, item['audit_sha256'])
        audit = read(audit_path)
        require(run['status'] == 'completed' and run['pilot'] is False and run['eligible_for_primary_tables'] is True and audit['status'] == 'passed' and audit['pilot'] is False, 'Pilot/partial unit cannot enter all13')
        require(audit['run_metadata_sha256'] == sha(metadata) and audit['run_id'] == run['run_id'] == unit['run_id'] and audit['canonical_manifest_sha256'] == PINS['canonical_manifest'], 'Unit audit identity differs')
        self.config = read(context.package / 'bundle13/configs' / row['calibration_config'])
        require(run['model'] == self.config['model'] == row['model_config'] and run['same_fit_used_for_both_test_protocols'] is True, 'Wrong model/same-fit policy')
        require(run['implementation_sha256'] == {name: self.plan['implementation_sha256'][name] for name in ['run_calibration_ft.py', 'manifest_data.py', 'revision_model_factory.py', 'protocol_io.py', 'validate_manifests.py', 'run_ft_prepost.py']}, 'Unit implementation differs')
        require(set(run['output_hashes']) == {'predictions.csv.gz', 'participant_k_metrics.csv', 'completed_fits.json', 'training_losses.jsonl'}, 'Unit output inventory differs')
        for name, digest in run['output_hashes'].items():
            self.bind(relative_file(directory, name), digest)
        controller = runpy.run_path(str(context.package / 'calibration_shard_control.py'), run_name='_all13_readonly_controller')
        local_plan, local_unit = copy.deepcopy(self.plan), copy.deepcopy(unit)
        local_plan['config'] = str(context.package / 'bundle13/configs' / row['calibration_config'])
        local_unit['run_dir'] = str(directory)
        controller['check_unit'](local_plan, local_unit, audit)
        require(run['current_run_keys_match_canonical'] is True and run['inference_batch_size'] == 1 and run['completed_fits'] == 354, 'Canonical/full-fit/inference boundary differs')
        fits = read(directory / 'completed_fits.json')
        require(len(fits) == 354 and {(v['subject_id'], int(v['k'])) for v in fits} == set(keys), 'Missing/duplicate complete fit keys')
        validate_training_logs(fits, directory / 'training_losses.jsonl')
        for fit in fits:
            key = (fit['subject_id'], int(fit['k']))
            require(fit['effective_fit_seed'] == int(object_sha(['calibration-optimization-v1', 42, key[0], key[1]])[:8], 16), 'Effective optimization seed differs')
            self.fits[key] = fit
        for sid in subjects:
            self.subject_unit[sid] = {'unit': unit, 'run': run}
        self.units = [{'unit': unit, 'run': run, 'directory': directory}]
        for name, digest in self.audit['output_sha256'].items():
            self.bind(relative_file(self.merged, name), digest)

    # compared_rows and predictions below retain the original SHA-pinned raw
    # arithmetic/identity logic, with explicit model-registry identity only.

    def compared_rows(self, filename):
        """Merge output must reproduce the original audited unit rows exactly."""
        original = itertools.chain.from_iterable(iter_csv(unit['directory'] / filename) for unit in self.units)
        sentinel = object()
        count = 0
        for merged, raw in itertools.zip_longest(iter_csv(self.merged / filename), original, fillvalue=sentinel):
            require(merged is not sentinel and raw is not sentinel and merged == raw, 'Merged rows differ from the concatenated original SHA-audited units: ' + filename)
            count += 1
            yield merged
        require(count == self.audit['output_row_counts'][filename], 'Merged row count differs')

    def predictions(self, windows, membership):
        metrics = {}
        for metric in self.compared_rows('participant_k_metrics.csv'):
            key = (metric['protocol'], metric['subject_id'], int(metric['k']), metric['method'])
            require(key not in metrics, 'Duplicate saved metric group')
            metrics[key] = metric
        expected = [(protocol, sid, k, method) for protocol, sid, k in membership for method in METHODS]
        require(set(metrics) == set(expected), 'Saved metric group inventory differs')
        order = []
        for item in self.units:
            for sid in item['unit']['subjects']:
                for k in KS:
                    if ('remaining_dates', sid, k) not in membership:
                        continue
                    for protocol in ['remaining_dates'] + (['fixed22plus'] if ('fixed22plus', sid, k) in membership else []):
                        order.extend((protocol, sid, k, method) for method in METHODS)
        stream = itertools.groupby(self.compared_rows('predictions.csv.gz'), key=lambda row: (row['protocol'], row['subject_id'], int(row['k']), row['method']))
        sentinel, current_fit, remaining, frozen = object(), None, {}, {}
        recomputed, max_metric_delta = [], 0.0
        for key, grouped in itertools.zip_longest(order, stream, fillvalue=sentinel):
            require(key is not sentinel and grouped is not sentinel and key == grouped[0], 'Raw prediction group order/coverage differs')
            rows = list(grouped[1])
            protocol, sid, k, method = key
            roles, fit, metric = membership[key[:3]], self.fits[(sid, k)], metrics[key]
            run = self.subject_unit[sid]['run']
            if current_fit != (sid, k):
                current_fit, remaining = (sid, k), {}
            require([row['window_uid'] for row in rows] == roles['test'], 'Methods do not share the exact ordered canonical test UIDs')
            require(len(roles['test']) == len(set(roles['test'])) == int(metric['n_test']), 'Prediction duplicate/test-count mismatch')
            test_hash, fit_hash, val_hash = (object_sha(roles.get(role, [])) for role in ['test', 'fit', 'validation'])
            require(test_hash == metric['test_keys_sha256'] == fit['test_protocols'][protocol]['test_keys_sha256'] and len(rows) == fit['test_protocols'][protocol]['n_test'], 'Test-key hash/count mismatch')
            require(fit_hash == metric['fit_keys_sha256'] == fit['fit_keys_sha256'] and val_hash == metric['validation_keys_sha256'] == fit['validation_keys_sha256'], 'Fit/validation-key hash mismatch')
            require(len(roles['fit']) == int(metric['n_fit']) == fit['n_fit'] and len(roles.get('validation', [])) == int(metric['n_validation']) == fit['n_validation'], 'Calibration/validation window count differs')
            target, predicted = validate_prediction_identity(rows, roles['test'], windows, run['run_id'], fit['effective_fit_seed'], self.row['registry_name'])
            for i, row in enumerate(rows):
                pair = tuple(predicted[i])
                if method == 'frozen_source':
                    uid = row['window_uid']
                    require(uid not in frozen or frozen[uid] == pair, 'Frozen-source prediction changed across budgets/protocols')
                    frozen[uid] = pair
                if protocol == 'fixed22plus':
                    require(remaining[method][row['window_uid']] == pair, 'Fixed tests are not identical same-fit saved predictions')
            if protocol == 'remaining_dates':
                remaining[method] = {row['window_uid']: tuple(predicted[i]) for i, row in enumerate(rows)}
            if method == 'personal_mean':
                expected_mean = np.asarray([windows[uid]['target'] for uid in roles['fit'] + roles.get('validation', [])]).mean(axis=0)
                require(np.allclose(predicted, expected_mean, rtol=0, atol=1e-10), 'Personal mean did not use exactly the first-k fit+validation labels')
            error = np.abs(predicted - target)
            point = np.array([error[:, 0].mean(), error[:, 1].mean(), error.mean()])
            saved = np.array([float(metric[name]) for name in ['sbp_mae', 'dbp_mae', 'mean_mae']])
            delta = float(np.max(np.abs(point - saved)))
            max_metric_delta = max(max_metric_delta, delta)
            require(delta <= 1e-10 and np.allclose(error.sum(axis=0), [float(metric['sbp_sum_abs_error']), float(metric['dbp_sum_abs_error'])], rtol=0, atol=1e-8), 'Saved participant metrics do not match raw predictions')
            require(metric['run_id'] == run['run_id'] and metric['cohort'] == 'C86' and metric['model'] == self.row['registry_name'] and int(metric['optimization_seed']) == 42, 'Metric identity mismatch')
            if method == 'finetune':
                require(int(metric['best_epoch']) == fit['best_epoch'] and int(metric['epochs_executed']) == fit['epochs_executed'], 'Saved epoch fields differ')
            recomputed.append({'protocol': protocol, 'subject_id': sid, 'k': k, 'method': method, 'n_test': len(rows), 'n_fit': fit['n_fit'], 'n_validation': fit['n_validation'], 'test_keys_sha256': test_hash, 'SBP': float(point[0]), 'DBP': float(point[1]), 'Mean': float(point[2])})
        require(len(recomputed) == len(membership) * len(METHODS) == self.audit['score_groups'], 'Recomputed metric inventory incomplete')
        return recomputed, {'raw_prediction_rows': self.audit['output_row_counts']['predictions.csv.gz'], 'participant_budget_method_groups': len(recomputed), 'max_saved_metric_abs_difference': max_metric_delta, 'same_UID_labels_methods_verified': True, 'same_fit_fixed_subset_verified': True, 'frozen_predictions_invariant': True}


def personal_mean_fingerprints(inputs, windows, membership):
    """Exact actual raw UID/label/mean identities, not a hash of model names."""
    signatures = {}
    stream = itertools.groupby(inputs.compared_rows('predictions.csv.gz'), key=lambda v: (v['protocol'], v['subject_id'], int(v['k']), v['method']))
    for key, values in stream:
        if key[-1] != 'personal_mean':
            continue
        rows = list(values)
        roles = membership[key[:3]]
        require([v['window_uid'] for v in rows] == roles['test'], 'Cross-model mean UID order differs')
        expected_mean = np.asarray([windows[u]['target'] for u in roles['fit'] + roles.get('validation', [])]).mean(axis=0)
        target = np.asarray([[float(v['sbp']), float(v['dbp'])] for v in rows])
        predicted = np.asarray([[float(v['sbp_pred']), float(v['dbp_pred'])] for v in rows])
        require(np.array_equal(target, np.asarray([windows[u]['target'] for u in roles['test']])) and np.array_equal(predicted, np.broadcast_to(expected_mean, predicted.shape)), 'Actual personal mean is not exactly the canonical first-k mean')
        require(key[:3] not in signatures, 'Duplicate cross-model baseline group')
        signatures[key[:3]] = object_sha([[v['window_uid'], float(v['sbp']), float(v['dbp']), float(v['sbp_pred']), float(v['dbp_pred'])] for v in rows])
    require(set(signatures) == set(membership), 'Cross-model personal-mean coverage incomplete')
    return signatures


def validate_cross_model_identity(metrics_by_model, signatures_by_model):
    require(list(metrics_by_model) == ALL_MODELS and list(signatures_by_model) == ALL_MODELS, 'Cross-model check requires complete13')
    baseline = signatures_by_model['resnet1d']
    original = {(v['protocol'], v['subject_id'], v['k'], v['method']): v for v in metrics_by_model['resnet1d']}
    for model in ALL_MODELS:
        require(signatures_by_model[model] == baseline, 'Actual raw personal mean/UID/label identity differs across architectures: ' + model)
        indexed = {(v['protocol'], v['subject_id'], v['k'], v['method']): v for v in metrics_by_model[model]}
        require(set(indexed) == set(original) and len(indexed) == len(metrics_by_model[model]), 'Cross-model metric keys differ')
        for key, old in original.items():
            new = indexed[key]
            for field in ['n_test', 'n_fit', 'n_validation', 'test_keys_sha256']:
                require(new[field] == old[field], 'Architecture test/calibration identity differs')
            if key[-1] == 'personal_mean':
                require(all(new[t] == old[t] for t in TARGETS), 'Architecture baseline errors differ')


class All13Inputs:
    def __init__(self, spec_path, spec_sha, math_path):
        self.ledger = Ledger()
        self.ledger.bind(spec_path, spec_sha)
        self.spec = read(spec_path)
        require(self.spec['schema'] == 'ppgbpbench.all13-calibration-analysis-inputs.v1', 'Wrong analysis input specification')
        self.package, self.root, self.manifest = (Path(self.spec[k]).resolve() for k in ['campaign_package', 'campaign_root', 'manifest_dir'])
        self.queue = read(self.package / 'queue.json')
        self.ledger.bind(self.package / 'queue.json', PINS['queue'])
        require(self.queue['formal_personal_fits'] == 4248 and self.queue['source_snapshot_manifest_sha256'] == PINS['source_snapshot'] and self.queue['canonical_manifest_sha256'] == PINS['canonical_manifest'] and self.queue['fixed_training'] == FIXED_TRAINING, 'Registered source/canonical/task inputs differ')
        for item in self.queue['files']:
            self.ledger.bind(relative_file(self.package, item['path']), item['sha256'])
        self.ledger.bind(math_path, PINS['math_script'])
        self.math = load_math(math_path)
        # This gate precedes opening any actual prediction/error CSV.
        terminal_path = self.root / 'terminal.json'
        self.ledger.bind(terminal_path, self.spec['campaign_terminal_sha256'])
        self.terminal = read(terminal_path)
        self.records = validate_complete_campaign(self.terminal, self.queue)
        self.ledger.bind(self.manifest / 'manifest_metadata.json', PINS['canonical_manifest'])
        bundle = self.package / 'bundle13'
        self.ledger.bind(bundle / 'bundle_manifest.json', self.queue['calibration13_bundle_manifest_sha256'])
        self.models = {v['benchmark_model_key']: v for v in read(bundle / 'configs/models_manifest.json')['models']}
        require(set(self.models) == set(ALL_MODELS) and len(self.models) == 13 and list(self.spec['checkpoints']) == ALL_MODELS, 'Exactly13 checkpoint/model identities required in fixed order')
        require(self.queue['models'] == [self.models[k] for k in NEW_MODELS], 'Campaign and13-model registry differ')
        self.ledger.bind(self.spec['equivalence_receipt'], PINS['equivalence_receipt'])
        self.equivalence = validate_equivalence(read(self.spec['equivalence_receipt']), self.queue, self.models)
        self.ledger.bind(bundle / 'revision_model_factory_v2.py', self.equivalence['registered_pins']['v2_factory'])
        source = Path(self.spec['source_snapshot']).resolve()
        self.ledger.bind(source / 'snapshot_manifest.json', PINS['source_snapshot'])
        source_files = read(source / 'snapshot_manifest.json')['files']
        require(len(source_files) == 191, 'Exact191 source snapshot required')
        for item in source_files:
            self.ledger.bind(relative_file(source, item['path']), item['sha256'])
        for model in ALL_MODELS:
            row = self.models[model]
            self.ledger.bind(self.spec['checkpoints'][model], row['checkpoint_sha256'])
            paths = {k: bundle / 'configs' / row[k] for k in ['calibration_config', 'saved_source_config']}
            for kind, path in paths.items():
                self.ledger.bind(path, row[kind + '_sha256'])
            config, saved = (read(paths[k]) for k in ['calibration_config', 'saved_source_config'])
            require(config['model'] == saved['model'] == row['model_config'] and config['model']['name'] == row['registry_name'], 'Source/config/registry model identity differs')
            require(config['calibration_scaling']['training'] == FIXED_TRAINING and config['calibration_scaling']['method'] == 'finetune', 'Fixed FT numerical setting differs')
        oldargs = dict(self.spec['resnet'])
        require(Path(oldargs['manifest_dir']).resolve() == self.manifest and Path(oldargs['source_checkpoint']).resolve() == Path(self.spec['checkpoints']['resnet1d']).resolve(), 'Original ResNet manifest/checkpoint mapping differs')
        self.original = self.math.Inputs(SimpleNamespace(**oldargs))
        self.original.gate()
        self.windows, self.membership = self.original.canonical()
        for path, info in self.original.files.items():
            self.ledger.bind(path, info['sha256'])
        self.subjects = self.original.plan['all_cohort_subjects']
        self.keys = sorted(self.original.fits)
        require(len(self.subjects) == 86 and len(self.keys) == 354, 'Original complete354 scope lost')
        self.ledger.bind(oldargs['bundle_dir'] + '/revision_model_factory.py', self.equivalence['registered_pins']['original_factory'])
        self.prior_root = Path(self.spec['resnet_statistics_root']).resolve()
        self.ledger.bind(self.prior_root / 'analysis_audit.json', PINS['resnet_statistics_audit'])
        self.prior = read(self.prior_root / 'analysis_audit.json')
        require(self.prior['status'] == 'passed' and self.prior['scientific_output_from_actual_complete_C86'] is True and self.prior['registered_pins'] == self.math.PINS and self.prior['source_script_sha256'] == PINS['math_script'] and self.prior['merge_audit_sha256'] == oldargs['merge_audit_sha256'], 'Original raw-statistics receipt differs')
        for name, digest in self.prior['output_sha256'].items():
            self.ledger.bind(relative_file(self.prior_root, name), digest)
        materialized = self.root / 'materialization_receipt.json'
        self.ledger.bind(materialized)
        plans = read(materialized)
        require(plans['queue_sha256'] == PINS['queue'] and plans['formal_personal_fits'] == 4248 and plans['technical_pilot_fits'] == 24 and [v['model'] for v in plans['plans']] == NEW_MODELS, 'Campaign materialization lacks complete12')
        self.inputs = {'resnet1d': self.original}
        for row, plan_record in zip(self.queue['models'], plans['plans']):
            model, record = row['benchmark_model_key'], self.records[row['benchmark_model_key']]
            require(record['plan_sha256'] == plan_record['plan_sha256'] and plan_record['expected_personal_fits'] == 354 and plan_record['plan'] == str(PurePosixPath(self.queue['runtime_root']) / 'models' / model / 'formal/shard_plan.json'), 'Materialization/terminal plan identity differs')
            self.inputs[model] = ModelInputs(self, row, record, self.subjects, self.keys)
        self.complete13_gate_passed = True
        self.cross_identity_verified = False

    def predictions(self):
        require(self.complete13_gate_passed and list(self.inputs) == ALL_MODELS, 'Cannot inspect partial scientific scores')
        metrics, validations, signatures = {}, {}, {}
        for model in ALL_MODELS:
            metrics[model], validations[model] = self.inputs[model].predictions(self.windows, self.membership)
            signatures[model] = personal_mean_fingerprints(self.inputs[model], self.windows, self.membership)
        validate_cross_model_identity(metrics, signatures)
        previous = []
        for row in iter_csv(self.prior_root / 'participant_metrics_recomputed.csv'):
            row = dict(row)
            for key in ['k', 'n_test', 'n_fit', 'n_validation']:
                row[key] = int(row[key])
            for key in TARGETS:
                row[key] = float(row[key])
            previous.append(row)
        require(metrics['resnet1d'] == previous, 'Recomputed original ResNet differs from accepted raw-statistics output')
        self.cross_identity_verified = True
        return metrics, validations, {model: object_sha(sorted((list(k), v) for k, v in signatures[model].items())) for model in ALL_MODELS}


def require_shared_draws(reference_streams, reference_arrays, streams, arrays):
    require(streams == reference_streams and set(arrays) == set(reference_arrays), 'Cross-architecture participant orders/streams differ')
    require(all(np.array_equal(arrays[k], reference_arrays[k]) for k in reference_arrays), 'Cross-architecture bootstrap draws differ')


def calculate_all13(metrics, models, math):
    require(list(metrics) == ALL_MODELS, 'Full13 mathematics cannot silently select a subset')
    result = {'summary': [], 'paired_method_differences': [], 'fixed_budget_differences': []}
    # Use the first model to record the participant draws. Each subsequent
    # model must use those same draws so differences reflect the predictions
    # evaluated on the same people.
    shared_arrays = shared_streams = None
    for model in ALL_MODELS:
        values, arrays = math.calculate(metrics[model])
        if shared_arrays is None:
            shared_arrays, shared_streams = arrays, values['bootstrap_streams']
        else:
            require_shared_draws(shared_streams, shared_arrays, values['bootstrap_streams'], arrays)
        for kind in result:
            for row in values[kind]:
                result[kind].append({'model_key': model, 'display_name': models[model]['display_name'], 'registry_name': models[model]['registry_name'], **row})
    require([len(result[k]) for k in result] == [1287, 1287, 1170], 'Incomplete full13 statistic inventory')
    result['bootstrap_streams'] = shared_streams
    result['scope'] = {
        'models': ALL_MODELS, 'cohort': 'C86', 'formal_fits': 4602, 'pilot_fits_included': 0,
        'original_resnet_factory_provenance_retained': True, 'original_resnet_claimed_as_v2_training': False,
        'configuration': 'Fixed100epoch/LR0.001 fullFT; original354ResNet plus twelve new354fit v2 models. Not D18-selected.',
        'seeds': {'optimization': 42, 'construction': 42, 'inference': 42},
        'aggregation': 'Window absolute errors within participant, then equal participant weight; Mean=(SBP+DBP)/2.',
        'bootstrap': '2000 marginal percentile participant-cluster95% intervals, seed20261127; shared participant order/draws across all13 architectures, methods and targets at each k; one shared45 draw across all fixed22+ budgets.',
        'remaining_dates': 'k1/3/7/14/21/30 have86/86/69/52/45/16 participants. No cross-k paired effects with changing cohorts/tests.',
        'fixed22plus': 'Same45 participants/26224 canonical test windows at k1/3/7/14/21; subset of the same fit predictions; no k30.',
        'baseline': 'Personal mean uses first-k fit+validation labels; exact raw baseline identities verified across all13, not thirteen independent baseline samples.',
        'pairing': 'Each architecture FT-minus-personal-mean and other same-k method differences use the same participant/UID/label keys; fixed-budget changes use shared draws.',
        'conditional_uncertainty': 'Each architecture fixed source checkpoint and one optimization seed; excludes source/optimization seed-population uncertainty.',
        'not_established': ['Historical13model execution reconstruction', 'D18-selected E68 performance', 'Four-method comparison results', 'New patient-grouped source-repeat errors', 'Independent cuff events or label availability', 'Prospective clinical validity', 'Universal calibration threshold', 'Multiplicity-adjusted claims or architecture winner selection']}
    return result, shared_arrays


def tex_escape(value):
    value = str(value)
    for a, b in [('\\', r'\textbackslash{}'), ('&', r'\&'), ('%', r'\%'), ('_', r'\_'), ('#', r'\#')]:
        value = value.replace(a, b)
    return value


def number(row):
    return '%.2f [%.2f, %.2f]' % (row['estimate'], row['ci_lower'], row['ci_upper'])


def make_table(result):
    summary = {(r['model_key'], r['protocol'], r['k'], r['method'], r['target']): r for r in result['summary']}
    paired = {(r['model_key'], r['protocol'], r['k'], r['contrast'], r['target']): r for r in result['paired_method_differences']}
    lines = [r'\begingroup\scriptsize\setlength{\tabcolsep}{3pt}', r'\begin{longtable}{p{0.17\linewidth}rrp{0.15\linewidth}p{0.15\linewidth}p{0.15\linewidth}p{0.15\linewidth}}',
             r'\caption{Complete thirteen-architecture fixed-setting C86 calibration replay: participant-macro window Mean MAE and conditional participant-cluster 95\% CI (mmHg).}\label{tab:revision_calibration_all13}\\',
             r'\hline Model & $k$ & $N$ & Full FT & Personal mean & Frozen source & FT $-$ mean\\\hline\endfirsthead',
             r'\hline Model & $k$ & $N$ & Full FT & Personal mean & Frozen source & FT $-$ mean\\\hline\endhead',
             r'\hline\multicolumn{7}{r}{Continued on next page}\\\endfoot', r'\hline\endlastfoot']
    for protocol, budgets, label in [('remaining_dates', KS, 'Remaining dates: eligible cohort and tests vary with k'), ('fixed22plus', FIXED_KS, 'Fixed dates22+: same45participants and26224test windows')]:
        lines.append(r'\multicolumn{7}{l}{\textbf{' + tex_escape(label) + r'}}\\')
        for model in ALL_MODELS:
            for k in budgets:
                values = [summary[(model, protocol, k, method, 'Mean')] for method in ['finetune', 'personal_mean', 'frozen_source']]
                diff = paired[(model, protocol, k, 'finetune_minus_personal_mean', 'Mean')]
                lines.append(tex_escape(values[0]['display_name']) + ' & %d & %d & ' % (k, values[0]['n_participants']) + ' & '.join(number(v) for v in values + [diff]) + r'\\')
    lines += [r'\end{longtable}', r'\noindent\footnotesize Full FT uses the pre-fixed100-epoch limit, LR0.001 and prefix-only validation stopping; one source checkpoint and optimization seed42 per architecture. Original ResNet354fits retain their original factory provenance and are included only after the separate equivalence and complete raw-output audits. All methods use identical canonical participant/window/label keys. Personal mean uses first-$k$ fit and validation labels. Fixed22+ subsets the same fitted predictions; $k=30$ is excluded. Two thousand participant-cluster resamples share draws across all architectures and methods within budget and across all five fixed22+ budgets. Negative paired differences favor FT. Intervals are marginal, unadjusted and exclude training-seed uncertainty. Remaining-date cross-budget changes are descriptive. Complete SBP/DBP/Mean results and all fixed-budget contrasts are supplied in the accompanying CSV files.', r'\endgroup']
    return '\n'.join(lines) + '\n'


def write_csv(path, rows):
    require(rows, 'No empty scientific output')
    with Path(path).open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def write_outputs(destination, inputs, metrics, validation, signatures, result, arrays):
    require(isinstance(inputs, All13Inputs) and inputs.complete13_gate_passed and inputs.cross_identity_verified and list(metrics) == ALL_MODELS, 'Scientific output requires complete13 actual raw audits')
    destination = Path(destination).resolve()
    require(not destination.exists() and destination.parent.is_dir(), 'New output directory with existing parent required')
    require(result['scope']['formal_fits'] == 4602 and result['scope']['models'] == ALL_MODELS, 'Output full13 scope changed')
    inputs.ledger.recheck()
    staging = destination.with_name(destination.name + '.staging_' + uuid.uuid4().hex[:12])
    staging.mkdir()
    participant = [{'model_key': m, 'registry_name': inputs.models[m]['registry_name'], **r} for m in ALL_MODELS for r in metrics[m]]
    require(len(participant) == 22581, 'Incomplete all13 participant metrics')
    write_csv(staging / 'participant_metrics_all13.csv', participant)
    for name, kind in [('calibration_all13.csv', 'summary'), ('paired_method_differences_all13.csv', 'paired_method_differences'), ('fixed22plus_budget_differences_all13.csv', 'fixed_budget_differences')]:
        write_csv(staging / name, result[kind])
    np.savez_compressed(staging / 'shared_participant_bootstrap_weights.npz', **arrays)
    (staging / 'calibration_all13.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    (staging / 'tab_revision_calibration_all13.tex').write_text(make_table(result), encoding='utf-8')
    ledger = {'schema': 'ppgbpbench.calibration-all13-input-ledger.v1', 'analyzer_sha256': sha(__file__), 'pins': PINS, 'inputs': inputs.ledger.files, 'raw_validation': validation,
              'actual_personal_mean_signature_by_model': signatures, 'all13_raw_identity_verified': True, 'scope': result['scope']}
    (staging / 'input_ledger.json').write_text(json.dumps(ledger, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    inputs.ledger.recheck()
    audit = {'schema': 'ppgbpbench.calibration-all13-statistics-audit.v1', 'status': 'passed', 'created_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
             'scientific_output_from_actual_complete_all13': True, 'analyzer_sha256': sha(__file__), 'math_source_sha256': PINS['math_script'],
             'models': ALL_MODELS, 'formal_fits': 4602, 'pilot_fits_included': 0, 'participant_metric_rows': 22581,
             'summary_rows': 1287, 'paired_method_difference_rows': 1287, 'fixed_budget_difference_rows': 1170, 'bootstrap_draws': 2000, 'seed': 20261127,
             'output_sha256': {p.name: sha(p) for p in sorted(staging.iterdir())}, 'scope': result['scope']}
    (staging / 'analysis_audit.json').write_text(json.dumps(audit, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    require(not destination.exists(), 'Output appeared during analysis; staging retained')
    staging.rename(destination)
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-spec', required=True)
    parser.add_argument('--input-spec-sha256', required=True)
    parser.add_argument('--math-script', default=str(HERE.parent / 'calibration_statistics/analyze_calibration_full.py'))
    parser.add_argument('--output-dir', required=True)
    args = parser.parse_args()
    require(not Path(args.output_dir).exists(), 'No overwrite')
    inputs = All13Inputs(args.input_spec, args.input_spec_sha256, args.math_script)
    metrics, validation, signatures = inputs.predictions()
    result, arrays = calculate_all13(metrics, inputs.models, inputs.math)
    audit = write_outputs(args.output_dir, inputs, metrics, validation, signatures, result, arrays)
    print(json.dumps({'status': audit['status'], 'formal_fits': audit['formal_fits'], 'models': audit['models'], 'analysis_audit_sha256': sha(Path(args.output_dir) / 'analysis_audit.json')}))


if __name__ == '__main__':
    main()

