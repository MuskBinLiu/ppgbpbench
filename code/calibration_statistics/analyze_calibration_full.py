"""CPU-only, fail-closed C86 ResNet calibration statistics from completed raw runs.

No training, SSH, checkpoint deserialization, hyperparameter choice, or synthetic
scientific-output mode. Remaining-date cohorts and fixed22plus are separate.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import copy
import csv
import datetime as dt
import gzip
import hashlib
import itertools
import json
import os
from pathlib import Path, PurePosixPath
import runpy
import sys
import uuid

import numpy as np

sys.dont_write_bytecode = True
KS = [1, 3, 7, 14, 21, 30]
FIXED_KS = KS[:-1]
METHODS = ['finetune', 'frozen_source', 'personal_mean']
TARGETS = ['SBP', 'DBP', 'Mean']
DRAW_COUNT, RANDOM_SEED = 2000, 20261127
PINS = {
    'plan': '1c537893fafbb2d4ff225e48e8d8b81bbdfe00934dcba600840a75ec760c4400',
    'controller': 'e3f822fce6b6f2312c8524f1afe88f3d8318c96cb1ced29993e163d4f57668fb',
    'canonical_manifest': 'ae5a73ab75caa2176fe6dc0e8ee96ddb6b57c695fb9358c8bd4b164ed8bff0bc',
    'source_checkpoint': 'ec70c2bc275ed78f2caea6edf062087157a0d47ce9bbfade166975098c5cb70e',
    'config': '5f5d2d9717fab7a45ea498800b2c0b5a8ee3823b82f7b1edc72b4d32d73256f8',
}
EXPECTED_COVERAGE = dict(zip(KS, [(86, 122339), (86, 108141), (69, 82547), (52, 49400), (45, 26224), (16, 8189)]))
SCOPE = {
    'model': 'resnet1d', 'cohort': 'C86', 'optimization_seed': 42,
    'configuration': 'Original fixed FT configuration; not D18-selected.',
    'aggregation': 'Mean absolute window errors within each participant, then equal participant weights.',
    'intervals': 'Marginal percentile participant-cluster 95% CIs, conditional on one source checkpoint and one optimization-seed run.',
    'remaining_dates': 'Each budget uses its own eligible participants and later test dates. No cross-budget paired contrast is computed for this changing-cohort curve.',
    'fixed22plus': 'The same 45 participants and 26,224 test windows from recorded-date index 22 onward; k=1,3,7,14,21 only. The same fitted states/predictions are subsetted from remaining_dates.',
    'not_established': ['Results for the historical 13-model comparison', 'D18-tuned E68 performance', 'A substitute FT condition for new adaptation-method comparisons', 'Stability across training seeds', 'Independent cuff-event counts or label availability', 'Raw-waveform disjointness or prospective clinical validity', 'A universal calibration threshold'],
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def iter_csv(path):
    opener = gzip.open if str(path).endswith('.gz') else open
    with opener(path, 'rt', encoding='utf-8-sig', newline='') as stream:
        yield from csv.DictReader(stream)


def object_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode()).hexdigest()


def validate_prediction_identity(rows, keys, windows, run_id, effective_seed):
    """Validate window identities/float32 labels before any error aggregation."""
    require([row['window_uid'] for row in rows] == keys and len(keys) == len(set(keys)), 'Methods do not share the exact ordered unique canonical test UIDs')
    target = np.empty((len(rows), 2), dtype=np.float64)
    predicted = np.empty_like(target)
    for i, row in enumerate(rows):
        window = windows[row['window_uid']]
        require(row['run_id'] == run_id and row['cohort'] == 'C86' and row['model'] == 'resnet1d' and int(row['optimization_seed']) == 42 and int(row['effective_fit_seed']) == effective_seed, 'Raw prediction run/model/seed differs')
        require(row['subject_id'] == window['subject_id'] and row['recorded_date'] == window['date'] and not row['reference_event_id'] and not row['label_available_time'], 'Raw prediction target identity/date/availability differs')
        target[i] = [float(row['sbp']), float(row['dbp'])]
        predicted[i] = [float(row['sbp_pred']), float(row['dbp_pred'])]
        require(np.array_equal(target[i], window['target']) and np.isfinite(predicted[i]).all(), 'Canonical float32 label mismatch or nonfinite prediction')
    return target, predicted


def relative_file(directory, name):
    path = PurePosixPath(name)
    require(len(path.parts) == 1 and path.name == name and not path.is_absolute(), 'Unexpected artifact basename: ' + str(name))
    return Path(directory) / name


def rebased(path, remote_root, local_root):
    relative = PurePosixPath(path).relative_to(PurePosixPath(remote_root))
    require(relative.parts and '..' not in relative.parts, 'Unsafe downloaded path mapping')
    return Path(local_root).joinpath(*relative.parts)


def validate_merge_gate(plan, audit, audit_sha, expected_audit_sha):
    """Pure validation; synthetic tests exercise rejection before file output."""
    require(audit_sha == expected_audit_sha and len(expected_audit_sha) == 64, 'Merge-audit SHA differs from the independently supplied download receipt')
    require(plan.get('cohort') == 'C86' and plan.get('policy') == 'stride' and plan.get('num_jobs') == 2 and len(plan.get('jobs', [])) == 2, 'Not the registered full two-shard C86 plan')
    require(plan.get('k_values') == KS and len(plan.get('all_cohort_subjects', [])) == 86 and len(plan.get('expected_full_fit_keys', [])) == 354, 'Full86/six-budget/354-fit scope missing')
    require(plan.get('planned_subjects') == plan['all_cohort_subjects'] and len(set(plan['all_cohort_subjects'])) == 86, 'Plan is partial or participant identities are duplicated')
    require(plan.get('optimization_seed') == plan.get('construction_seed') == plan.get('inference_seed') == 42, 'Unexpected fitting/construction/inference seed')
    for key, pin in [('controller_sha256', 'controller'), ('canonical_manifest_sha256', 'canonical_manifest'), ('checkpoint_sha256', 'source_checkpoint'), ('config_sha256', 'config')]:
        require(plan.get(key) == PINS[pin], 'Unregistered frozen input: ' + key)
    require(audit.get('schema') == 'ppgbpbench.calibration-shard-merge.v1' and audit.get('status') == 'passed', 'No passed merge audit')
    require(audit.get('coverage') == 'complete_C86_six_budgets' and audit.get('eligible_for_full_cohort_primary_tables') is True, 'Partial merge cannot generate scientific tables')
    require(audit.get('plan_sha256') == PINS['plan'], 'Merge ran another plan')
    for key in ['canonical_manifest_sha256', 'checkpoint_sha256', 'config_sha256', 'optimization_seed', 'k_values']:
        require(audit.get(key) == plan[key], 'Merge input/scope differs: ' + key)
    units = [unit for job in plan['jobs'] for unit in job['units']]
    require(audit.get('completed_subjects') == plan['all_cohort_subjects'] and audit.get('missing_subjects') == [] and audit.get('missing_job_statuses') == [] and audit.get('completed_personal_fits') == 354, 'Full C86 completion is not established')
    require(len(audit.get('accepted_unit_ids', [])) == len(units) and set(audit['accepted_unit_ids']) == {u['unit_id'] for u in units}, 'Missing/duplicate accepted units')
    require(set(audit.get('output_sha256', {})) == {'predictions.csv.gz', 'participant_k_metrics.csv'}, 'Unexpected merged output inventory')
    require(audit.get('score_groups') == 1737 and audit.get('output_row_counts') == {'predictions.csv.gz': 1583880, 'participant_k_metrics.csv': 1737}, 'Merged prediction/metric coverage differs from the canonical full task')


class Inputs:
    def __init__(self, args):
        self.args = args
        self.root, self.manifest, self.bundle = (Path(getattr(args, key)).resolve() for key in ['calibration_root', 'manifest_dir', 'bundle_dir'])
        self.merged = self.root / 'merged_complete'
        self.files = {}
        self.plan = self.audit = self.meta = self.config = None
        self.units = []
        self.fits = {}
        self.subject_unit = {}

    def bind(self, path, expected=None):
        path = Path(path).resolve()
        digest = sha(path)
        require(expected is None or digest == expected, 'Input SHA mismatch: ' + str(path))
        self.files[str(path)] = {'sha256': digest, 'bytes': path.stat().st_size}
        return digest

    def gate(self):
        self.bind(self.root / 'shard_plan.json', PINS['plan'])
        self.plan = read(self.root / 'shard_plan.json')
        self.audit = read(self.merged / 'merge_audit.json')
        audit_sha = self.bind(self.merged / 'merge_audit.json', self.args.merge_audit_sha256)
        validate_merge_gate(self.plan, self.audit, audit_sha, self.args.merge_audit_sha256)
        self.bind(self.args.controller, PINS['controller'])
        self.bind(self.args.source_checkpoint, PINS['source_checkpoint'])
        self.bind(self.args.config, PINS['config'])
        self.config = read(self.args.config)
        require(self.config['model']['name'] == 'resnet1d' and self.config['calibration_scaling']['method'] == 'finetune', 'Not the registered fixed ResNet FT configuration')
        self.bind(self.manifest / 'manifest_metadata.json', PINS['canonical_manifest'])
        self.meta = read(self.manifest / 'manifest_metadata.json')
        require(self.meta['status'] == 'ready_for_validation' and self.meta['coverage_errors'] == [], 'Canonical manifest is blocked')
        for name, item in self.meta['artifacts'].items():
            self.bind(relative_file(self.manifest, name), item['sha256'])
        require(len(self.meta['c22_subjects']) == 45, 'Wrong fixed22plus cohort')
        for name, expected in self.plan['implementation_sha256'].items():
            self.bind(relative_file(self.bundle, name), expected)
        for name, expected in self.audit['output_sha256'].items():
            self.bind(relative_file(self.merged, name), expected)
        # Execute only the SHA-pinned controller definitions. No controller main,
        # launcher, Torch/GPU import or verify_inputs path mutation occurs here.
        controller = runpy.run_path(str(Path(self.args.controller).resolve()), run_name='_cpu_statistics_frozen_controller')
        local_plan = copy.deepcopy(self.plan)
        local_plan['config'] = str(Path(self.args.config).resolve())
        all_subjects = []
        for job in self.plan['jobs']:
            jobdir = rebased(job['job_dir'], self.plan['output_root'], self.root)
            self.bind(jobdir / 'terminal.json')
            self.bind(jobdir / 'job_status.json')
            terminal, status = read(jobdir / 'terminal.json'), read(jobdir / 'job_status.json')
            require(terminal == status, 'Immutable terminal and job status disagree')
            require(terminal.get('status') == 'completed' and terminal.get('coverage_status') == 'complete_planned_job' and terminal.get('plan_sha256') == PINS['plan'] and terminal.get('job_index') == job['job_index'], 'Shard is partial/failed or bound to another plan')
            require(terminal.get('completed_subjects') == sorted(job['subjects']), 'Shard participant coverage differs')
            finished = {row['unit_id']: row for row in terminal['completed_units']}
            require(len(finished) == len(terminal['completed_units']) == len(job['units']) and set(finished) == {u['unit_id'] for u in job['units']}, 'Shard unit coverage differs')
            require(len(terminal['steps']) == len(job['units']) * 2 and all(s['exit_code'] == 0 for s in terminal['steps']), 'Training/audit subprocess did not complete cleanly')
            for unit in job['units']:
                require(sum(step['unit_id'] == unit['unit_id'] for step in terminal['steps']) == 2, 'Missing training/audit command receipt')
                item = finished[unit['unit_id']]
                require(item['run_dir'] == unit['run_dir'] and item['subjects'] == unit['subjects'], 'Completed-unit identity differs')
                directory = rebased(unit['run_dir'], self.plan['output_root'], self.root)
                metadata_path = directory / 'run_metadata.json'
                self.bind(metadata_path, item['run_metadata_sha256'])
                run = read(metadata_path)
                audit_path = rebased(item['audit_path'], self.plan['output_root'], self.root)
                self.bind(audit_path, item['audit_sha256'])
                original_audit = read(audit_path)
                require(original_audit.get('status') == 'passed' and original_audit.get('pilot') is False and original_audit.get('run_id') == unit['run_id'] == run['run_id'], 'Unit audit is pilot, failed, or from a different run')
                require(original_audit['run_metadata_sha256'] == sha(metadata_path) and original_audit['canonical_manifest_sha256'] == PINS['canonical_manifest'], 'Unit audit/metadata/manifest binding differs')
                require(run['same_fit_used_for_both_test_protocols'] is True and run['model'] == self.config['model'], 'Unexpected fitted model/protocol')
                require(run['implementation_sha256'] == {name: self.plan['implementation_sha256'][name] for name in ['run_calibration_ft.py', 'manifest_data.py', 'revision_model_factory.py', 'protocol_io.py', 'validate_manifests.py', 'run_ft_prepost.py']}, 'Unit implementation inventory differs')
                require(set(run['output_hashes']) == {'predictions.csv.gz', 'participant_k_metrics.csv', 'completed_fits.json', 'training_losses.jsonl'}, 'Unit output inventory differs')
                for name, expected in run['output_hashes'].items():
                    self.bind(relative_file(directory, name), expected)
                local_unit = {**unit, 'run_dir': str(directory)}
                controller['check_unit'](local_plan, local_unit, original_audit)
                require(run['current_run_keys_match_canonical'] is True and run['inference_batch_size'] == 1, 'Missing canonical/inference completion declarations')
                fits = read(directory / 'completed_fits.json')
                require(run['completed_fits'] == len(fits) == len(unit['expected_fit_keys']), 'Unit completed-fit count differs')
                for fit in fits:
                    key = (fit['subject_id'], int(fit['k']))
                    require(key not in self.fits, 'Duplicate fit across shards')
                    expected_seed = int(object_sha(['calibration-optimization-v1', 42, key[0], key[1]])[:8], 16)
                    require(fit['effective_fit_seed'] == expected_seed, 'Per-participant/budget optimization seed differs')
                    self.fits[key] = fit
                for sid in unit['subjects']:
                    require(sid not in self.subject_unit, 'Overlapping shard participants')
                    self.subject_unit[sid] = {'unit': unit, 'run': run}
                self.units.append({'unit': unit, 'run': run, 'directory': directory})
                all_subjects.extend(unit['subjects'])
        require(sorted(all_subjects) == self.plan['all_cohort_subjects'] and len(self.fits) == 354 and set(self.fits) == {tuple(key) for key in self.plan['expected_full_fit_keys']}, 'Missing/duplicate full C86 fit identities')

    def canonical(self):
        windows = {}
        c86_ids = set()
        for row in iter_csv(self.manifest / 'windows.csv.gz'):
            if row['in_c86'] != '1':
                continue
            uid = row['window_uid']
            require(uid not in windows, 'Duplicate canonical C86 UID')
            require(not row['reference_event_id'] and not row['label_available_time'], 'Unexpected event/time claims in this canonical version')
            target = np.asarray([float(row['sbp']), float(row['dbp'])], dtype=np.float32).astype(np.float64)
            require(np.isfinite(target).all(), 'Nonfinite canonical target')
            windows[uid] = {'uid': uid, 'subject_id': row['subject_id'], 'date': row['recorded_date'], 'date_index': int(row['c86_date_index']), 'target': target}
            c86_ids.add(row['subject_id'])
        require(len(windows) == 132677 and sorted(c86_ids) == self.plan['all_cohort_subjects'], 'C86 canonical window/participant coverage differs')
        groups = defaultdict(lambda: defaultdict(list))
        for row in iter_csv(self.manifest / 'rq3_membership.csv.gz'):
            protocol, sid, k, role = row['protocol'], row['subject_id'], int(row['k']), row['role']
            require(protocol in {'remaining_dates', 'fixed22plus'} and k in KS and role in {'fit', 'validation', 'test'}, 'Unexpected RQ3 membership')
            window = windows[row['window_uid']]
            require(window['subject_id'] == sid and window['date'] == row['recorded_date'] and window['date_index'] == int(row['date_index']), 'Canonical membership identity differs')
            n_val = max(1, int(.15 * k)) if k > 1 else 0
            valid = window['date_index'] <= k - n_val if role == 'fit' else k - n_val < window['date_index'] <= k if role == 'validation' else window['date_index'] > k
            require(valid, 'Fit/validation/test dates violate first-k boundary')
            if protocol == 'fixed22plus':
                require(sid in self.meta['c22_subjects'] and k in FIXED_KS and (role != 'test' or window['date_index'] >= 22), 'fixed22plus contains the wrong cohort, k30, or early tests')
            groups[(protocol, sid, k)][role].append(window['uid'])
        require(len(groups) == 579, 'Canonical participant-budget-protocol coverage differs')
        for key, roles in groups.items():
            protocol, sid, k = key
            require(roles['fit'] and roles['test'], 'Missing calibration/test membership')
            flat = [uid for role in ['fit', 'validation', 'test'] for uid in roles.get(role, [])]
            require(len(flat) == len(set(flat)), 'Duplicate/overlapping canonical role keys')
            if protocol == 'fixed22plus':
                require(object_sha(roles['test']) == self.meta['c22_test_keys_sha256_by_subject'][sid], 'Fixed-test key hash changed across budgets')
                for role in ['fit', 'validation']:
                    require(roles.get(role, []) == groups[('remaining_dates', sid, k)].get(role, []), 'Fixed protocol does not use exactly the same fit/validation membership')
                require(set(roles['test']) <= set(groups[('remaining_dates', sid, k)]['test']), 'Fixed tests are not a remaining-test subset')
        for k, expected in EXPECTED_COVERAGE.items():
            selected = [roles for (protocol, sid, budget), roles in groups.items() if protocol == 'remaining_dates' and budget == k]
            require((len(selected), sum(len(roles['test']) for roles in selected)) == expected, 'Remaining-date coverage differs at k=' + str(k))
        fixed_ids = set(self.meta['c22_subjects'])
        for k in FIXED_KS:
            selected = {sid: roles for (protocol, sid, budget), roles in groups.items() if protocol == 'fixed22plus' and budget == k}
            require(set(selected) == fixed_ids and sum(len(roles['test']) for roles in selected.values()) == 26224, 'Fixed45/test26,224 coverage differs')
        require({(sid, k) for (protocol, sid, k) in groups if protocol == 'remaining_dates'} == set(self.fits), 'Fit identities differ from canonical membership')
        return windows, groups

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
            target, predicted = validate_prediction_identity(rows, roles['test'], windows, run['run_id'], fit['effective_fit_seed'])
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
            require(metric['run_id'] == run['run_id'] and metric['cohort'] == 'C86' and metric['model'] == 'resnet1d' and int(metric['optimization_seed']) == 42, 'Metric identity mismatch')
            if method == 'finetune':
                require(int(metric['best_epoch']) == fit['best_epoch'] and int(metric['epochs_executed']) == fit['epochs_executed'], 'Saved epoch fields differ')
            recomputed.append({'protocol': protocol, 'subject_id': sid, 'k': k, 'method': method, 'n_test': len(rows), 'n_fit': fit['n_fit'], 'n_validation': fit['n_validation'], 'test_keys_sha256': test_hash, 'SBP': float(point[0]), 'DBP': float(point[1]), 'Mean': float(point[2])})
        require(len(recomputed) == 1737, 'Recomputed metric inventory incomplete')
        return recomputed, {'raw_prediction_rows': 1583880, 'participant_budget_method_groups': len(recomputed), 'max_saved_metric_abs_difference': max_metric_delta, 'same_UID_labels_methods_verified': True, 'same_fit_fixed_subset_verified': True, 'frozen_predictions_invariant': True}


def cluster_weights(n_participants, stream_code):
    require(n_participants > 0, 'No participant clusters')
    rng = np.random.default_rng(np.random.SeedSequence([RANDOM_SEED, stream_code]))
    return rng.multinomial(n_participants, np.full(n_participants, 1 / n_participants), size=DRAW_COUNT).astype(np.int32)


def participant_bootstrap(matrix, weights):
    """Rows are participants; all following axes share the SAME cluster draws."""
    matrix, weights = np.asarray(matrix, dtype=np.float64), np.asarray(weights)
    require(matrix.shape[0] == weights.shape[1] and np.isfinite(matrix).all(), 'Invalid participant matrix/weights')
    require(weights.ndim == 2 and np.all(weights >= 0) and np.all(weights.sum(axis=1) == matrix.shape[0]), 'Invalid equal-participant multinomial draws')
    replicas = (weights @ matrix.reshape(matrix.shape[0], -1) / matrix.shape[0]).reshape((len(weights),) + matrix.shape[1:])
    return matrix.mean(axis=0), replicas


def interval(point, replicas):
    low, high = np.quantile(replicas, [.025, .975], axis=0, method='linear')
    return point, low, high


def calculate(recomputed):
    indexed = {(r['protocol'], r['subject_id'], r['k'], r['method']): r for r in recomputed}
    require(len(indexed) == len(recomputed), 'Duplicate recomputed participant groups')
    summary, paired, budget_contrasts, streams, arrays = [], [], [], {}, {}
    fixed_replicas, fixed_points = {}, {}
    fixed_ids = sorted({row['subject_id'] for row in recomputed if row['protocol'] == 'fixed22plus'})
    require(len(fixed_ids) == 45, 'Fixed bootstrap requires exactly45 participants')
    fixed_weights = cluster_weights(45, 220045)
    arrays['fixed22plus_shared45_weights'] = fixed_weights
    for protocol, budgets in [('remaining_dates', KS), ('fixed22plus', FIXED_KS)]:
        for k in budgets:
            ids = sorted({row['subject_id'] for row in recomputed if row['protocol'] == protocol and row['k'] == k})
            expected_n = EXPECTED_COVERAGE[k][0] if protocol == 'remaining_dates' else 45
            require(len(ids) == expected_n and (protocol != 'fixed22plus' or ids == fixed_ids), 'Bootstrap participant cohort differs')
            stream_code = 100000 + k if protocol == 'remaining_dates' else 220045
            weights = cluster_weights(len(ids), stream_code) if protocol == 'remaining_dates' else fixed_weights
            if protocol == 'remaining_dates':
                arrays['remaining_dates_k' + str(k) + '_weights'] = weights
            stream_name = protocol + ('_k' + str(k) if protocol == 'remaining_dates' else '_shared45')
            streams[stream_name] = {'seed_sequence_entropy': [RANDOM_SEED, stream_code], 'participant_order': ids, 'draws': DRAW_COUNT, 'all_methods_and_components_share_draws': True}
            matrix = np.asarray([[[indexed[(protocol, sid, k, method)][target] for target in TARGETS] for method in METHODS] for sid in ids])
            counts = {method: sum(indexed[(protocol, sid, k, method)]['n_test'] for sid in ids) for method in METHODS}
            require(len(set(counts.values())) == 1, 'Method test-window counts differ')
            expected_windows = EXPECTED_COVERAGE[k][1] if protocol == 'remaining_dates' else 26224
            require(next(iter(counts.values())) == expected_windows, 'Bootstrap test-window coverage differs')
            point, replicas = participant_bootstrap(matrix, weights)
            if protocol == 'fixed22plus':
                fixed_points[k], fixed_replicas[k] = point, replicas
            base = {'protocol': protocol, 'k': k, 'n_participants': len(ids), 'n_test_unique': expected_windows, 'aggregation': 'equal_participant_window_MAE', 'bootstrap_stream': stream_name, 'resamples': DRAW_COUNT, 'units': 'mmHg'}
            _, lower, upper = interval(point, replicas)
            for m, method in enumerate(METHODS):
                for t, target in enumerate(TARGETS):
                    summary.append({**base, 'method': method, 'target': target, 'estimate': float(point[m, t]), 'ci_lower': float(lower[m, t]), 'ci_upper': float(upper[m, t])})
            for a, b in [('finetune', 'personal_mean'), ('finetune', 'frozen_source'), ('personal_mean', 'frozen_source')]:
                ai, bi = METHODS.index(a), METHODS.index(b)
                delta, low, high = interval(point[ai] - point[bi], replicas[:, ai] - replicas[:, bi])
                for t, target in enumerate(TARGETS):
                    paired.append({**base, 'contrast': a + '_minus_' + b, 'target': target, 'estimate': float(delta[t]), 'ci_lower': float(low[t]), 'ci_upper': float(high[t]), 'pairing': 'same_participant_budget_and_canonical_window_UID_labels'})
    frozen_index = METHODS.index('frozen_source')
    require(all(np.array_equal(fixed_points[k][frozen_index], fixed_points[1][frozen_index]) and np.array_equal(fixed_replicas[k][:, frozen_index], fixed_replicas[1][:, frozen_index]) for k in FIXED_KS), 'Fixed-test frozen-source error/CI changed with calibration budget')
    for earlier, later in itertools.combinations(FIXED_KS, 2):
        difference, low, high = interval(fixed_points[later] - fixed_points[earlier], fixed_replicas[later] - fixed_replicas[earlier])
        for m, method in enumerate(METHODS):
            for t, target in enumerate(TARGETS):
                budget_contrasts.append({'protocol': 'fixed22plus', 'earlier_k': earlier, 'later_k': later, 'method': method, 'target': target, 'n_participants': 45, 'n_test_unique': 26224, 'estimate': float(difference[m, t]), 'ci_lower': float(low[m, t]), 'ci_upper': float(high[m, t]), 'resamples': DRAW_COUNT, 'units': 'mmHg', 'pairing': 'same45_participants_same26224_test_UIDs_shared_draws', 'multiplicity': 'marginal_unadjusted_no_threshold_claim'})
    return {'summary': summary, 'paired_method_differences': paired, 'fixed_budget_differences': budget_contrasts, 'bootstrap_streams': streams, 'scope': SCOPE}, arrays


def tex_number(row, signed=False):
    spec = '+.2f' if signed else '.2f'
    return format(row['estimate'], spec) + ' [' + format(row['ci_lower'], spec) + ', ' + format(row['ci_upper'], spec) + ']'


def tex_escape(text):
    return str(text).replace('_', r'\_').replace('&', r'\&').replace('%', r'\%')


def make_tables(result):
    summary = {(r['protocol'], r['k'], r['method'], r['target']): r for r in result['summary']}
    paired = {(r['protocol'], r['k'], r['contrast'], r['target']): r for r in result['paired_method_differences']}
    labels = {'finetune': 'Full FT', 'personal_mean': 'Personal mean', 'frozen_source': 'Frozen source'}
    main = [r'\begin{table}[tbp]', r'\caption{New canonical ResNet calibration replay: participant-macro window Mean MAE and participant-cluster 95\% CI (mmHg).}', r'\label{tab:revision_calibration_c86}', r'\centering\small\setlength{\tabcolsep}{3pt}', r'\begin{tabular}{rrp{0.19\linewidth}p{0.19\linewidth}p{0.19\linewidth}p{0.19\linewidth}}', r'\hline', r'$k$ & $N$ & Full FT & Personal mean & Frozen source & FT minus personal mean\\', r'\hline']
    for protocol, budgets, heading in [('remaining_dates', KS, 'Remaining recorded dates; eligible cohort and tests vary with $k$'), ('fixed22plus', FIXED_KS, 'Fixed recorded dates $\\geq22$; same 45 participants and 26,224 tests')]:
        main.append(r'\multicolumn{6}{l}{\textit{' + heading + r'}}\\')
        for k in budgets:
            rows = [summary[(protocol, k, method, 'Mean')] for method in ['finetune', 'personal_mean', 'frozen_source']]
            delta = paired[(protocol, k, 'finetune_minus_personal_mean', 'Mean')]
            main.append(f"{k} & {rows[0]['n_participants']} & " + ' & '.join(tex_number(row) for row in rows) + ' & ' + tex_number(delta, True) + r'\\')
        main.append(r'\hline')
    main += [r'\end{tabular}', r'\par\smallskip\begin{minipage}{\linewidth}\footnotesize Equal participant weights follow averaging absolute window errors within each participant; Mean averages SBP and DBP. Remaining-date test counts are 122,339/108,141/82,547/49,400/26,224/8,189 at $k=1/3/7/14/21/30$. Only the fixed22+ block keeps the same participants and test keys across budgets; $k=30$ is excluded from that block. Paired differences use identical test windows within a budget. Each of 2,000 resamples draws participants (seed 20261127), with common draws for all methods/components within a budget and across all five fixed22+ budgets. Intervals condition on the fixed ResNet configuration, source checkpoint and optimization seed 42; they do not establish a universal calibration threshold, cover the historical 13-model comparison, or replace FT in another method-comparison experiment.\end{minipage}', r'\end{table}']
    full = [r'\begingroup\small\setlength{\tabcolsep}{4pt}', r'\begin{longtable}{rrp{0.19\linewidth}p{0.22\linewidth}p{0.22\linewidth}p{0.22\linewidth}}', r'\caption{Complete SBP, DBP and Mean MAE with participant-cluster 95\% CIs for the new fixed-configuration C86 ResNet replay (mmHg).}\label{tab:revision_calibration_c86_full}\\', r'\hline $k$ & $N$ & Condition & SBP & DBP & Mean\\\hline\endfirsthead', r'\multicolumn{6}{l}{Table \thetable\ continued}\\\hline $k$ & $N$ & Condition & SBP & DBP & Mean\\\hline\endhead', r'\hline\multicolumn{6}{r}{Continued on next page}\\\endfoot', r'\hline\endlastfoot']
    for protocol, budgets in [('remaining_dates', KS), ('fixed22plus', FIXED_KS)]:
        heading = 'Remaining dates (changing eligible cohort/tests)' if protocol == 'remaining_dates' else 'Fixed22+ (same 45 participants/26,224 test windows)'
        full.append(r'\multicolumn{6}{l}{\textbf{' + heading + r'}}\\')
        for k in budgets:
            for method in ['finetune', 'personal_mean', 'frozen_source']:
                values = [summary[(protocol, k, method, target)] for target in TARGETS]
                full.append(f"{k} & {values[0]['n_participants']} & {labels[method]} & " + ' & '.join(tex_number(row) for row in values) + r'\\')
    full += [r'\end{longtable}', r'\noindent\footnotesize Full FT, personal mean and frozen source use identical canonical test keys/labels within every participant/budget. Personal mean uses all first-$k$ fit and validation labels only. Fixed22+ evaluates a subset of predictions from the same fitted state, without refitting. Remaining-date budgets have different eligible cohorts/tests; their differences are not paired effects of additional calibration. $k=30$ has 16 participants and is not a fixed22+ condition. All intervals are conditional on the original fixed configuration and one source/optimization-seed run.', r'\endgroup']
    differences = [r'\begingroup\small\setlength{\tabcolsep}{3pt}', r'\begin{longtable}{rrp{0.19\linewidth}p{0.22\linewidth}p{0.22\linewidth}p{0.22\linewidth}}', r'\caption{Paired method differences for the new C86 ResNet replay, with participant-cluster 95\% CIs (mmHg).}\label{tab:revision_calibration_c86_paired}\\', r'\hline $k$ & $N$ & Contrast & SBP & DBP & Mean\\\hline\endfirsthead', r'\multicolumn{6}{l}{Table \thetable\ continued}\\\hline $k$ & $N$ & Contrast & SBP & DBP & Mean\\\hline\endhead', r'\hline\multicolumn{6}{r}{Continued on next page}\\\endfoot', r'\hline\endlastfoot']
    for protocol, budgets in [('remaining_dates', KS), ('fixed22plus', FIXED_KS)]:
        differences.append(r'\multicolumn{6}{l}{\textbf{' + ('Remaining dates' if protocol == 'remaining_dates' else 'Fixed22+') + r'}}\\')
        for k in budgets:
            for contrast, label in [('finetune_minus_personal_mean', 'FT $-$ personal mean'), ('finetune_minus_frozen_source', 'FT $-$ frozen source'), ('personal_mean_minus_frozen_source', 'Personal mean $-$ frozen')]:
                values = [paired[(protocol, k, contrast, target)] for target in TARGETS]
                differences.append(f"{k} & {values[0]['n_participants']} & {label} & " + ' & '.join(tex_number(row, True) for row in values) + r'\\')
    differences += [r'\end{longtable}', r'\noindent\footnotesize Negative differences favor the first named condition. Paired participant errors are differenced before resampling; marginal CI endpoints are not subtracted. Same-budget methods share identical participant/window/label identities. Each remaining-date budget has its own eligible-cohort bootstrap. Fixed22+ uses one common 45-participant draw matrix for every budget and method. Intervals are marginal, unadjusted for multiple comparisons, and exclude training-seed variation.', r'\endgroup']
    across = [r'\begingroup\small\setlength{\tabcolsep}{4pt}', r'\begin{longtable}{p{0.13\linewidth}p{0.14\linewidth}p{0.21\linewidth}p{0.21\linewidth}p{0.21\linewidth}}', r'\caption{Fixed22+ paired changes with calibration budget on the same 45 participants and 26,224 test windows, with participant-cluster 95\% CIs (mmHg).}\label{tab:revision_calibration_fixed22_budget}\\', r'\hline Condition & Later $k$ minus earlier $k$ & SBP & DBP & Mean\\\hline\endfirsthead', r'\multicolumn{5}{l}{Table \thetable\ continued}\\\hline Condition & Later $k$ minus earlier $k$ & SBP & DBP & Mean\\\hline\endhead', r'\hline\multicolumn{5}{r}{Continued on next page}\\\endfoot', r'\hline\endlastfoot']
    lookup = {(r['method'], r['earlier_k'], r['later_k'], r['target']): r for r in result['fixed_budget_differences']}
    for method in ['finetune', 'personal_mean', 'frozen_source']:
        for earlier, later in itertools.combinations(FIXED_KS, 2):
            across.append(labels[method] + f' & {later} $-$ {earlier} & ' + ' & '.join(tex_number(lookup[(method, earlier, later, target)], True) for target in TARGETS) + r'\\')
    across += [r'\end{longtable}', r'\noindent\footnotesize All contrasts use the same fixed 45 participants and canonical test UIDs/labels; $k=30$ is excluded. A single participant-bootstrap draw matrix is shared across all five budgets, three conditions and two BP components. Negative changes indicate lower error at the larger budget. These marginal unadjusted intervals condition on one configuration/checkpoint/optimization seed and do not identify a universal saturation or calibration threshold.', r'\endgroup']
    return {'tab_revision_calibration_c86.tex': '\n'.join(main) + '\n', 'tab_revision_calibration_c86_full.tex': '\n'.join(full) + '\n', 'tab_revision_calibration_c86_paired.tex': '\n'.join(differences) + '\n', 'tab_revision_calibration_fixed22_budget.tex': '\n'.join(across) + '\n'}


def write_csv(path, records):
    require(bool(records), 'Refusing empty scientific CSV')
    with Path(path).open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(records)


def write_outputs(args, inputs, participant_metrics, validation, result, arrays):
    destination = Path(args.output_dir).resolve()
    require(not destination.exists(), 'Output directory already exists; no overwrite')
    require(destination.parent.is_dir(), 'Output parent must already exist')
    staging = destination.with_name(destination.name + '.staging_' + uuid.uuid4().hex[:12])
    staging.mkdir()
    tables = make_tables(result)
    for name, text in tables.items():
        (staging / name).write_text(text, encoding='utf-8')
    write_csv(staging / 'participant_metrics_recomputed.csv', participant_metrics)
    for name, records in [('calibration_curve_data.csv', result['summary']), ('paired_method_differences.csv', result['paired_method_differences']), ('fixed22plus_budget_differences.csv', result['fixed_budget_differences'])]:
        write_csv(staging / name, records)
    np.savez_compressed(staging / 'bootstrap_cluster_weights.npz', **arrays)
    (staging / 'calibration_statistics.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    ledger = {'schema': 'ppgbpbench.calibration-statistics-input-ledger.v1', 'source_script_sha256': sha(Path(__file__)), 'registered_pins': PINS, 'merge_audit_sha256_supplied_from_download_receipt': args.merge_audit_sha256, 'inputs': inputs.files, 'recomputed_validation': validation, 'scope': SCOPE}
    (staging / 'input_ledger.json').write_text(json.dumps(ledger, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    audit = {'schema': 'ppgbpbench.calibration-statistics-audit.v1', 'status': 'passed', 'created_utc': dt.datetime.now(dt.timezone.utc).isoformat(), 'scientific_output_from_actual_complete_C86': True, 'cohort': 'C86', 'source_script_sha256': sha(Path(__file__)), 'merge_audit_sha256': args.merge_audit_sha256, 'registered_pins': PINS, 'summary_rows': len(result['summary']), 'method_difference_rows': len(result['paired_method_differences']), 'fixed_budget_difference_rows': len(result['fixed_budget_differences']), 'participant_metric_rows': len(participant_metrics), 'bootstrap_draws': DRAW_COUNT, 'seed': RANDOM_SEED, 'output_sha256': {path.name: sha(path) for path in sorted(staging.iterdir())}, 'scope': SCOPE}
    (staging / 'analysis_audit.json').write_text(json.dumps(audit, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    require(not destination.exists(), 'Output appeared while analysis was running; staging retained without overwrite')
    staging.rename(destination)
    print(json.dumps({'status': 'passed', 'output_dir': str(destination), 'analysis_audit_sha256': sha(destination / 'analysis_audit.json'), 'summary_rows': len(result['summary']), 'scope': SCOPE}, indent=2))


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    for name in ['calibration-root', 'manifest-dir', 'bundle-dir', 'source-checkpoint', 'config', 'controller', 'output-dir', 'merge-audit-sha256']:
        result.add_argument('--' + name, required=True)
    return result


def main():
    args = parser().parse_args()
    require(not Path(args.output_dir).exists(), 'Output already exists; no overwrite')
    inputs = Inputs(args)
    inputs.gate()
    windows, membership = inputs.canonical()
    participant_metrics, validation = inputs.predictions(windows, membership)
    result, arrays = calculate(participant_metrics)
    # Recheck every byte-bound input before committing any scientific output.
    for path, receipt in inputs.files.items():
        require(sha(path) == receipt['sha256'], 'Input changed during analysis: ' + path)
    write_outputs(args, inputs, participant_metrics, validation, result, arrays)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
