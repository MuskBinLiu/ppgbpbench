"""Registered grid construction and independent D18-only settings selection."""
from __future__ import annotations
import argparse
from collections import defaultdict
import datetime as dt
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'methods_004'))
from campaign_scope import REGISTRY_SHA, TUNED_METHODS, register, registry, registered
from config_tools import MANIFEST_SHA, SOURCE_SHA, generate_grid, hash_object, validate_config
from audit_adaptation import AUDIT_GUARD_VERSION


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_new(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write('\n')


def base():
    original = read(HERE / 'base_calibration.json')
    return {'model': original['model'], 'training': {'batch_size': 32, 'weight_decay': 0.0},
            'early_stopping': {'val_ratio': .15, 'patience': 20, 'min_delta': .005, 'min_epochs': 15}}


def ft_grid(task):
    return [register(value) for value in generate_grid(base(), task, 'ft')]


def calibration_grid(ft):
    return [register(value) for value in generate_grid(base(), 'calibration', 'methods', ft) if value['method'] != 'head_only']


def bn_grid(ft):
    values = generate_grid(base(), 'calibration', 'methods', ft, True)
    return [register(value, 'bn_ablation') for value in values if value['method'] == 'head_only' or
            value['method'] == 'lora' and value['bn_policy'] == 'update' and value['method_params']['rank'] == 8 and value['training']['lr'] == .001]


def top2_calibration(receipt, method):
    if receipt['campaign_registry_sha256'] != REGISTRY_SHA or receipt.get('E68_results_opened') is not False:
        raise ValueError('Unregistered or E68-contaminated calibration selection receipt')
    rows = [row for row in receipt['candidate_scores'] if row['config']['task'] == 'calibration' and row['config']['method'] == method]
    if len(rows) != 4:
        raise ValueError('Top2 continuation requires the complete four-candidate calibration grid')
    return sorted(rows, key=lambda row: (row['development_score'], row['config_sha256']))[:2]


def continual_grid(ft, calibration_receipt):
    accepted = {}
    for method in ('ewc', 'lwf', 'lora'):
        rows = top2_calibration(calibration_receipt, method)
        accepted[method] = {(row['config']['method_params']['rank'], row['config']['training']['lr']) if method == 'lora' else row['config']['method_params']['coefficient'] for row in rows}
    result = []
    for value in generate_grid(base(), 'continual', 'methods', ft):
        method = value['method']
        if method == 'head_only':
            continue
        key = (value['method_params']['rank'], value['training']['lr']) if method == 'lora' else value['method_params']['coefficient']
        if key in accepted[method]:
            result.append(register(value))
    if len(result) != 6 or any(sum(row['method'] == method for row in result) != 2 for method in accepted):
        raise ValueError('Continual development must retain exactly two candidates per regularized method')
    return result


def write_stage(path, name, configs, anchors=None):
    path = Path(path)
    if path.exists():
        raise FileExistsError('Stage grid is immutable; no regeneration/resume')
    path.mkdir(parents=True)
    records = []
    for config in configs:
        validate_config(config)
        if not registered(config):
            raise ValueError('Missing campaign scope')
        config_id = hash_object(config)
        target = path / (config['method'] + '_' + config_id[:12] + '.json')
        write_new(target, config)
        records.append({'config_id': config_id, 'config': config, 'config_file': target.name, 'config_sha256': sha(target)})
    receipt = {'schema': 'ppgbpbench.d18-stage-grid.v4', 'name': name, 'campaign_registry_sha256': REGISTRY_SHA,
               'generator_sha256': sha(__file__), 'anchors': anchors or {}, 'candidates': records,
               'status': 'registered_not_executed', 'no_E68_scores_opened': True}
    write_new(path / 'stage_grid.json', receipt)
    return receipt


def checked_anchor(stage, name):
    value = stage['anchors'][name]
    if sha(value['path']) != value['sha256']:
        raise ValueError('Stage selection anchor changed')
    receipt = read(value['path'])
    if receipt['campaign_registry_sha256'] != REGISTRY_SHA or receipt.get('E68_results_opened') is not False:
        raise ValueError('Stage selection anchor is not an authorized D18 receipt')
    return receipt


def validate_stage(stage):
    name = stage['name']
    if name in ('calibration_ft', 'continual_ft'):
        expected = ft_grid(name.split('_')[0])
    elif name in ('calibration_methods', 'bn_ablation', 'continual_methods'):
        ft_receipt = checked_anchor(stage, 'ft_settings')
        task = 'continual' if name == 'continual_methods' else 'calibration'
        ft = ft_receipt['selected_configs'][task]['finetune']['config']
        if name == 'calibration_methods':
            expected = calibration_grid(ft)
        elif name == 'bn_ablation':
            expected = bn_grid(ft)
        else:
            expected = continual_grid(ft, checked_anchor(stage, 'calibration_settings'))
    else:
        raise ValueError('Unregistered stage name')
    expected_map = {hash_object(config): config for config in expected}
    actual = {row['config_id']: row['config'] for row in stage['candidates']}
    if len(actual) != len(stage['candidates']) or actual != expected_map:
        raise ValueError('Stage candidates differ from the preregistered recipe')


def select(stage_paths, run_index, tasks, methods, output, utils):
    sys.path.insert(0, str(utils))
    from protocol_io import iter_csv
    expected = {}
    for path in stage_paths:
        stage = read(path)
        if stage['campaign_registry_sha256'] != REGISTRY_SHA or stage['generator_sha256'] != sha(__file__):
            raise ValueError('Stage grid/generator changed')
        validate_stage(stage)
        for row in stage['candidates']:
            row = dict(row, config_file=str((Path(path).parent / row['config_file']).resolve()))
            config = row['config']
            if config['task'] not in tasks or config['method'] not in methods or config['_d18_campaign']['candidate_role'] != 'primary_search':
                continue
            if sha(row['config_file']) != row['config_sha256'] or read(row['config_file']) != config:
                raise ValueError('Stage configuration changed')
            if row['config_id'] in expected:
                raise ValueError('Duplicate grid candidate')
            expected[row['config_id']] = row
    if not expected:
        raise ValueError('An empty grid cannot select settings')
    subjects = set(registry()['development_subjects'])
    candidates, seeds = [], set()
    for identity, entry in expected.items():
        if identity not in run_index:
            raise ValueError('Incomplete D18 grid')
        folder = Path(run_index[identity])
        run = read(folder / 'run_metadata.json')
        config = validate_config(run['config'])
        if run['cohort'] != 'D18' or run['pilot'] or run['status'] != 'completed' or run.get('eligible_for_primary_tables') is not True or set(run['participants']) != subjects:
            raise ValueError('Only complete registered full-D18 primary runs may select settings')
        if config != entry['config'] or run['config_id'] != identity or run['config_sha256'] != entry['config_sha256']:
            raise ValueError('Actual candidate differs from its registered grid')
        if run['checkpoint_sha256'] != SOURCE_SHA or run['canonical_manifest_sha256'] != MANIFEST_SHA:
            raise ValueError('Candidate data/initialization version changed')
        audit = read(folder / 'audit_receipt.json')
        if audit['status'] != 'passed' or audit['run_metadata_sha256'] != sha(folder / 'run_metadata.json') or audit.get('guard_version') != AUDIT_GUARD_VERSION or audit.get('auditor_sha256') != sha(HERE / 'methods_004/audit_adaptation.py') or audit.get('campaign_registry_sha256') != REGISTRY_SHA:
            raise ValueError('Current independent guard004 audit is required')
        for name, digest in run['output_hashes'].items():
            if sha(folder / name) != digest:
                raise ValueError('Candidate output changed after auditing')
        seed_tuple = tuple(run[field] for field in ('optimization_seed', 'construction_seed', 'inference_seed'))
        if seed_tuple != (42, 42, 42):
            raise ValueError('Candidate seed differs from the registered common seeds')
        seeds.add(seed_tuple)
        phase = 'post_calibration' if config['task'] == 'calibration' else 'pre_update'
        protocol = 'remaining_dates' if config['task'] == 'calibration' else 'rq4_prepost'
        records = [row for row in iter_csv(folder / 'metrics.csv') if row['method'] == config['method'] and row['phase'] == phase and row['protocol'] == protocol]
        by_subject = defaultdict(list)
        for row in records:
            value = float(row['mean_mae'])
            if not math.isfinite(value):
                raise ValueError('Nonfinite D18 selection score')
            by_subject[row['subject_id']].append(value)
        if set(by_subject) != subjects:
            raise ValueError('Candidate scoring participant coverage differs')
        if config['task'] == 'calibration' and (len(records) != 36 or {(row['subject_id'], row['k']) for row in records} != {(sid, str(k)) for sid in subjects for k in (1, 3)}):
            raise ValueError('Calibration selection must use exactly D18 x k1/3')
        score_keys = sorted((row['subject_id'], row['k'], row['day_index'], row['test_keys_sha256']) for row in records)
        candidates.append(dict(entry, run_dir=str(folder), development_score=statistics.mean(statistics.mean(values) for values in by_subject.values()),
                               score_keys=score_keys, optimization_seed=42, construction_seed=42, inference_seed=42,
                               run_metadata_sha256=sha(folder / 'run_metadata.json'), audit_receipt_sha256=sha(folder / 'audit_receipt.json')))
    if seeds != {(42, 42, 42)}:
        raise ValueError('D18 candidates lack a common seed context')
    selected = {}
    for task in tasks:
        selected[task] = {}
        task_rows = [row for row in candidates if row['config']['task'] == task]
        if len({tuple(map(tuple, row['score_keys'])) for row in task_rows}) != 1:
            raise ValueError('Candidate scoring keys differ within task')
        for method in methods:
            rows = [row for row in task_rows if row['config']['method'] == method]
            if len(rows) != (4 if task == 'calibration' else 2):
                raise ValueError('Registered candidate count differs for task/method')
            selected[task][method] = min(rows, key=lambda row: (row['development_score'], row['config_sha256']))
        ft_identity = selected[task]['finetune']['config_id']
        for row in task_rows:
            if row['config']['method'] != 'finetune' and row['config'].get('development_ft_base_config_id') != ft_identity:
                raise ValueError('Regularized grid was not anchored to this task actual FT winner')
    receipt = {'schema': 'ppgbpbench.frozen-adaptation-settings.v1', 'frozen_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
               'campaign_registry_sha256': REGISTRY_SHA, 'canonical_manifest_sha256': MANIFEST_SHA, 'checkpoint_sha256': SOURCE_SHA,
               'development_subjects': sorted(subjects), 'E68_results_opened': False,
               'seed_policy': {'optimization_seed': 42, 'construction_seed': 42, 'inference_seed': 42, 'aggregation': 'single_common_seed_tuple'},
               'selected_configs': selected, 'candidate_scores': candidates,
               'frozen_tasks_for_e68': tasks if set(methods) == set(TUNED_METHODS) else [],
               'calibration_selection_k_values': [1, 3], 'E68_calibration_k_values': [1, 3, 7, 14, 21, 30],
               'continual_selection_phase': 'pre_update', 'continual_post_update_used_for_selection': False,
               'score_rule': registry()['calibration']['score'] + ' Continual: ' + registry()['continual']['score'],
               'stage_manifest_sha256': {str(path): sha(path) for path in stage_paths}}
    write_new(output, receipt)
    return receipt


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage-manifests', type=Path, nargs='+', required=True)
    parser.add_argument('--run-index', type=Path, required=True)
    parser.add_argument('--tasks', nargs='+', choices=['calibration', 'continual'], required=True)
    parser.add_argument('--methods', nargs='+', choices=TUNED_METHODS, default=list(TUNED_METHODS))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--utils-dir', type=Path, default=HERE / 'utils')
    args = parser.parse_args()
    result = select(args.stage_manifests, read(args.run_index), args.tasks, args.methods, args.output, args.utils_dir)
    print(json.dumps({'output': str(args.output), 'frozen_tasks_for_e68': result['frozen_tasks_for_e68']}))
