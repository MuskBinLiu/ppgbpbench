"""Package, identity, numerical-setting and preflight guards for A06v3."""
from __future__ import annotations
import importlib.metadata
import math
from pathlib import Path
import sys
from identity import PARTITIONS, read, require, sha, write


def activate(stage):
    root = Path(stage) / 'frozen_v2/code_snapshot'
    sys.path.insert(0, str(root / 'Time-Series-Library'))
    sys.path.insert(0, str(root / 'src'))


def packages():
    result = {}
    for name in ['torch', 'numpy', 'pandas', 'PyYAML', 'scipy', 'einops', 'reformer-pytorch']:
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result[name] = None
    return result


def load_campaign(stage):
    # The queue lists the four architectures and all three optimization seeds.
    # Its manifest identifies the exact files used in the patient-grouped rerun.
    stage = Path(stage).resolve()
    queue = read(stage / 'queue.json')
    require(sha(stage / 'package_manifest.json') == queue['package_manifest_sha256'], 'A06v3 package manifest changed')
    for row in read(stage / 'package_manifest.json')['files']:
        path = (stage / row['path']).resolve()
        require(stage in path.parents and sha(path) == row['sha256'], 'A06v3 frozen file changed/escaped: ' + row['path'])
    require(queue['split_seed'] == 42 and queue['new_fits'] == 12 and len(queue['jobs']) == 12 and len({j['output_dir'] for j in queue['jobs']}) == 12, 'Require12 independent new patient-grouped fits')
    require(sha(stage / 'identity/identity_manifest.json') == queue['identity_manifest_sha256'], 'Patient assignment changed')
    identity = read(stage / 'identity/identity_manifest.json')
    require(identity['used_cases'] == 3318 and identity['used_true_patients'] == 3203 and identity['patient_counts'] == {'train': 2242, 'val': 320, 'test': 641}, 'Registered true-patient cohort changed')
    require(sha(stage / 'frozen_v2/snapshot_manifest.json') == queue['legacy_v2_snapshot_manifest_sha256'], 'Legacy source snapshot manifest changed')
    legacy_files = read(stage / 'frozen_v2/snapshot_manifest.json')['files']
    require(len(legacy_files) == 191, 'Expected frozen191-file original implementation snapshot')
    for row in legacy_files:
        path = (stage / 'frozen_v2' / row['path']).resolve()
        require((stage / 'frozen_v2') in path.parents and sha(path) == row['sha256'], 'Original implementation snapshot changed')
    require([(j['model'], j['optimization_seed']) for j in queue['jobs']] == [(m, s) for m in ['resnet1d8', 'vit1d', 'itransformer_p20', 'film'] for s in [42, 43, 44]], 'Model/seed matrix changed')
    for job in queue['jobs']:
        require(sha(stage / job['config']) == job['config_sha256'], 'V3 config changed')
        config = read(stage / job['config'])
        expected = read(stage / job['base_config'])
        # Start from the original model configuration and spell out each change
        # for the rerun. Training and validation read different patient splits.
        expected['seed'], expected['device'] = job['optimization_seed'], 'cuda:0'
        expected['training']['auto_resume'], expected['training']['output_dir'] = False, job['output_dir']
        expected['evaluation']['final_datasets'] = []
        for section, partition in [('dataset', 'train'), ('evaluation', 'val')]:
            new_dataset = {'name': 'patient_grouped_ppg_bp', 'params': {'materialized_dir': queue['materialized_dir'], 'legacy_data_dir': queue['legacy_data_dir'], 'split': partition, 'cache_size': 2, 'identity_manifest_sha256': queue['identity_manifest_sha256']}}
            if section == 'dataset':
                expected['dataset'] = new_dataset
            else:
                expected['evaluation']['dataset'] = new_dataset
        actual = dict(config)
        revision = actual.pop('_revision')
        require(actual == expected, 'Unapproved numerical training/model-setting change: ' + job['id'])
        require(revision['initialization'] == 'from_scratch' and revision['historical_weight_reuse'] is False and revision['split_seed'] == 42 and revision['optimization_seed'] == job['optimization_seed'], 'Source lineage/seeds changed')
        require(revision['source_test_used_for_selection'] is False and not config['evaluation']['final_datasets'], 'Test access during fitting is forbidden')
    return queue


def selected_epoch(values):
    # Replay the training rule in chronological order. An improvement of
    # exactly 0.005 mmHg keeps the earlier epoch because the inequality is strict.
    best, index = math.inf, None
    for epoch, value in enumerate(values, 1):
        require(math.isfinite(value), 'Nonfinite validation history')
        if value < best - .005:
            best, index = value, epoch
    require(index is not None, 'No finite validation-selected checkpoint')
    return index, best


def checked_preflight(stage, queue):
    # Training and scoring reuse these checks only while the patient/window
    # assignment, loader, and runtime still match the inspected experiment.
    result = read(Path(stage) / 'preflight.json')
    require(result['status'] == 'passed' and result['queue_sha256'] == sha(Path(stage) / 'queue.json') and result['package_manifest_sha256'] == queue['package_manifest_sha256'], 'Actual full V3 preflight required')
    require(result['identity_manifest_sha256'] == queue['identity_manifest_sha256'] and result['windows_manifest_sha256'] == sha(Path(queue['materialized_dir']) / 'windows_manifest.json'), 'Materialized patient data changed')
    require(result['runtime']['executable'] == sys.executable and result['runtime']['python'] == sys.version and result['runtime']['packages'] == packages(), 'Preflight runtime changed')
    require(all(value == 0 for value in result['true_patient_intersections'].values()) and len(result['model_checks']) == 4, 'Patient-disjointness/model preflight incomplete')
    require(len(result.get('dataset_wrapper_checks', [])) == 3 and all(r['exact_original_tensors'] is True and r['real_Torch_DataLoader_collate_passed'] is True and r['actual_registry_build_passed'] is True and r['frozen_training_import_binds_new_registry'] is True for r in result['dataset_wrapper_checks']), 'Actual Torch patient-wrapper integration gate missing')
    for row in result['source_files'] + result['materialized_files']:
        stat = Path(row['path']).stat()
        require((stat.st_size, stat.st_mtime_ns) == (row['size'], row['mtime_ns']), 'Frozen data artifact stat changed: ' + row['path'])
    return result
