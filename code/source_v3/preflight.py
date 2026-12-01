"""Full4m metadata/array integrity and train-only constant; no training/test scores."""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from identity import PARTITIONS, integer_identity, read, require, sha, write
from materialize_windows import csv_rows, verified_cases
from common import load_campaign, activate, packages


def file_record(path):
    path = Path(path).resolve();stat = path.stat()
    return {'path': str(path), 'size': stat.st_size, 'mtime_ns': stat.st_mtime_ns, 'sha256': sha(path)}


def scan(stage, queue):
    root = Path(queue['materialized_dir'])
    manifest = read(root / 'windows_manifest.json')
    require(manifest['identity_manifest_sha256'] == queue['identity_manifest_sha256'], 'Window manifest uses another identity partition')
    identity, cases = verified_cases(Path(stage) / 'identity', queue['identity_manifest_sha256'])
    arrays, materialized_files = {}, []
    for partition in PARTITIONS:
        path = root / (partition + '_indices.npy')
        arrays[partition] = np.load(path, mmap_mode='r', allow_pickle=False)
        require(arrays[partition].dtype == np.int64 and arrays[partition].ndim == 1, 'Subset indices must be1D int64')
    for name, record in manifest['artifacts'].items():
        require(sha(root / name) == record['sha256'], 'Materialized artifact changed')
        materialized_files.append(file_record(root / name))
    offsets, case_counts = Counter(), Counter()
    patient_sets = {p: set() for p in PARTITIONS};sampled_patients = set()
    source_files, seen_paths = [], set()
    label_hash, index_hash = hashlib.sha256(), hashlib.sha256()
    train_sum = np.zeros(2, dtype=np.float64);train_n = 0
    global_row = 0
    for source in manifest['source_shards']:
        require(source['legacy_global_start'] == global_row, 'Source shard order/offset changed')
        n = int(source['num_rows'])
        ppg = np.load(source['ppg_path'], mmap_mode='r', allow_pickle=False)
        target = np.load(source['target_bp_path'], mmap_mode='r', allow_pickle=False)
        require(ppg.shape == (n, 1, 1000) and target.shape == (n, 2), 'PPG/label source shape differs')
        require(ppg.dtype.kind in 'fiu' and target.dtype.kind in 'fiu' and not ppg.flags.writeable and not target.flags.writeable, 'Numeric read-only memory maps required')
        for first in range(0, n, 4096):
            require(np.isfinite(ppg[first:first + 4096]).all() and np.isfinite(target[first:first + 4096]).all(), 'Nonfinite source values; do not silently exclude rows')
        require(sha(source['metadata_path']) == source['metadata_sha256'], 'Legacy metadata changed after full mapping')
        train_mask = np.zeros(n, dtype=bool)
        seen = 0
        for i, raw in enumerate(csv_rows(source['metadata_path'])):
            case = integer_identity(raw['subject_id'])
            require(case in cases and cases[case]['legacy_split'] == source['legacy_split'], 'Legacy case/root mapping changed')
            assigned = cases[case];partition, patient = assigned['partition'], assigned['patient_id']
            require(offsets[partition] < len(arrays[partition]) and int(arrays[partition][offsets[partition]]) == global_row + i, 'Full independent per-window subset identity mismatch')
            if partition == 'train':train_mask[i] = True
            if partition == 'test' and offsets[partition] % 4 == 0:sampled_patients.add(patient)
            offsets[partition] += 1;case_counts[case] += 1;patient_sets[partition].add(patient);seen += 1
        require(seen == n, 'Metadata/target array row mismatch')
        # Exactly the float32 labels returned by the frozen original reader.
        effective = np.asarray(target[train_mask], dtype='<f4')
        train_sum += effective.astype(np.float64).sum(axis=0);train_n += len(effective)
        label_hash.update(effective.tobytes(order='C'))
        index_hash.update((np.flatnonzero(train_mask).astype('<i8') + global_row).tobytes())
        global_row += n
        for key in ['index_path', 'metadata_path', 'ppg_path', 'target_bp_path']:
            path = str(Path(source[key]).resolve())
            if path not in seen_paths:
                source_files.append(file_record(path));seen_paths.add(path)
                print('Hashed read-only source: ' + path, flush=True)
        del ppg, target
    require(global_row == manifest['total_windows'] == identity['total_windows_from_legacy_identity_audit'] and len(case_counts) == identity['used_cases'], 'Full used-source coverage differs')
    for case, row in cases.items():require(case_counts[case] == int(row['windows']), 'Independent case/window count differs')
    for p in PARTITIONS:
        require(offsets[p] == len(arrays[p]) == identity['partitions'][p]['windows_from_legacy_identity_audit'], 'Partition row coverage differs')
        require(len(patient_sets[p]) == identity['patient_counts'][p], 'Partition true patient coverage differs')
    overlaps = {a + '__' + b: len(patient_sets[a] & patient_sets[b]) for a, b in [('train', 'val'), ('train', 'test'), ('val', 'test')]}
    require(not any(overlaps.values()), 'True patient leakage')
    test_subset = {'stride': 4, 'windows': len(range(0, offsets['test'], 4)), 'patients': len(sampled_patients)}
    require(test_subset == {key: manifest['test_subset'][key] for key in ['stride', 'windows', 'patients']}, 'Actual new test subset differs')
    materialized_files.append(file_record(root / 'windows_manifest.json'))
    return {'total_windows': global_row, 'partitions': manifest['partitions'], 'true_patient_intersections': overlaps, 'source_files': source_files,
            'materialized_files': materialized_files, 'test_subset': test_subset, 'train_constant': {'training_only': True, 'windows': train_n,
                'target_dtype': 'Original reader float32 targets summed in float64', 'SBP_DBP_mean_mmHg': (train_sum / train_n).tolist(),
                'effective_float32_labels_sha256': label_hash.hexdigest(), 'ordered_legacy_global_indices_sha256': index_hash.hexdigest()}}


def model_checks(stage, queue, device):
    import torch
    activate(stage)
    from training.factories import build_model_registry
    result = []
    for job in queue['jobs'][::3]:
        config = read(Path(stage) / job['config'])
        torch.manual_seed(42)
        model = build_model_registry().build(config['model']['name'], config['model'].get('params', {})).to(device)
        count = sum(p.numel() for p in model.parameters())
        require(count == queue['expected_model_parameters'][job['model']], 'Source architecture count changed')
        model.train();out = model(torch.zeros(2, 1, 1000, device=device))
        require(list(out.shape) == [2, 2] and torch.isfinite(out).all().item(), 'Synthetic source model forward failed')
        out.abs().mean().backward()
        gradients = [p.grad for p in model.parameters() if p.grad is not None]
        require(gradients and all(torch.isfinite(g).all().item() for g in gradients), 'Synthetic source backward failed')
        result.append({'model': job['model'], 'parameters': count, 'finite_forward_backward': True, 'device': str(device)})
        del model, out
    return result


def wrapper_checks(stage, queue):
    import torch
    activate(stage)
    from torch.utils.data import DataLoader, Subset
    from data.collate import collate_bp_samples
    from patient_dataset import install_registry
    import training.factories as factories
    install_registry()
    import training.train as frozen_training
    require(frozen_training.build_dataset_registry is factories.build_dataset_registry, 'Frozen trainer did not bind the new patient registry')
    result = []
    for partition in PARTITIONS:
        params = {'materialized_dir': queue['materialized_dir'], 'legacy_data_dir': queue['legacy_data_dir'], 'split': partition,
                  'cache_size': 2, 'identity_manifest_sha256': queue['identity_manifest_sha256']}
        dataset = factories.build_dataset_registry().build('patient_grouped_ppg_bp', params)
        sample_indices = [0, len(dataset) - 1]
        require(len(dataset) >= 2, 'Patient partition is too small for integration probe')
        for index in sample_indices:
            wrapped = dataset[index]
            original = dataset.concat[int(dataset.indices[index])]
            require(torch.equal(wrapped.ppg, original.ppg) and torch.equal(wrapped.target_bp, original.target_bp), 'Patient wrapper modified the original source tensors')
            require(wrapped.metadata['subject_id'] == wrapped.metadata['patient_id'] and wrapped.metadata['partition'] == partition,
                    'Real Torch wrapper metadata semantics differ')
            require(wrapped.metadata['caseid'] == integer_identity(original.metadata['subject_id']), 'Original caseid was not preserved')
        batch = next(iter(DataLoader(Subset(dataset, sample_indices), batch_size=2, num_workers=0, collate_fn=collate_bp_samples)))
        require(list(batch['ppg'].shape) == [2, 1, 1000] and list(batch['target_bp'].shape) == [2, 2] and torch.isfinite(batch['ppg']).all().item() and torch.isfinite(batch['target_bp']).all().item(), 'Actual Torch DataLoader/collation failed')
        result.append({'partition': partition, 'checked_partition_indices': sample_indices, 'exact_original_tensors': True,
                       'true_patient_case_metadata_verified': True, 'real_Torch_DataLoader_collate_passed': True,
                       'actual_registry_build_passed': True, 'frozen_training_import_binds_new_registry': True, 'device': 'cpu'})
        del batch, dataset
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage', type=Path, default=Path(__file__).resolve().parent)
    p.add_argument('--device', default='cpu')
    a = p.parse_args();stage = a.stage.resolve();queue = load_campaign(stage)
    require(not (stage / 'preflight.json').exists(), 'Earlier full preflight receipt is immutable')
    result = scan(stage, queue);integration = wrapper_checks(stage, queue);checks = model_checks(stage, queue, a.device)
    result.update(schema='ppgbpbench.A06-true-patient-preflight.v3', status='passed', queue_sha256=sha(stage / 'queue.json'),
        package_manifest_sha256=queue['package_manifest_sha256'], identity_manifest_sha256=queue['identity_manifest_sha256'],
        windows_manifest_sha256=sha(Path(queue['materialized_dir']) / 'windows_manifest.json'),
        model_checks=checks, dataset_wrapper_checks=integration, runtime={'python': sys.version, 'executable': sys.executable, 'packages': packages()},
        assignment_used_BP_or_PPG=False, test_scores_opened=False, source_training_executed=False, legacy_fits_reused=False)
    write(stage / 'preflight.json', result)
    print(json.dumps({'status': 'passed', 'partitions': result['partitions'], 'test_subset': result['test_subset'], 'source_training_executed': False}))
