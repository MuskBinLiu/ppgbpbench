"""Prepare-only tool: independent patient-v3 keys/targets/train constant export.

Reads metadata, indices and original target arrays; never PPG, weights or scores.
Run only by root after reviewing this new tool. It never launches training.
"""
from __future__ import annotations
import argparse
import bisect
import csv
import datetime as dt
import gzip
import hashlib
import io
import json
from pathlib import Path
import re
import sys
import uuid
import numpy as np
import pandas as pd
from v3_statistics_common import CONSTANTS, N_CASES, N_PATIENTS, N_WINDOWS, PINS, read, require, sha, v3_key_bytes, validate_campaign, validate_preflight

sys.dont_write_bytecode = True


def integer(value):
    value = str(value)
    require(re.fullmatch(r'[0-9]+(?:\.0+)?', value) is not None and float(value) > 0, 'Invalid original case/patient identifier')
    return str(int(value.split('.')[0]))


def converted_metadata(row):
    # Mirrors frozen data.sharded_dataset._metadata_row(pd.Series) exactly.
    return {str(k): v.item() if hasattr(v, 'item') else v for k, v in row.items() if not pd.isna(v)}


def identity(source, local_row, metadata, assignment, test_index):
    case = integer(metadata['subject_id'])
    require(case in assignment, 'Case missing from frozen patient assignment')
    assigned = assignment[case]
    require(assigned['partition'] == 'test' and assigned['legacy_split'] == source['legacy_split'], 'Reference row outside new test patient partition')
    legacy_row = int(source['legacy_split_start']) + local_row
    return [test_index, int(source['legacy_global_start']) + local_row, assigned['patient_id'], case,
            'v3:' + source['legacy_split'] + ':' + str(legacy_row), str(metadata.get('window_id', ''))]


def export(args):
    stage = Path(args.campaign_dir).resolve()
    queue = validate_campaign(stage)
    preflight = validate_preflight(Path(args.preflight_json))
    output = Path(args.output_dir).resolve()
    require(not output.exists() and output.parent.is_dir(), 'Reference output must be new under an existing parent')
    root = Path(queue['materialized_dir'])
    expected = {r['path']: r for r in preflight['source_files'] + preflight['materialized_files']}
    inputs = {}
    def bind(path):
        path = Path(path).resolve()
        require(str(path) in expected, 'Reference input absent from actual complete v3 preflight')
        item = expected[str(path)]
        require(path.stat().st_size == item['size'] and sha(path) == item['sha256'], 'Reference input changed since preflight: ' + str(path))
        inputs[str(path)] = item['sha256']
        return path
    manifest_path = bind(root / 'windows_manifest.json')
    require(sha(manifest_path) == preflight['windows_manifest_sha256'], 'New patient windows manifest changed')
    manifest = read(manifest_path)
    require(manifest['identity_manifest_sha256'] == PINS['identity_manifest'] and manifest['partitions'] == preflight['partitions'], 'Reference materialization lineage differs')
    indices = {p: np.load(bind(root / (p + '_indices.npy')), mmap_mode='r', allow_pickle=False) for p in ('train', 'val', 'test')}
    for p, value in indices.items():
        require(value.dtype == np.int64 and value.shape == (preflight['partitions'][p]['windows'],) and np.all(np.diff(value) > 0), 'Invalid new patient indices')
    with (stage / 'identity/cases.csv').open(newline='', encoding='utf-8-sig') as f:
        assignment = {r['caseid']: r for r in csv.DictReader(f)}
    require(len(assignment) == 3318, 'Frozen case mapping differs')
    selected = indices['test'][::4]
    require(len(selected) == N_WINDOWS, 'New stride4 subset coverage differs')
    staging = output.with_name(output.name + '.staging_' + uuid.uuid4().hex[:10]);staging.mkdir()
    joint, training_label_hash, train_index_hash = hashlib.sha256(), hashlib.sha256(), hashlib.sha256()
    train_sum, train_n, n = np.zeros(2), 0, 0
    patients, cases, uids = set(), set(), set()
    reference = staging / 'patient_v3_test_reference.csv.gz'
    with reference.open('xb') as raw, gzip.GzipFile(filename='', mode='wb', fileobj=raw, mtime=0) as zipped:
        with io.TextIOWrapper(zipped, encoding='utf-8', newline='') as text:
            writer = csv.writer(text, lineterminator='\n')
            writer.writerow(['test_partition_index', 'legacy_global_row', 'patient_id', 'caseid', 'window_uid', 'legacy_window_id', 'target_sbp', 'target_dbp'])
            expected_start = 0
            for source in manifest['source_shards']:
                first, count = int(source['legacy_global_start']), int(source['num_rows'])
                require(first == expected_start, 'Reference original shard order changed')
                expected_start += count
                targets = np.load(bind(source['target_bp_path']), mmap_mode='r', allow_pickle=False)
                require(targets.shape == (count, 2), 'Reference target shard shape differs')
                left, right = np.searchsorted(indices['train'], [first, first + count])
                training_global = indices['train'][left:right]
                effective = np.asarray(targets[training_global - first], dtype='<f4')
                require(np.isfinite(effective).all(), 'Nonfinite original train labels')
                train_sum += effective.astype(np.float64).sum(axis=0);train_n += len(effective)
                training_label_hash.update(effective.tobytes(order='C'))
                train_index_hash.update(np.asarray(training_global, dtype='<i8').tobytes())
                left, right = np.searchsorted(selected, [first, first + count])
                if left != right:
                    metadata = pd.read_csv(bind(source['metadata_path']))
                    require(len(metadata) == count, 'Reference metadata/target count differs')
                    for global_position in selected[left:right]:
                        local_row = int(global_position) - first
                        meta = converted_metadata(metadata.iloc[local_row])
                        key = identity(source, local_row, meta, assignment, n * 4)
                        require(key[1] == int(selected[n]) and key[4] not in uids, 'Reference UID/global-index alignment differs')
                        target = np.asarray(targets[local_row], dtype=np.float32).astype(np.float64)
                        require(np.isfinite(target).all(), 'Nonfinite original test labels')
                        values = key + target.tolist()
                        joint.update(v3_key_bytes(values));writer.writerow(values)
                        patients.add(key[2]);cases.add(key[3]);uids.add(key[4]);n += 1
                    del metadata
                del targets
    require(n == N_WINDOWS and len(patients) == N_PATIENTS and len(cases) == N_CASES and len(uids) == n, 'New true-patient reference subset coverage differs')
    training = preflight['train_constant']
    require(train_n == 2827813 and np.allclose(train_sum / train_n, CONSTANTS, rtol=0, atol=1e-10), 'New actual train-only constant differs')
    require(training_label_hash.hexdigest() == training['effective_float32_labels_sha256'] and train_index_hash.hexdigest() == training['ordered_legacy_global_indices_sha256'], 'Independent train-only label/index streams differ from actual preflight')
    for path, expected_sha in inputs.items():
        require(sha(path) == expected_sha, 'Reference data input changed during export')
    receipt = {'schema': 'ppgbpbench.A06v3-source-data-reference.v1', 'status': 'passed_independent_data_only_export', 'created_utc': dt.datetime.now(dt.timezone.utc).isoformat(), 'queue_sha256': PINS['queue'], 'package_manifest_sha256': PINS['package_manifest'], 'identity_manifest_sha256': PINS['identity_manifest'], 'preflight_sha256': PINS['preflight'], 'windows_manifest_sha256': preflight['windows_manifest_sha256'], 'patients': N_PATIENTS, 'cases': N_CASES, 'windows': n, 'full_test_windows': 798958, 'stride': 4, 'reference_file': reference.name, 'reference_sha256': sha(reference), 'scoring_key_and_target_sha256': joint.hexdigest(), 'patient_ids_sha256': hashlib.sha256('\n'.join(sorted(patients)).encode()).hexdigest(), 'case_ids_sha256': hashlib.sha256('\n'.join(sorted(cases)).encode()).hexdigest(), 'new_train_constant': {'windows': train_n, 'SBP_DBP_mean_mmHg': (train_sum / train_n).tolist(), 'predeclared_values': list(CONSTANTS), 'effective_float32_labels_sha256': training_label_hash.hexdigest(), 'ordered_legacy_global_indices_sha256': train_index_hash.hexdigest(), 'training_only': True}, 'PPG_weights_predictions_or_model_scores_read': False, 'test_errors_or_performance_computed': False, 'old_cohort_or_constant_used': False, 'input_sha256': inputs, 'exporter_sha256': sha(Path(__file__)), 'common_helpers_sha256': sha(Path(__file__).with_name('v3_statistics_common.py')), 'runtime': {'python': sys.version, 'numpy': np.__version__, 'pandas': pd.__version__}}
    (staging / 'reference_receipt.json').write_text(json.dumps(receipt, indent=2) + '\n', encoding='utf-8')
    require(not output.exists(), 'Concurrent reference destination appeared')
    staging.rename(output)
    print(json.dumps({'status': receipt['status'], 'output_dir': str(output), 'receipt_sha256': sha(output / 'reference_receipt.json'), 'key_target_sha256': joint.hexdigest()}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('campaign-dir', 'preflight-json', 'output-dir'):
        parser.add_argument('--' + key, required=True)
    export(parser.parse_args())
