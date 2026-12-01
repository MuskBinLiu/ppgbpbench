"""Read-only full metadata mapping to the already frozen patient partitions.

Writes small index arrays and identity metadata only; never copies PPG/targets
and never uses labels, waveforms, or model scores to assign a partition.
"""
from __future__ import annotations
import argparse
from array import array
from collections import Counter
import csv
import gzip
import hashlib
import json
from pathlib import Path
import numpy as np
from identity import PARTITIONS, integer_identity, read, require, sha, write


def csv_rows(path):
    with Path(path).open(newline='', encoding='utf-8-sig') as handle:
        yield from csv.DictReader(handle)


def resolve(index, value):
    path = Path(value)
    return path.resolve() if path.is_absolute() else (Path(index).parent / path).resolve()


def verified_cases(identity_dir, expected_sha):
    root = Path(identity_dir)
    require(sha(root / 'identity_manifest.json') == expected_sha, 'Frozen identity manifest changed')
    manifest = read(root / 'identity_manifest.json')
    for name, row in manifest['artifacts'].items():
        require(sha(root / name) == row['sha256'], 'Frozen identity assignment artifact changed')
    cases = {row['caseid']: row for row in csv_rows(root / 'cases.csv')}
    require(len(cases) == manifest['used_cases'], 'Case assignment incomplete')
    patients = {}
    for case, row in cases.items():
        patient = integer_identity(row['patient_id'])
        require(row['partition'] in PARTITIONS and patients.get(patient, row['partition']) == row['partition'], 'Patient split leakage')
        patients[patient] = row['partition']
    require(len(patients) == manifest['used_true_patients'], 'True patient assignment count differs')
    return manifest, cases


def materialize(identity_dir, expected_sha, data_dir, output):
    identity_dir, data_dir, output = Path(identity_dir).resolve(), Path(data_dir).resolve(), Path(output).resolve()
    identity_manifest, cases = verified_cases(identity_dir, expected_sha)
    require(not output.exists(), 'No overwrite/resume of a metadata materialization')
    output.mkdir(parents=True)
    indices = {split: array('q') for split in PARTITIONS}
    counts, observed_cases, patients, sampled_patients = Counter(), Counter(), {s: set() for s in PARTITIONS}, set()
    split_lengths, sources = {}, []
    streams = {s: gzip.open(output / (s + '_metadata.csv.gz'), 'xt', encoding='utf-8', newline='') for s in PARTITIONS}
    fields = ['window_uid', 'partition', 'patient_id', 'subject_id', 'caseid', 'legacy_subject_id', 'legacy_split', 'legacy_split_row', 'legacy_global_row', 'legacy_window_id']
    writers = {s: csv.DictWriter(streams[s], fieldnames=fields) for s in PARTITIONS}
    for writer in writers.values():
        writer.writeheader()
    global_row = 0
    try:
        for legacy_split in PARTITIONS:
            index = data_dir / legacy_split / 'index.csv'
            split_row = 0
            for shard in csv_rows(index):
                require(int(shard['num_channels']) == 1 and int(shard['window_size']) == 1000, 'Legacy tensor contract differs')
                metadata = resolve(index, shard['metadata_path'])
                source = {'legacy_split': legacy_split, 'legacy_split_start': split_row, 'legacy_global_start': global_row,
                          'num_rows': int(shard['num_rows']), 'index_path': str(index), 'metadata_path': str(metadata),
                          'target_bp_path': str(resolve(index, shard['target_bp_path'])), 'ppg_path': str(resolve(index, shard['ppg_path']))}
                seen = 0
                for raw in csv_rows(metadata):
                    case = integer_identity(raw['subject_id'])
                    require(case in cases, 'Metadata contains an unregistered used case')
                    assigned = cases[case]
                    require(assigned['legacy_split'] == legacy_split, 'Metadata case moved from authenticated legacy split')
                    partition, patient = assigned['partition'], assigned['patient_id']
                    within_partition = len(indices[partition])
                    indices[partition].append(global_row)
                    if partition == 'test' and within_partition % 4 == 0:
                        sampled_patients.add(patient)
                    writers[partition].writerow({'window_uid': 'v3:' + legacy_split + ':' + str(split_row), 'partition': partition,
                        'patient_id': patient, 'subject_id': patient, 'caseid': case, 'legacy_subject_id': raw['subject_id'],
                        'legacy_split': legacy_split, 'legacy_split_row': split_row, 'legacy_global_row': global_row, 'legacy_window_id': raw.get('window_id', '')})
                    counts[partition] += 1; observed_cases[case] += 1; patients[partition].add(patient)
                    split_row += 1; global_row += 1; seen += 1
                require(seen == source['num_rows'], 'Metadata/index shard rows differ')
                source['metadata_sha256'] = sha(metadata)
                sources.append(source)
            split_lengths[legacy_split] = split_row
    finally:
        for stream in streams.values():
            stream.close()
    require(global_row == identity_manifest['total_windows_from_legacy_identity_audit'] and len(observed_cases) == identity_manifest['used_cases'], 'Full4m window/case coverage differs')
    for case, assigned in cases.items():
        require(observed_cases[case] == int(assigned['windows']), 'Per-case metadata row count differs from authenticated legacy audit: ' + case)
    for left, right in [('train', 'val'), ('train', 'test'), ('val', 'test')]:
        require(not (patients[left] & patients[right]), 'Actual full metadata has true patient overlap')
    artifacts = {}
    for partition in PARTITIONS:
        require(counts[partition] == identity_manifest['partitions'][partition]['windows_from_legacy_identity_audit'], 'New window count differs from identity-only count')
        require(len(patients[partition]) == identity_manifest['patient_counts'][partition], 'Actual true patient count differs')
        value = np.asarray(indices[partition], dtype=np.int64)
        require(len(value) == counts[partition] and bool(np.all(np.diff(value) > 0)), 'Partition global indices duplicate/out of order')
        np.save(output / (partition + '_indices.npy'), value, allow_pickle=False)
        artifacts[partition + '_indices.npy'] = {'sha256': sha(output / (partition + '_indices.npy')), 'rows': len(value)}
        artifacts[partition + '_metadata.csv.gz'] = {'sha256': sha(output / (partition + '_metadata.csv.gz')), 'rows': len(value)}
    result = {'schema': 'ppgbpbench.VitalDB-patient-grouped-windows.v3', 'status': 'full_metadata_mapped_no_training',
        'identity_manifest_sha256': expected_sha, 'identity_dir': str(identity_dir), 'data_dir': str(data_dir),
        'concatenation_order': PARTITIONS, 'legacy_split_lengths': split_lengths, 'total_windows': global_row,
        'partitions': {p: {'windows': counts[p], 'patients': len(patients[p]), 'cases': sum(1 for row in cases.values() if row['partition'] == p)} for p in PARTITIONS},
        'true_patient_intersections': {'train__val': 0, 'train__test': 0, 'val__test': 0}, 'artifacts': artifacts, 'source_shards': sources,
        'test_subset': {'rule': 'range(0,len(new_test),4) in new partition global-concat row order', 'stride': 4, 'windows': (counts['test'] + 3) // 4, 'patients': len(sampled_patients)},
        'assignment_used_BP_or_PPG': False, 'PPG_or_target_bytes_copied': False, 'labels_opened': False, 'training_executed': False,
        'required_before_training': 'Separate full source-array integrity/finiteness/train-only-label-constant and model preflight receipt.'}
    write(output / 'windows_manifest.json', result)
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--identity-dir', type=Path, required=True)
    p.add_argument('--identity-sha256', required=True)
    p.add_argument('--legacy-data-dir', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    a = p.parse_args()
    r = materialize(a.identity_dir, a.identity_sha256, a.legacy_data_dir, a.output_dir)
    print(json.dumps({'status': r['status'], 'partitions': r['partitions'], 'test_subset': r['test_subset'], 'manifest_sha256': sha(a.output_dir / 'windows_manifest.json')}))
