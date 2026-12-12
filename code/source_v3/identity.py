"""Identity-only VitalDB case-to-patient partition; never reads BP or PPG."""
from __future__ import annotations
import argparse
import csv
import datetime as dt
import hashlib
import json
from pathlib import Path
import numpy as np

CLINICAL_SHA = '7d6edb471e5eee3fde75e417084240c97bdbf6eff41cbd61e5dace44f1585ecf'
PARTITIONS = ['train', 'val', 'test']


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, value):
    with Path(path).open('x', encoding='utf-8') as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write('\n')


def integer_identity(value):
    raw = str(value).strip()
    require(raw and raw.isdigit() and int(raw) > 0, 'Missing/noncanonical positive integer identity: ' + raw)
    return str(int(raw))


def clinical_mapping(path, expected_sha=None):
    # A caseid identifies one operation. More than one caseid may map to the
    # same clinical subjectid when the patient returns for another operation.
    if expected_sha is not None:
        require(sha(path) == expected_sha, 'Official clinical CSV differs')
    result = {}
    with Path(path).open(newline='', encoding='utf-8-sig') as handle:
        reader = csv.DictReader(handle)
        require({'caseid', 'subjectid'} <= set(reader.fieldnames or []), 'Clinical caseid/subjectid fields missing')
        for row in reader:
            case, patient = integer_identity(row['caseid']), integer_identity(row['subjectid'])
            require(case not in result, 'Duplicate clinical caseid: ' + case)
            result[case] = patient
    require(result, 'Empty clinical mapping')
    return result


def partition_patients(patients, seed=42):
    require(seed == 42, 'Patient split seed is fixed independently at42')
    ordered = sorted({integer_identity(p) for p in patients}, key=int)
    require(len(ordered) >= 10, 'Need at least10 distinct patients')
    # Legacy RandomState MT19937 permutation is explicitly registered, rather
    # than depending on Python set order or optimization/construction seeds.
    order = np.random.RandomState(seed).permutation(len(ordered)).tolist()
    shuffled = [ordered[index] for index in order]
    n_train, n_val = 7 * len(ordered) // 10, len(ordered) // 10
    groups = {'train': shuffled[:n_train], 'val': shuffled[n_train:n_train + n_val], 'test': shuffled[n_train + n_val:]}
    assignment = {patient: split for split in PARTITIONS for patient in groups[split]}
    require(len(assignment) == len(ordered), 'Patient assignment incomplete/duplicated')
    return assignment


def identity_rows(clinical, audit):
    # In these historical window files, "subject_id" actually held a caseid.
    # Recover the clinical patient for every used case before splitting.
    require(audit['prepared_subject_id_matches_caseid_for_every_window'] is True, 'Legacy case identity not authenticated')
    result, used = [], set()
    for split in PARTITIONS:
        record = audit['splits'][split]
        counts = record['case_to_window_count']
        require(len(counts) == record['observed_case_identifiers'] and sum(counts.values()) == record['observed_windows'], 'Legacy audit case/window counts inconsistent')
        for case, count in counts.items():
            case = integer_identity(case)
            require(case not in used and case in clinical and type(count) is int and count > 0, 'Missing/duplicated case or invalid count')
            used.add(case)
            result.append({'caseid': case, 'patient_id': clinical[case], 'legacy_split': split, 'windows': count})
    require(len(result) == 3318 and sum(row['windows'] for row in result) == 4026219, 'Expected exact3318 used cases /4026219 windows')
    return sorted(result, key=lambda row: int(row['caseid']))


def materialize(clinical_path, audit_path, output, expected_clinical_sha=CLINICAL_SHA):
    clinical_path, audit_path, output = Path(clinical_path), Path(audit_path), Path(output)
    require(not output.exists(), 'Keep earlier identity materializations immutable')
    clinical, audit = clinical_mapping(clinical_path, expected_clinical_sha), read(audit_path)
    require(audit['clinical_csv_sha256'] == sha(clinical_path), 'Legacy audit refers to another clinical map')
    cases = identity_rows(clinical, audit)
    # Assign patients once and look up that assignment for each of their cases.
    # A patient with more windows or more operations gets one place in the draw.
    assignment = partition_patients([r['patient_id'] for r in cases])
    require(len(assignment) == 3203, 'Used cohort must contain3203 true clinical patients')
    summary = {}
    output.mkdir(parents=True)
    with (output / 'cases.csv').open('x', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=['caseid', 'patient_id', 'partition', 'legacy_split', 'windows'])
        writer.writeheader()
        for row in cases:
            writer.writerow(dict(row, partition=assignment[row['patient_id']]))
    with (output / 'patients.csv').open('x', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=['patient_id', 'partition'])
        writer.writeheader()
        for patient in sorted(assignment, key=int):
            writer.writerow({'patient_id': patient, 'partition': assignment[patient]})
    patient_sets = {}
    for split in PARTITIONS:
        selected = [row for row in cases if assignment[row['patient_id']] == split]
        patient_sets[split] = {row['patient_id'] for row in selected}
        summary[split] = {'patients': len(patient_sets[split]), 'cases': len(selected), 'windows_from_legacy_identity_audit': sum(r['windows'] for r in selected),
                          'patient_ids_sha256': hashlib.sha256('\n'.join(sorted(patient_sets[split], key=int)).encode()).hexdigest()}
    intersections = {left + '__' + right: len(patient_sets[left] & patient_sets[right]) for left, right in [('train', 'val'), ('train', 'test'), ('val', 'test')]}
    require(not any(intersections.values()), 'True patient overlap')
    manifest = {'schema': 'ppgbpbench.VitalDB-patient-grouped-identity.v3', 'created_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
        'clinical_csv_sha256': sha(clinical_path), 'clinical_primary_url': audit['clinical_csv_url'], 'legacy_case_identity_audit_sha256': sha(audit_path),
        'identity_semantics': {'legacy_subject_id': 'VitalDB caseid (operation/case)', 'patient_id': 'Official clinical_data.subjectid (true patient)', 'caseid_preserved': True},
        'split_seed': 42, 'assignment_rule': 'Numeric-sort unique clinical subjectid; numpy.random.RandomState(42).permutation; floor(7*N/10)train, floor(N/10)val, remainder test.',
        'rng_algorithm': 'NumPy legacy RandomState MT19937; split seed42 independent of optimization seeds42/43/44.',
        'patient_counts': {p: summary[p]['patients'] for p in PARTITIONS}, 'used_cases': 3318, 'used_true_patients': 3203, 'total_windows_from_legacy_identity_audit': 4026219,
        'partitions': summary, 'true_patient_intersections': intersections,
        'artifacts': {name: {'sha256': sha(output / name)} for name in ['cases.csv', 'patients.csv']},
        'assignment_inputs': ['clinical caseid-to-subjectid mapping', '3318 used case identities only'],
        'not_assignment_inputs': ['BP labels', 'PPG', 'model predictions', 'test outcomes', 'window counts or BP distribution balancing'],
        'identity_only': True, 'waveforms_opened': False, 'labels_opened': False, 'training_executed': False,
        'remaining_required': ['Scan all legacy metadata rows and bind each indexed window to this frozen case/patient partition.', 'Audit unchanged PPG/target source files and train-only constant in independent preflight.', 'Determine actual new test stride4 rows/patients; old193531/665 is not a target.']}
    write(output / 'identity_manifest.json', manifest)
    return manifest


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--clinical-csv', type=Path, required=True)
    p.add_argument('--legacy-audit', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    a = p.parse_args()
    print(json.dumps(materialize(a.clinical_csv, a.legacy_audit, a.output_dir)))
