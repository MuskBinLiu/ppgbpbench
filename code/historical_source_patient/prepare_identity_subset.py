"""Identity-only reconstruction. Does not read model predictions or BP labels."""
from __future__ import annotations
import argparse
import collections
import csv
import datetime as dt
import gzip
import hashlib
import io
import json
from pathlib import Path
import re
import shutil
import sys
import uuid

sys.dont_write_bytecode = True
CLINICAL_SHA = '7d6edb471e5eee3fde75e417084240c97bdbf6eff41cbd61e5dace44f1585ecf'
MANIFEST_SHA = {
    'train': 'b4d399b4275739c8373d8456e025a3bb83400085111004636cf57345db256cbe',
    'val': '012f28dbae4dd40c33bce2fe171ed48e1d6b5f3f66c95d607a0d4055c8d03fc3',
    'test': '416d387c66e9eed5145e770bc75ce0d67585ba4dab72abfae681c492880d28d0'}
EXPECTED = {'train': (2853450, 2321, 2256), 'val': (398648, 332, 332), 'test': (774121, 665, 659)}
ANCHOR_SHA = '7807173f4337cca6d384175720e53a1328df764d33db84c9238346a4df9b7c28'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def numeric_id(value):
    value = str(value).strip()
    require(re.fullmatch(r'[0-9]+(?:\.0+)?', value) is not None, 'Malformed positive integer identity')
    result = int(value.split('.')[0])
    require(result > 0, 'Nonpositive case/patient identifier')
    return str(result)


def clinical_mapping(path):
    result = {}
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        require({'caseid', 'subjectid'} <= set(reader.fieldnames), 'Clinical identity columns missing')
        for row in reader:
            case, patient = numeric_id(row['caseid']), numeric_id(row['subjectid'])
            require(case not in result, 'Duplicate clinical case identifier')
            result[case] = patient
    return result


def eligible_patients(train, val, test):
    return set(test) - (set(train) | set(val))


def identity_record(row, index, split, mapping):
    case = numeric_id(row['subject_id'])
    require(case in mapping, 'Manifest case absent from official clinical mapping')
    require(row['split'] == split, 'Unexpected manifest split')
    source = row['source_path'].replace('\\', '/')
    match = re.search(r'(?:^|/)caseid_([0-9]+)\.pkl$', source)
    require(match is not None and numeric_id(match.group(1)) == case, 'subject_id does not match source caseid')
    position = int(row['row_position'])
    window = row['window_id']
    require(position >= 0 and str(window).strip() != '', 'Missing or malformed window identity')
    return {'source_index': index, 'case_id': case, 'patient_id': mapping[case],
            'window_id': window, 'source_path': source, 'row_position': position}


def record_bytes(record):
    return (json.dumps([record[k] for k in ('source_index', 'case_id', 'patient_id', 'window_id', 'source_path', 'row_position')],
                       separators=(',', ':'), ensure_ascii=False) + '\n').encode('utf-8')


class CompressedCSV:
    def __init__(self, path, columns):
        self.raw = Path(path).open('wb')
        self.gz = gzip.GzipFile(filename='', mode='wb', fileobj=self.raw, mtime=0)
        self.text = io.TextIOWrapper(self.gz, encoding='utf-8', newline='')
        self.writer = csv.DictWriter(self.text, fieldnames=columns, lineterminator='\n')
        self.writer.writeheader()

    def close(self):
        self.text.close()
        self.raw.close()


def prepare(args):
    root = Path(args.revision_root).resolve()
    evidence = root / 'evidence'
    clinical = evidence / 'vitaldb_clinical_data_primary_1.0.0.csv'
    original_audit = evidence / 'vitaldb_case_patient_identity_audit_001.json'
    manifests = Path(args.manifest_dir).resolve()
    anchor = Path(args.anchor_exporter).resolve()
    destination = Path(args.output_dir).resolve()
    require(not destination.exists(), 'Output must be new; never overwrite identity receipts')
    require(sha(clinical) == CLINICAL_SHA, 'Official clinical CSV SHA mismatch')
    require(sha(anchor) == ANCHOR_SHA, 'Historical stride exporter SHA mismatch')
    anchor_text = anchor.read_text('utf-8-sig')
    require('stride' in anchor_text and 'arange' in anchor_text, 'Archived stride evidence missing')
    audit = json.loads(original_audit.read_text('utf-8'))
    require(audit['clinical_csv_sha256'] == CLINICAL_SHA, 'Original audit clinical SHA differs')
    mapping = clinical_mapping(clinical)
    require(len(mapping) == 6388 and len(set(mapping.values())) == 6090, 'Official case/patient counts differ')
    staging = destination.with_name(destination.name + '.staging_' + uuid.uuid4().hex[:10])
    staging.mkdir(parents=True)
    counts, patients, case_sets = {}, {}, {}
    output_columns = ['source_index', 'case_id', 'patient_id', 'window_id', 'source_path', 'row_position', 'strict_unseen_patient']
    files = {name: CompressedCSV(staging / name, output_columns) for name in
             ('test_all_window_identity.csv.gz', 'test_legacy_stride4_identity.csv.gz', 'test_unseen_all_window_identity.csv.gz', 'test_unseen_stride4_identity.csv.gz')}
    key_hashes = {name: hashlib.sha256() for name in files}
    key_counts = collections.Counter()
    selected_per_case = collections.Counter()
    test_case_seen = collections.Counter()
    try:
        for split in ('train', 'val', 'test'):
            path = manifests / (split + '.csv')
            require(sha(path) == MANIFEST_SHA[split] == audit['splits'][split]['manifest_sha256'], 'Original manifest SHA mismatch: ' + split)
            count = collections.Counter()
            observed_patients = set()
            keys = set()
            with path.open(encoding='utf-8-sig', newline='') as f:
                reader = csv.DictReader(f)
                for index, row in enumerate(reader):
                    record = identity_record(row, index, split, mapping)
                    case, patient = record['case_id'], record['patient_id']
                    count[case] += 1
                    observed_patients.add(patient)
                    if split != 'test':
                        continue
                    key = (case, record['window_id'])
                    require(key not in keys, 'Duplicate test case/window identity')
                    keys.add(key)
                    unseen = patient not in patients['train'] | patients['val']
                    record['strict_unseen_patient'] = int(unseen)
                    test_case_seen[case] += 1
                    names = ['test_all_window_identity.csv.gz']
                    if unseen:
                        names.append('test_unseen_all_window_identity.csv.gz')
                    if index % 4 == 0:
                        names.append('test_legacy_stride4_identity.csv.gz')
                        selected_per_case[case] += 1
                        if unseen:
                            names.append('test_unseen_stride4_identity.csv.gz')
                    for name in names:
                        files[name].writer.writerow(record)
                        key_hashes[name].update(record_bytes(record))
                        key_counts[name] += 1
            actual = (sum(count.values()), len(count), len(observed_patients))
            require(actual == EXPECTED[split], 'Independent split counts differ: ' + split)
            old = audit['splits'][split]
            require(dict(count) == old['case_to_window_count'], 'Original per-case count audit does not reproduce')
            require(observed_patients == {numeric_id(x) for x in old['patient_ids']}, 'Original patient membership does not reproduce')
            counts[split], patients[split], case_sets[split] = count, observed_patients, set(count)
    finally:
        for stream in files.values():
            stream.close()
    require(not (case_sets['train'] & case_sets['val'] or case_sets['train'] & case_sets['test'] or case_sets['val'] & case_sets['test']), 'Original case splits unexpectedly overlap')
    overlap = {}
    for first, second in (('train', 'val'), ('train', 'test'), ('val', 'test')):
        shared = patients[first] & patients[second]
        value = {'overlapping_actual_patients': len(shared)}
        for prefix, split in (('first', first), ('second', second)):
            selected_cases = {c for c in case_sets[split] if mapping[c] in shared}
            value[prefix + '_cases_in_overlap'] = len(selected_cases)
            value[prefix + '_windows_in_overlap'] = sum(counts[split][c] for c in selected_cases)
        require(value == audit['actual_patient_overlap'][first + '__' + second], 'Overlap audit does not reproduce')
        overlap[first + '__' + second] = value
    unseen = eligible_patients(patients['train'], patients['val'], patients['test'])
    subset_cases = {case for case in case_sets['test'] if mapping[case] in unseen}
    excluded_cases = case_sets['test'] - subset_cases
    require(key_counts['test_legacy_stride4_identity.csv.gz'] == 193531 and len(selected_per_case) == 665, 'Historical stride-4 anchor coverage differs')
    case_rows = []
    for case in sorted(set().union(*case_sets.values()), key=int):
        case_rows.append({'case_id': case, 'patient_id': mapping[case], 'split': next(s for s in counts if case in counts[s]),
                         'manifest_windows': sum(counts[s][case] for s in counts),
                         'test_stride4_windows': selected_per_case[case],
                         'strict_unseen_test_patient': int(case in subset_cases)})
    with (staging / 'case_patient_split_identity.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(case_rows[0]), lineterminator='\n')
        writer.writeheader(); writer.writerows(case_rows)
    patient_sets = {'train': sorted(patients['train'], key=int), 'val': sorted(patients['val'], key=int), 'test': sorted(patients['test'], key=int),
                    'strict_unseen_test': sorted(unseen, key=int), 'excluded_test': sorted(patients['test'] - unseen, key=int),
                    'triple_overlap': sorted(patients['train'] & patients['val'] & patients['test'], key=int)}
    (staging / 'patient_membership.json').write_text(json.dumps(patient_sets, indent=2) + '\n', encoding='utf-8')
    receipt = {
        'schema': 'ppgbpbench.historical-source-patient-identity-candidate.v1',
        'status': 'candidate_identity_only_pending_root_freeze', 'created_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
        'model_score_analysis_permitted': False, 'model_predictions_or_scores_opened': False, 'bp_labels_used': False,
        'official_patient_column': 'clinical_data.subjectid', 'prepared_subject_id_meaning': 'clinical_data.caseid',
        'case_patient_mapping_rule': 'Exact normalized positive-integer join: manifest.subject_id -> clinical.caseid -> clinical.subjectid.',
        'subset_rule': 'All test cases belonging to patients absent from the union of train and validation patients; retain every test window/case for each eligible patient. Identity only, with no scores, labels, demographics, or outcome thresholds.',
        'historical_window_rule': 'Preserve original global test-manifest row indices 0,4,8,... (archived exporter stride=4); patient exclusion is applied after this fixed historical selection. Full-manifest identities are also retained.',
        'inputs': [{'path': str(p), 'sha256': sha(p)} for p in [clinical, original_audit, anchor, Path(__file__)] + [manifests / (s + '.csv') for s in ('train', 'val', 'test')]],
        'split_counts': {s: {'windows': sum(counts[s].values()), 'cases': len(counts[s]), 'patients': len(patients[s])} for s in counts},
        'overlap_reproduced': overlap, 'original_identity_audit_independently_reproduced': True,
        'test_cohorts': {
            'full_legacy_test': {'cases': len(case_sets['test']), 'patients': len(patients['test']), 'manifest_windows': sum(counts['test'].values()), 'historical_stride4_windows': sum(selected_per_case.values())},
            'strict_unseen_test': {'cases': len(subset_cases), 'patients': len(unseen), 'manifest_windows': sum(counts['test'][c] for c in subset_cases), 'historical_stride4_windows': sum(selected_per_case[c] for c in subset_cases)},
            'excluded_test': {'cases': len(excluded_cases), 'patients': len(patients['test'] - unseen), 'manifest_windows': sum(counts['test'][c] for c in excluded_cases), 'historical_stride4_windows': sum(selected_per_case[c] for c in excluded_cases)}},
        'triple_overlap_patients': len(patient_sets['triple_overlap']),
        'key_hash_definition': 'SHA256 over UTF-8 JSON compact arrays [source_index,case_id,patient_id,window_id,source_path,row_position], one newline per row in original test order; identities only, not targets.',
        'artifacts': {name: {'rows': key_counts[name], 'identity_sha256': key_hashes[name].hexdigest(), 'file_sha256': sha(staging / name)} for name in files},
        'other_artifacts': {name: sha(staging / name) for name in ('case_patient_split_identity.csv', 'patient_membership.json')},
        'limits': ['No model score/statistic has been calculated.', 'These historical training/validation/test splits are disjoint by case, not by true patient.', 'Removing previously seen test patients repairs the evaluation subset only; it does not certify historical checkpoint selection or the original training split as patient-disjoint.', 'Legacy case-equal point estimates must remain separate from true-patient-equal point estimates; uncertainty must resample true patient clusters.', 'The historical global stride does not establish full-waveform or preprocessing authenticity.'],
        'next_gate': 'Root must review and explicitly freeze this receipt SHA and subset identity SHA before any 25-model score data are opened for new analysis.'}
    (staging / 'identity_candidate.json').write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    staging.rename(destination)
    print(json.dumps({'receipt': str(destination / 'identity_candidate.json'), 'receipt_sha256': sha(destination / 'identity_candidate.json'), 'cohorts': receipt['test_cohorts'], 'triple_overlap_patients': receipt['triple_overlap_patients'], 'score_analysis_permitted': False}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--revision-root', required=True)
    parser.add_argument('--manifest-dir', required=True)
    parser.add_argument('--anchor-exporter', required=True)
    parser.add_argument('--output-dir', required=True)
    prepare(parser.parse_args())
