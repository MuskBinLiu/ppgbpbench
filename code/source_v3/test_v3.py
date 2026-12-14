"""Local identity/index/label guards; tensor integration remains a remote gate."""
from __future__ import annotations
from collections import Counter
import csv
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
import identity as i
import materialize_windows as m
import patient_dataset as d
import preflight as p
import common

HERE = Path(__file__).resolve().parent
REVISION = HERE.parent.parent.parent
REAL_ID = HERE / 'identity_only_001'
if not REAL_ID.exists():REAL_ID = HERE / 'identity'


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True);path.write_text(json.dumps(value), encoding='utf-8')


def csv_write(path, fields, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields);writer.writeheader();writer.writerows(records)


class Fixture:
    def __init__(self, root):
        self.stage, self.data, self.output = root / 'stage', root / 'legacy', root / 'materialized'
        self.identity = self.stage / 'identity';self.identity.mkdir(parents=True)
        mapping = {str(case): str(1 if case <= 3 else case - 2) for case in range(1, 13)}
        assignment = i.partition_patients(mapping.values())
        cases, global_row = [], 0
        self.samples, self.all_targets = [], []
        for split_index, split in enumerate(i.PARTITIONS):
            rows, sample_values, labels = [], [], []
            for case in range(1, 13):
                if (case - 1) % 3 != split_index:continue
                patient, n = mapping[str(case)], 1 + case % 3
                cases.append({'caseid': str(case), 'patient_id': patient, 'partition': assignment[patient], 'legacy_split': split, 'windows': n})
                for window in range(n):
                    rows.append({'subject_id': str(case), 'window_id': window})
                    sample_values.append(np.full((1, 1000), global_row / 17, dtype=np.float32))
                    labels.append([100.123456789 + global_row, 60.87654321 + global_row]);global_row += 1
            split_root = self.data / split;split_root.mkdir(parents=True)
            np.save(split_root / 'ppg.npy', np.asarray(sample_values));np.save(split_root / 'target.npy', np.asarray(labels, dtype=np.float64))
            csv_write(split_root / 'metadata.csv', ['subject_id', 'window_id'], rows)
            csv_write(split_root / 'index.csv', ['ppg_path', 'target_bp_path', 'metadata_path', 'num_rows', 'num_channels', 'window_size'],
                [{'ppg_path': 'ppg.npy', 'target_bp_path': 'target.npy', 'metadata_path': 'metadata.csv', 'num_rows': len(rows), 'num_channels': 1, 'window_size': 1000}])
            self.samples += [{'caseid': row['subject_id'], 'patient_id': mapping[row['subject_id']], 'target': np.asarray(target, dtype=np.float32)} for row, target in zip(rows, labels)]
        csv_write(self.identity / 'cases.csv', ['caseid', 'patient_id', 'partition', 'legacy_split', 'windows'], cases)
        csv_write(self.identity / 'patients.csv', ['patient_id', 'partition'], [{'patient_id': k, 'partition': v} for k, v in assignment.items()])
        parts = {s: {'patients': len({r['patient_id'] for r in cases if r['partition'] == s}), 'windows_from_legacy_identity_audit': sum(r['windows'] for r in cases if r['partition'] == s)} for s in i.PARTITIONS}
        manifest = {'artifacts': {name: {'sha256': i.sha(self.identity / name)} for name in ['cases.csv', 'patients.csv']}, 'used_cases': len(cases), 'used_true_patients': 10,
            'total_windows_from_legacy_identity_audit': global_row, 'partitions': parts, 'patient_counts': {s: parts[s]['patients'] for s in i.PARTITIONS}}
        dump(self.identity / 'identity_manifest.json', manifest)
        self.identity_sha = i.sha(self.identity / 'identity_manifest.json')
        self.assignment = assignment

    def materialize(self):
        return m.materialize(self.identity, self.identity_sha, self.data, self.output)


class IdentityTests(unittest.TestCase):
    @unittest.skipIf(not REAL_ID.exists(), 'Actual participant/case identity manifest excluded; synthetic identity guards still run')
    def test_real3203_patient_assignment_zero_overlap_and_cases_preserved(self):
        manifest, cases = m.verified_cases(REAL_ID, i.sha(REAL_ID / 'identity_manifest.json'))
        self.assertEqual(len(cases), 3318);self.assertEqual(manifest['used_true_patients'], 3203)
        self.assertEqual(manifest['patient_counts'], {'train': 2242, 'val': 320, 'test': 641})
        seen = {}
        for case, row in cases.items():
            self.assertEqual(case, row['caseid'])
            self.assertEqual(seen.setdefault(row['patient_id'], row['partition']), row['partition'])
        self.assertEqual(len(seen), 3203)
        self.assertTrue(all(value == 0 for value in manifest['true_patient_intersections'].values()))
        self.assertTrue(manifest['identity_only']);self.assertFalse(manifest['labels_opened'])

    def test_identity_manifest_from_generated_cases_to_verified_partitions(self):
        # Match the study-sized count checks with invented IDs. Window counts
        # are integers in the audit; no waveforms or BP labels are generated.
        patient_ids = np.arange(800_000_000, 800_003_203)
        base_windows, extra_windows = divmod(4_026_219, 3_318)
        case_counts = {split: {} for split in i.PARTITIONS}
        expected_cases = {}
        for index in range(3_318):
            case = str(900_000_000 + index)
            # The last 115 visits belong to returning patients and are placed
            # in a different legacy split from each patient's first visit.
            patient = str(patient_ids[index % len(patient_ids)])
            legacy_split = i.PARTITIONS[index % 3]
            windows = base_windows + int(index < extra_windows)
            case_counts[legacy_split][case] = windows
            expected_cases[case] = (patient, legacy_split, windows)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            clinical, audit, output = root / 'clinical.csv', root / 'audit.json', root / 'identity'
            clinical_rows = [{'caseid': case, 'subjectid': fields[0]}
                             for case, fields in reversed(expected_cases.items())]
            # An unobserved patient in the clinical table must not enter the split.
            clinical_rows.append({'caseid': '990000000', 'subjectid': '880000000'})
            csv_write(clinical, ['caseid', 'subjectid'], clinical_rows)
            dump(audit, {
                'prepared_subject_id_matches_caseid_for_every_window': True,
                'clinical_csv_sha256': i.sha(clinical),
                'clinical_csv_url': 'synthetic fixture',
                'splits': {split: {'case_to_window_count': counts,
                                   'observed_case_identifiers': len(counts),
                                   'observed_windows': sum(counts.values())}
                           for split, counts in case_counts.items()},
            })

            i.materialize(clinical, audit, output, expected_clinical_sha=i.sha(clinical))
            manifest, cases = m.verified_cases(output, i.sha(output / 'identity_manifest.json'))
            patient_rows = list(m.csv_rows(output / 'patients.csv'))
            # Replay the documented split independently of partition_patients:
            # seed 42 shuffles the unique sorted patients exactly once.
            shuffled = np.random.RandomState(42).permutation(patient_ids)
            groups = np.split(shuffled, [2_242, 2_242 + 320])
            expected_split = {str(patient): split for split, ids in zip(i.PARTITIONS, groups)
                              for patient in ids}
            self.assertEqual(len(patient_rows), len(expected_split))
            self.assertEqual({r['patient_id']: r['partition'] for r in patient_rows}, expected_split)
            self.assertEqual(set(cases), set(expected_cases))
            for case, (patient, legacy_split, windows) in expected_cases.items():
                row = cases[case]
                self.assertEqual((row['patient_id'], row['legacy_split'], int(row['windows']),
                                  row['partition']), (patient, legacy_split, windows, expected_split[patient]))
            self.assertEqual(manifest['patient_counts'], {'train': 2242, 'val': 320, 'test': 641})
            self.assertEqual(manifest['true_patient_intersections'],
                             {'train__val': 0, 'train__test': 0, 'val__test': 0})
            self.assertTrue(manifest['identity_only'])
            self.assertFalse(manifest['labels_opened'])
            self.assertFalse(manifest['waveforms_opened'])

    def test_identity_manifest_rejects_audit_bound_to_different_map(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            clinical, audit, output = root / 'clinical.csv', root / 'audit.json', root / 'identity'
            csv_write(clinical, ['caseid', 'subjectid'], [{'caseid': '90001', 'subjectid': '80001'}])
            dump(audit, {'clinical_csv_sha256': i.sha(clinical)})
            # Default study settings must reject a synthetic map, even if the
            # audit that accompanies it has the right digest for those bytes.
            with self.assertRaisesRegex(ValueError, 'Official clinical CSV differs'):
                i.materialize(clinical, audit, output)
            csv_write(clinical, ['caseid', 'subjectid'], [{'caseid': '90001', 'subjectid': '80002'}])
            with self.assertRaisesRegex(ValueError, 'audit refers to another clinical map'):
                i.materialize(clinical, audit, output, expected_clinical_sha=i.sha(clinical))
            self.assertFalse(output.exists())

    def test_permutation_independent_of_input_order_case_multiplicity_and_labels(self):
        patients = [str(n) for n in range(1, 101)]
        self.assertEqual(i.partition_patients(patients), i.partition_patients(list(reversed(patients)) + patients * 3))
        a = i.partition_patients(patients)
        self.assertEqual(Counter(a.values()), {'train': 70, 'val': 10, 'test': 20})
        with self.assertRaises(ValueError):i.partition_patients(patients, seed=43)

    def test_duplicate_or_missing_clinical_case_identity_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'clinical.csv'
            csv_write(path, ['caseid', 'subjectid'], [{'caseid': '1', 'subjectid': '4'}, {'caseid': '1', 'subjectid': '4'}])
            with self.assertRaisesRegex(ValueError, 'Duplicate'):i.clinical_mapping(path)
            csv_write(path, ['caseid', 'subjectid'], [{'caseid': '1', 'subjectid': ''}])
            with self.assertRaises(ValueError):i.clinical_mapping(path)

    def test_training_gate_requires_actual_wrapper_registry_and_collate_receipt(self):
        with tempfile.TemporaryDirectory() as tmp:
            stage = Path(tmp);materialized = stage / 'materialized';materialized.mkdir();dump(materialized / 'windows_manifest.json', {})
            dump(stage / 'queue.json', {})
            queue = {'package_manifest_sha256': 'package', 'identity_manifest_sha256': 'identity', 'materialized_dir': str(materialized)}
            receipt = {'status': 'passed', 'queue_sha256': i.sha(stage / 'queue.json'), 'package_manifest_sha256': 'package', 'identity_manifest_sha256': 'identity',
                'windows_manifest_sha256': i.sha(materialized / 'windows_manifest.json'), 'runtime': {'executable': sys.executable, 'python': sys.version, 'packages': {}},
                'true_patient_intersections': {'train__val': 0, 'train__test': 0, 'val__test': 0}, 'model_checks': [1, 2, 3, 4], 'source_files': [], 'materialized_files': []}
            dump(stage / 'preflight.json', receipt)
            with patch.object(common, 'packages', return_value={}):
                with self.assertRaisesRegex(ValueError, 'integration gate missing'):common.checked_preflight(stage, queue)
                receipt['dataset_wrapper_checks'] = [{'exact_original_tensors': True, 'real_Torch_DataLoader_collate_passed': True, 'actual_registry_build_passed': True, 'frozen_training_import_binds_new_registry': True} for _ in range(3)]
                dump(stage / 'preflight.json', receipt);common.checked_preflight(stage, queue)
                receipt['dataset_wrapper_checks'][0]['actual_registry_build_passed'] = False;dump(stage / 'preflight.json', receipt)
                with self.assertRaisesRegex(ValueError, 'integration gate missing'):common.checked_preflight(stage, queue)


class WindowTests(unittest.TestCase):
    def test_full_mapping_never_opens_target_or_PPG_and_derived_stride_counts(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Fixture(Path(tmp))
            # Missing arrays cannot affect identity mapping; only metadata opens.
            for path in f.data.rglob('*.npy'):path.unlink()
            result = f.materialize()
            self.assertFalse(result['labels_opened']);self.assertFalse(result['PPG_or_target_bytes_copied'])
            self.assertEqual(result['test_subset']['windows'], len(range(0, result['partitions']['test']['windows'], 4)))
            self.assertNotEqual(result['test_subset']['windows'], 193531)
            all_indices = np.concatenate([np.load(f.output / (s + '_indices.npy')) for s in i.PARTITIONS])
            self.assertEqual(sorted(all_indices.tolist()), list(range(result['total_windows'])))
            self.assertEqual(len(all_indices), len(set(all_indices.tolist())))

    def test_independent_full_label_scan_train_constant_uses_new_train_only_float32(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Fixture(Path(tmp));manifest = f.materialize()
            result = p.scan(f.stage, {'materialized_dir': str(f.output), 'identity_manifest_sha256': f.identity_sha})
            expected = np.asarray([r['target'] for r in f.samples if f.assignment[r['patient_id']] == 'train'], dtype=np.float32).astype(np.float64)
            self.assertTrue(np.array_equal(np.asarray(result['train_constant']['SBP_DBP_mean_mmHg']), expected.mean(axis=0)))
            self.assertEqual(result['train_constant']['windows'], len(expected))
            self.assertEqual(result['test_subset']['windows'], manifest['test_subset']['windows'])
            self.assertTrue(all(n == 0 for n in result['true_patient_intersections'].values()))

    def test_rehashed_subset_leakage_rejected_by_independent_row_scan(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Fixture(Path(tmp));manifest = f.materialize();path = f.output / 'train_indices.npy';values = np.load(path);values[0] = values[0] + 1;np.save(path, values)
            manifest['artifacts']['train_indices.npy']['sha256'] = i.sha(path);dump(f.output / 'windows_manifest.json', manifest)
            with self.assertRaisesRegex(ValueError, 'subset identity mismatch'):p.scan(f.stage, {'materialized_dir': str(f.output), 'identity_manifest_sha256': f.identity_sha})

    def test_cross_partition_patient_and_changed_identity_artifact_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Fixture(Path(tmp));path = f.identity / 'cases.csv';rows = list(m.csv_rows(path));same = [r for r in rows if r['patient_id'] == '1'];self.assertEqual(len(same), 3)
            same[0]['partition'] = next(s for s in i.PARTITIONS if s != same[1]['partition'])
            csv_write(path, ['caseid', 'patient_id', 'partition', 'legacy_split', 'windows'], rows)
            # Changing a case row first fails the file-integrity check. Even
            # if the file and manifest hashes are updated, the split must fail.
            with self.assertRaisesRegex(ValueError, 'assignment artifact changed'):
                m.verified_cases(f.identity, f.identity_sha)
            manifest = i.read(f.identity / 'identity_manifest.json');manifest['artifacts']['cases.csv']['sha256'] = i.sha(path);dump(f.identity / 'identity_manifest.json', manifest)
            with self.assertRaisesRegex(ValueError, 'identity manifest changed'):
                m.verified_cases(f.identity, f.identity_sha)
            with self.assertRaisesRegex(ValueError, 'Patient split leakage'):m.verified_cases(f.identity, i.sha(f.identity / 'identity_manifest.json'))

    def test_concat_subset_overlay_preserves_exact_reader_values_and_true_patient_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Fixture(Path(tmp));f.materialize();readers = []
            class OriginalReader:
                def __init__(self, config):
                    split = config['split'];root = Path(config['data_dir']) / split
                    x, y = np.load(root / 'ppg.npy'), np.load(root / 'target.npy').astype(np.float32)
                    self.samples = [SimpleNamespace(ppg=a, target_bp=b, metadata=row) for a, b, row in zip(x, y, m.csv_rows(root / 'metadata.csv'))];readers.append(self)
                def __len__(self):return len(self.samples)
                def __getitem__(self, index):return self.samples[index]
            class Concat:
                def __init__(self, datasets):self.datasets = datasets
                def __len__(self):return sum(map(len, self.datasets))
                def __getitem__(self, index):
                    for ds in self.datasets:
                        if index < len(ds):return ds[index]
                        index -= len(ds)
                    raise IndexError(index)
            class Subset:
                def __init__(self, dataset, indices):self.dataset, self.indices = dataset, indices
                def __len__(self):return len(self.indices)
                def __getitem__(self, index):return self.dataset[int(self.indices[index])]
            data_module = ModuleType('torch.utils.data');data_module.ConcatDataset = Concat;data_module.Subset = Subset
            source_module = ModuleType('data.sharded_dataset');source_module.ShardedPPG2BPDataset = OriginalReader
            with patch.dict(sys.modules, {'torch': ModuleType('torch'), 'torch.utils': ModuleType('torch.utils'), 'torch.utils.data': data_module, 'data': ModuleType('data'), 'data.sharded_dataset': source_module}):
                ds = d.PatientGroupedDataset({'materialized_dir': str(f.output), 'legacy_data_dir': str(f.data), 'split': 'train', 'identity_manifest_sha256': f.identity_sha})
                for index in range(len(ds)):
                    sample = ds[index];original = ds.concat[int(ds.indices[index])]
                    self.assertIs(sample.ppg, original.ppg);self.assertIs(sample.target_bp, original.target_bp)
                    self.assertEqual(sample.metadata['caseid'], original.metadata['subject_id'])
                    self.assertEqual(sample.metadata['subject_id'], sample.metadata['patient_id'])
                    self.assertEqual(f.assignment[sample.metadata['patient_id']], 'train')
                ds.indices._mmap.close()


if __name__ == '__main__':unittest.main()
