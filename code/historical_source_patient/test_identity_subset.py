"""Synthetic identities only; no scientific scores or model predictions."""
import csv
from pathlib import Path
import tempfile
import unittest

from prepare_identity_subset import clinical_mapping, eligible_patients, identity_record, numeric_id, record_bytes


class IdentitySubsetTests(unittest.TestCase):
    def test_patient_union_excludes_both_development_splits(self):
        self.assertEqual(eligible_patients({'1', '2'}, {'2', '3'}, {'2', '3', '4', '5'}), {'4', '5'})

    def test_all_cases_of_unseen_patient_remain(self):
        mapping = {'10': '100', '20': '200', '21': '200', '30': '300'}
        unseen = eligible_patients({'100'}, {'300'}, set(mapping.values()))
        self.assertEqual({c for c, p in mapping.items() if p in unseen}, {'20', '21'})

    def test_numeric_identity_normalization_and_rejections(self):
        self.assertEqual(numeric_id('001.00'), '1')
        for bad in ('1.2', 'nan', '', '-2', '0', '1e2'):
            with self.assertRaises(ValueError):
                numeric_id(bad)

    def test_official_case_mapping_must_be_one_to_one(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'synthetic_identity.csv'
            p.write_text('caseid,subjectid\n1,10\n1,10\n', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'Duplicate'):
                clinical_mapping(p)

    def test_wrong_source_case_or_split_rejected(self):
        row = {'subject_id': '10', 'split': 'test', 'source_path': '/data/caseid_11.pkl', 'row_position': '2', 'window_id': '2'}
        with self.assertRaisesRegex(ValueError, 'caseid'):
            identity_record(row, 0, 'test', {'10': '1'})
        row['source_path'] = '/data/caseid_10.pkl'
        row['split'] = 'train'
        with self.assertRaisesRegex(ValueError, 'split'):
            identity_record(row, 0, 'test', {'10': '1'})

    def test_identity_hash_does_not_depend_on_bp_or_scores(self):
        row = {'subject_id': '10', 'split': 'test', 'source_path': '/data/caseid_10.pkl', 'row_position': '2', 'window_id': '2', 'sbp': 'SECRET_LABEL', 'pred_sbp': 'SECRET_SCORE'}
        record = identity_record(row, 4, 'test', {'10': '1'})
        raw = record_bytes(record)
        self.assertNotIn(b'SECRET', raw)
        self.assertEqual(list(record), ['source_index', 'case_id', 'patient_id', 'window_id', 'source_path', 'row_position'])


if __name__ == '__main__':
    unittest.main()
