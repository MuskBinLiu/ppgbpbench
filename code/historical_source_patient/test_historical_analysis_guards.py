"""Synthetic IO guard tests; never open real model score data."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import analyze_historical_source_patient as analysis
from prepare_identity_subset import sha


class HistoricalGuardTests(unittest.TestCase):
    def fixture(self, d):
        root = Path(d)
        artifact = root / 'test_unseen_stride4_identity.csv.gz'
        artifact.write_bytes(b'synthetic_guard_fixture_no_scientific_data')
        binding = {'rows': 1, 'identity_sha256': 'b' * 64, 'file_sha256': sha(artifact)}
        candidate = root / 'candidate.json'
        candidate.write_text(json.dumps({'artifacts': {artifact.name: binding}}), encoding='utf-8')
        freeze = root / 'freeze.json'
        value = {'schema': 'ppgbpbench.historical-source-identity-freeze.v1', 'status': 'root_frozen_identity_based_sensitivity_before_recomputation',
                 'candidate_receipt_sha256': sha(candidate), 'artifact_bindings': {artifact.name: binding}, 'model_score_recomputation_authorized': True}
        freeze.write_text(json.dumps(value), encoding='utf-8')
        return candidate, freeze, artifact, value

    def test_stale_freeze_refuses_before_any_score_file_read(self):
        with tempfile.TemporaryDirectory() as d:
            candidate, freeze, _, _ = self.fixture(d)
            with mock.patch.object(analysis, 'rows', side_effect=AssertionError('Score reader must remain unreachable')):
                with self.assertRaisesRegex(ValueError, 'Root freeze SHA'):
                    analysis.main(SimpleNamespace(freeze_json=str(freeze), identity_candidate_json=str(candidate)))

    def test_exact_synthetic_gate_accepts_then_rejects_artifact_mutation(self):
        with tempfile.TemporaryDirectory() as d:
            candidate, freeze, artifact, _ = self.fixture(d)
            with mock.patch.object(analysis, 'ROOT_FREEZE_SHA', sha(freeze)), mock.patch.object(analysis, 'CANDIDATE_SHA', sha(candidate)):
                analysis.bind_gate(freeze, candidate)
                artifact.write_bytes(b'changed_synthetic_guard_fixture')
                with self.assertRaisesRegex(ValueError, 'artifact SHA'):
                    analysis.bind_gate(freeze, candidate)

    def test_disabled_authorization_refuses_even_with_exact_file_sha(self):
        with tempfile.TemporaryDirectory() as d:
            candidate, freeze, _, value = self.fixture(d)
            value['model_score_recomputation_authorized'] = False
            freeze.write_text(json.dumps(value), encoding='utf-8')
            with mock.patch.object(analysis, 'ROOT_FREEZE_SHA', sha(freeze)), mock.patch.object(analysis, 'CANDIDATE_SHA', sha(candidate)):
                with self.assertRaisesRegex(ValueError, 'score access denied'):
                    analysis.bind_gate(freeze, candidate)

    def test_changed_candidate_refuses_before_model_access(self):
        with tempfile.TemporaryDirectory() as d:
            candidate, freeze, _, _ = self.fixture(d)
            expected = sha(candidate)
            candidate.write_text('{}', encoding='utf-8')
            with mock.patch.object(analysis, 'ROOT_FREEZE_SHA', sha(freeze)), mock.patch.object(analysis, 'CANDIDATE_SHA', expected):
                with self.assertRaisesRegex(ValueError, 'candidate SHA'):
                    analysis.bind_gate(freeze, candidate)


if __name__ == '__main__':
    unittest.main()
