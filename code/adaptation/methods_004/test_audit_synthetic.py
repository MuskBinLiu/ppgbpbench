"""Local synthetic end-to-end audit checks; never operate on production data.

Fixture-only constants are patched in memory so production version gates remain
strict. These tests exercise the auditor, not a trained neural-network result.
"""
from __future__ import annotations
import copy
import csv
import gzip
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import audit_adaptation as auditor
import config_tools
import campaign_scope
from campaign_scope import expected_fit_seed, register

HERE = Path(__file__).resolve().parent
UTILS = HERE.parent / 'utils' if (HERE.parent / 'utils/protocol_io.py').is_file() else HERE.parent
sys.path.insert(0, str(UTILS))
from protocol_io import file_sha256, keys_sha256


def dump(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')


def write_csv(path, rows):
    opener = gzip.open if str(path).endswith('.gz') else open
    with opener(path, 'wt', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class AuditTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        root = Path(self.temporary.name)
        self.manifest, self.output = root / 'manifest', root / 'run'
        self.manifest.mkdir()
        self.output.mkdir()
        dump(self.manifest / 'manifest_metadata.json', {'development_selection': {'selected_subjects': ['D1']}, 'evaluation_subjects': ['E1']})
        digest = file_sha256(self.manifest / 'manifest_metadata.json')
        scope_fixture = {'development_subjects': ['D1']}
        scope_fixture['development_subjects'] = ['D1']
        self.patches = [patch.object(config_tools, 'MANIFEST_SHA', digest), patch.object(auditor, 'MANIFEST_SHA', digest),
                        patch.object(campaign_scope, 'registry', return_value=scope_fixture)]
        for value in self.patches:
            value.start()
        base = {'model': {'name': 'resnet1d', 'params': copy.deepcopy(config_tools.MODEL_PARAMS)},
                'training': {'batch_size': 32, 'weight_decay': 0.0},
                'early_stopping': {'val_ratio': .15, 'patience': 20, 'min_delta': .005, 'min_epochs': 15}}
        ft = config_tools.generate_grid(base, 'calibration', 'ft')[0]
        config = next(row for row in config_tools.generate_grid(base, 'calibration', 'methods', ft) if row['method'] == 'head_only')
        config = register(config)
        self.k1_seed = expected_fit_seed(42, 'D1', 'k1')
        self.windows = [dict(window_uid='F', subject_id='D1', recorded_date='2020-01-01', sbp='110.52501234', dbp='65.77501234', reference_event_id='', label_available_time=''),
                        dict(window_uid='T', subject_id='D1', recorded_date='2020-01-02', sbp='120.12501234', dbp='75.32501234', reference_event_id='', label_available_time='')]
        write_csv(self.manifest / 'windows.csv.gz', self.windows)
        membership = [dict(protocol=protocol, subject_id='D1', k='1', role=role, window_uid=uid)
                      for protocol in ['remaining_dates', 'fixed22plus'] for role, uid in [('fit', 'F'), ('test', 'T')]]
        write_csv(self.manifest / 'rq3_membership.csv.gz', membership)
        unit = {'subject_id': 'D1', 'unit': 'k1', 'effective_fit_seed': self.k1_seed, 'n_fit': 1, 'n_validation': 0,
                'fitting_keys_sha256': keys_sha256(['F']), 'validation_keys_sha256': keys_sha256([]),
                'epochs_executed': 1, 'best_epoch': 1, 'selected_state_sha256': 'selected', 'initial_state_sha256': 'initial',
                'declaration': {'trainable_parameter_names': ['fc.weight', 'fc.bias']},
                'state_changes': {'unexpected_frozen_parameter_changes': [], 'changed_buffers': [], 'frozen_buffer_check_passed': True,
                                  'teacher_state_sha256': None, 'accumulated_sensitivity_references': []}}
        dump(self.output / 'completed_units.json', [unit])
        self.run = {'status': 'completed', 'run_id': 'synthetic_only', 'config_id': config_tools.hash_object(config), 'config': config,
                    'config_sha256': 'fixture', 'checkpoint_sha256': config_tools.SOURCE_SHA, 'canonical_manifest_sha256': digest,
                    'cohort': 'D18', 'participants': ['D1'], 'pilot': True, 'completed_units': 1, 'k_values': [1],
                    'epoch_cap': 1, 'max_stream_dates': None, 'optimization_seed': 42, 'construction_seed': 42,
                    'inference_seed': 42, 'eligible_for_primary_tables': False, 'metric_rows': 6}
        predictions, metrics = [], []
        target = np.asarray([float(self.windows[1][bp]) for bp in ['sbp', 'dbp']])
        for protocol in ['remaining_dates', 'fixed22plus']:
            for method, pred in [('head_only', target + [1, 2]), ('frozen_source', target + [2, 3]),
                                 ('personal_mean', np.asarray([float(self.windows[0][bp]) for bp in ['sbp', 'dbp']]))]:
                row = {'run_id': self.run['run_id'], 'config_id': self.run['config_id'], 'task': 'calibration', 'cohort': 'D18',
                       'subject_id': 'D1', 'method': method, 'bn_policy': 'frozen', 'phase': 'post_calibration', 'protocol': protocol,
                       'k': '1', 'day_index': '', 'recorded_date': '2020-01-02', 'optimization_seed': '42', 'effective_fit_seed': str(self.k1_seed),
                       'split_seed': '', 'window_uid': 'T', 'reference_event_id': '', 'label_available_time': '',
                       'sbp': self.windows[1]['sbp'], 'dbp': self.windows[1]['dbp'], 'model_target_sbp': float(np.float32(target[0])),
                       'model_target_dbp': float(np.float32(target[1])), 'sbp_pred': float(pred[0]), 'dbp_pred': float(pred[1])}
                predictions.append(row)
                error = np.abs(pred - target)
                metrics.append({key: row[key] for key in ['run_id', 'config_id', 'task', 'cohort', 'subject_id', 'method', 'bn_policy', 'phase', 'protocol', 'k', 'day_index', 'optimization_seed']})
                metrics[-1].update(n_test=1, test_keys_sha256=keys_sha256(['T']), sbp_mae=float(error[0]), dbp_mae=float(error[1]),
                                   mean_mae=float(error.mean()), sbp_sum_abs_error=float(error[0]), dbp_sum_abs_error=float(error[1]))
        self.predictions = predictions
        write_csv(self.output / 'predictions.csv.gz', predictions)
        write_csv(self.output / 'metrics.csv', metrics)
        log = {'subject_id': 'D1', 'unit': 'k1', 'epoch': 1, 'n_objective_samples': 1, 'task_loss': 1., 'unweighted_penalty': 0.,
               'weighted_penalty': 0., 'total_loss': 1., 'task_loss_sum': 1., 'weighted_penalty_sum': 0.,
               'fit_cumulative_weighted_to_task_ratio': 0., 'fitting_keys_sha256': keys_sha256(['F']),
               'validation_keys_sha256': keys_sha256([]), 'validation_mae': None, 'improved': False, 'stopping': False,
               'later_test_labels_used_for_selection': False}
        (self.output / 'training_losses.jsonl').write_text(json.dumps(log) + '\n', encoding='utf-8')
        (self.output / 'events.jsonl').write_text('', encoding='utf-8')
        self.rehash()

    def rehash(self):
        self.run['output_hashes'] = {name: file_sha256(self.output / name) for name in ['completed_units.json', 'predictions.csv.gz', 'metrics.csv', 'training_losses.jsonl', 'events.jsonl']}
        dump(self.output / 'run_metadata.json', self.run)

    def tearDown(self):
        for value in reversed(self.patches):
            value.stop()
        self.temporary.cleanup()

    def configure_k3(self, epochs=1, cap=None, pilot=False):
        """Build internally consistent prefix-validation records, not real data."""
        self.windows.append(dict(self.windows[0], window_uid='V'))
        write_csv(self.manifest / 'windows.csv.gz', self.windows)
        membership = [dict(protocol=protocol, subject_id='D1', k='3', role=role, window_uid=uid)
                      for protocol in ['remaining_dates', 'fixed22plus']
                      for role, uid in [('fit', 'F'), ('validation', 'V'), ('test', 'T')]]
        write_csv(self.manifest / 'rq3_membership.csv.gz', membership)
        self.run['config'].update(method='finetune', bn_policy='update')
        self.run['config_id'] = config_tools.hash_object(self.run['config'])
        path = self.output / 'completed_units.json'
        records = json.loads(path.read_text())
        records[0].update(unit='k3', n_validation=1, validation_keys_sha256=keys_sha256(['V']), epochs_executed=epochs, best_epoch=1,
                          effective_fit_seed=expected_fit_seed(42, 'D1', 'k3'))
        dump(path, records)
        for name in ['predictions.csv.gz', 'metrics.csv']:
            opener = gzip.open if str(name).endswith('.gz') else open
            with opener(self.output / name, 'rt', encoding='utf-8', newline='') as handle:
                rows = list(csv.DictReader(handle))
            for row in rows:
                row['k'] = '3'
                row.update(config_id=self.run['config_id'], bn_policy='update')
                if row['method'] == 'head_only':
                    row.update(method='finetune')
                if name.endswith('.gz'):
                    row['effective_fit_seed'] = str(expected_fit_seed(42, 'D1', 'k3'))
            write_csv(self.output / name, rows)
        original = json.loads((self.output / 'training_losses.jsonl').read_text())
        logs = [dict(original, unit='k3', epoch=epoch, validation_keys_sha256=keys_sha256(['V']),
                     validation_mae=1., improved=epoch == 1, stopping=epoch >= 21) for epoch in range(1, epochs + 1)]
        (self.output / 'training_losses.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in logs), encoding='utf-8')
        self.run.update(pilot=pilot, eligible_for_primary_tables=not pilot, epoch_cap=cap,
                        k_values=[3] if pilot else [1, 3])
        self.rehash()

    def configure_calibration_ewc(self, anchor='initial'):
        config = self.run['config']
        config.update(method='ewc', bn_policy='update', method_params={'coefficient': .01})
        self.run['config_id'] = config_tools.hash_object(config)
        for name in ['predictions.csv.gz', 'metrics.csv']:
            opener = gzip.open if name.endswith('.gz') else open
            with opener(self.output / name, 'rt', encoding='utf-8', newline='') as handle:
                rows = list(csv.DictReader(handle))
            for row in rows:
                row.update(config_id=self.run['config_id'], bn_policy='update')
                if row['method'] == 'head_only':
                    row['method'] = 'ewc'
            write_csv(self.output / name, rows)
        path = self.output / 'completed_units.json'
        records = json.loads(path.read_text())
        records[0]['state_changes']['accumulated_sensitivity_references'] = [{
            'keys_sha256': keys_sha256(['F']), 'windows': 1,
            'definition': 'Squared batch-mean MSE gradients, not per-example Fisher',
            'reference_state_sha256': anchor}]
        dump(path, records)
        self.rehash()

    def configure_continual_ewc(self):
        """Three fitting units, two dates, cumulative anchors and all baselines."""
        base = {'model': {'name': 'resnet1d', 'params': copy.deepcopy(config_tools.MODEL_PARAMS)},
                'training': {'batch_size': 32, 'weight_decay': 0.0},
                'early_stopping': {'val_ratio': .15, 'patience': 20, 'min_delta': .005, 'min_epochs': 15}}
        ft = config_tools.generate_grid(base, 'continual', 'ft')[0]
        config = next(row for row in config_tools.generate_grid(base, 'continual', 'methods', ft) if row['method'] == 'ewc')
        # Metadata is a synthetic fixture; update both in-memory version gates.
        dump(self.manifest / 'manifest_metadata.json', {'development_selection': {'selected_subjects': ['D1']},
             'evaluation_subjects': ['E1'], 'protocol': {'calibration_days': 1, 'history_days': 1}})
        digest = file_sha256(self.manifest / 'manifest_metadata.json')
        for module in [config_tools, auditor]:
            extra = patch.object(module, 'MANIFEST_SHA', digest)
            extra.start()
            self.patches.append(extra)
        config['canonical_manifest_sha256'] = digest
        config = register(config)
        self.windows += [dict(self.windows[0], window_uid='C', recorded_date='2020-01-02', sbp='112', dbp='67'),
                         dict(self.windows[1], window_uid='U', recorded_date='2020-01-03', sbp='125', dbp='78'),
                         dict(self.windows[0], window_uid='D', recorded_date='2020-01-03', sbp='115', dbp='69')]
        write_csv(self.manifest / 'windows.csv.gz', self.windows)
        lookup = {row['window_uid']: row for row in self.windows}
        write_csv(self.manifest / 'rq4_membership.csv.gz', [dict(subject_id='D1', date_index=date, role=role, window_uid=uid)
                  for date, role, uid in [(1, 'calibration', 'F'), (2, 'train', 'C'), (2, 'test', 'T'), (3, 'train', 'D'), (3, 'test', 'U')]])
        write_csv(self.manifest / 'rq4_steps.csv', [dict(subject_id='D1', day_index=day, split_seed=10 + day) for day in [1, 2]])
        template = json.loads((self.output / 'completed_units.json').read_text())[0]
        records, references = [], []
        for index, (unit, uid) in enumerate([('initial_calibration', 'F'), ('day1', 'C'), ('day2', 'D')]):
            record = copy.deepcopy(template)
            record.update(unit=unit, effective_fit_seed=expected_fit_seed(42, 'D1', unit), fitting_keys_sha256=keys_sha256([uid]),
                          initial_state_sha256='initial' if index == 0 else 'selected' + str(index - 1),
                          selected_state_sha256='selected' + str(index))
            if index:
                record.update(pre_update_state_sha256=record['initial_state_sha256'], post_update_state_sha256=record['selected_state_sha256'])
            references.append({'keys_sha256': keys_sha256([uid]), 'windows': 1,
                               'definition': 'Squared batch-mean MSE gradients, not per-example Fisher',
                               'reference_state_sha256': record['selected_state_sha256'], 'sensitivity_tensor_sha256': {'weight': 'sensitivity' + str(index)}})
            record['state_changes']['accumulated_sensitivity_references'] = copy.deepcopy(references)
            records.append(record)
        dump(self.output / 'completed_units.json', records)
        self.run.update(config=config, config_id=config_tools.hash_object(config), canonical_manifest_sha256=digest,
                        completed_units=3, k_values=[1, 3, 7, 14, 21, 30], max_stream_dates=2)
        predictions, metrics = [], []
        for day, uid, current, prior, latest in [(1, 'T', 'C', ['F'], 'F'), (2, 'U', 'D', ['F', 'C'], 'C')]:
            target = np.asarray([float(lookup[uid][bp]) for bp in ['sbp', 'dbp']])
            specs = [('ewc', phase, None) for phase in ['pre_update', 'post_update', 'retention_final']]
            specs += [('history_train_mean', 'pre_update', prior), ('initial_calibration_mean', 'pre_update', ['F']),
                      ('latest_labelled_date_mean', 'pre_update', [latest]), ('same_date_train_mean', 'post_update', [current])]
            for method, phase, keys in specs:
                pred = target + [1., 2.] if keys is None else np.asarray([[float(lookup[key][bp]) for bp in ['sbp', 'dbp']] for key in keys]).mean(axis=0)
                seed_unit = ('initial_calibration' if day == 1 else 'day' + str(day - 1)) if phase == 'pre_update' else 'day' + str(day)
                if phase == 'retention_final':
                    seed_unit = 'day2'
                effective = expected_fit_seed(42, 'D1', seed_unit)
                row = dict(self.predictions[0], config_id=self.run['config_id'], task='continual', method=method, bn_policy='update',
                           phase=phase, protocol='rq4_prepost', k='', day_index=str(day), recorded_date=lookup[uid]['recorded_date'],
                           effective_fit_seed=str(effective), split_seed=str(10 + day), window_uid=uid,
                           sbp=lookup[uid]['sbp'], dbp=lookup[uid]['dbp'], model_target_sbp=float(np.float32(target[0])),
                           model_target_dbp=float(np.float32(target[1])), sbp_pred=float(pred[0]), dbp_pred=float(pred[1]))
                predictions.append(row)
                error = np.abs(pred - target)
                metric = {key: row[key] for key in ['run_id', 'config_id', 'task', 'cohort', 'subject_id', 'method', 'bn_policy', 'phase', 'protocol', 'k', 'day_index', 'optimization_seed']}
                metric.update(n_test=1, test_keys_sha256=keys_sha256([uid]), sbp_mae=float(error[0]), dbp_mae=float(error[1]),
                              mean_mae=float(error.mean()), sbp_sum_abs_error=float(error[0]), dbp_sum_abs_error=float(error[1]))
                metrics.append(metric)
        write_csv(self.output / 'predictions.csv.gz', predictions)
        write_csv(self.output / 'metrics.csv', metrics)
        self.run['metric_rows'] = len(metrics)
        original = json.loads((self.output / 'training_losses.jsonl').read_text())
        (self.output / 'training_losses.jsonl').write_text(''.join(json.dumps(dict(original, unit=record['unit'], fitting_keys_sha256=record['fitting_keys_sha256'])) + '\n' for record in records), encoding='utf-8')
        events = []
        for day in [1, 2]:
            events += [dict(event='pre_update_predictions_locked', subject_id='D1', day_index=day, current_date_labels_used_for_model_fitting=False, state_sha256='selected' + str(day - 1)),
                       dict(event='update_begin', subject_id='D1', day_index=day),
                       dict(event='post_update_predictions_locked', subject_id='D1', day_index=day, state_sha256='selected' + str(day))]
        events.append(dict(event='trajectory_complete', subject_id='D1', final_state_sha256='selected2'))
        (self.output / 'events.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in events), encoding='utf-8')
        self.rehash()

    def test_valid_synthetic_artifacts_pass_complete_audit(self):
        self.assertEqual(auditor.audit(self.manifest, self.output, UTILS)['status'], 'passed')

    def test_original_reference_edit_fails_even_after_rehash(self):
        self.predictions[0]['sbp'] = '999'
        write_csv(self.output / 'predictions.csv.gz', self.predictions)
        self.rehash()
        with self.assertRaisesRegex(ValueError, 'Original canonical reference'):
            auditor.audit(self.manifest, self.output, UTILS)

    def test_frozen_BN_buffer_edit_fails_even_after_rehash(self):
        path = self.output / 'completed_units.json'
        value = json.loads(path.read_text())
        value[0]['state_changes']['changed_buffers'] = ['bn.running_mean']
        dump(path, value)
        self.rehash()
        with self.assertRaisesRegex(ValueError, 'Frozen BN'):
            auditor.audit(self.manifest, self.output, UTILS)

    def test_k1_cannot_use_validation_to_select_an_epoch(self):
        path = self.output / 'training_losses.jsonl'
        value = json.loads(path.read_text())
        value['validation_mae'] = .1
        path.write_text(json.dumps(value) + '\n', encoding='utf-8')
        self.rehash()
        with self.assertRaisesRegex(ValueError, 'k1/continual'):
            auditor.audit(self.manifest, self.output, UTILS)

    def test_nonpilot_k3_cannot_end_at_one_epoch_without_legal_stop(self):
        self.configure_k3()
        with self.assertRaisesRegex(ValueError, 'without a legal prefix-only early stop'):
            auditor.audit(self.manifest, self.output, UTILS)

    def test_k3_legal_early_stop_passes_and_training_after_stop_fails(self):
        self.configure_k3(epochs=21)
        self.assertEqual(auditor.audit(self.manifest, self.output, UTILS)['status'], 'passed')
        # Preserve the first epoch template when constructing the second fixture.
        path = self.output / 'training_losses.jsonl'
        logs = [json.loads(line) for line in path.read_text().splitlines()]
        logs.append(dict(logs[-1], epoch=22))
        path.write_text(''.join(json.dumps(row) + '\n' for row in logs), encoding='utf-8')
        records = json.loads((self.output / 'completed_units.json').read_text())
        records[0]['epochs_executed'] = 22
        dump(self.output / 'completed_units.json', records)
        self.rehash()
        with self.assertRaisesRegex(ValueError, 'continued after the first legal early stop'):
            auditor.audit(self.manifest, self.output, UTILS)

    def test_k3_declared_pilot_cap_passes_when_reached(self):
        self.configure_k3(epochs=2, cap=2, pilot=True)
        self.assertEqual(auditor.audit(self.manifest, self.output, UTILS)['status'], 'passed')

    def test_nonpilot_caps_incomplete_budgets_and_eligibility_are_rejected(self):
        original = copy.deepcopy(self.run)
        mutations = [('epoch cap', dict(epoch_cap=1, k_values=[1, 3])),
                     ('stream cap', dict(epoch_cap=None, max_stream_dates=1, k_values=[1, 3])),
                     ('incomplete k', dict(epoch_cap=None)),
                     ('eligibility', dict(eligible_for_primary_tables=False))]
        for label, change in mutations:
            with self.subTest(label=label):
                self.run = dict(copy.deepcopy(original), pilot=False, eligible_for_primary_tables=True)
                self.run.update(change)
                self.rehash()
                with self.assertRaisesRegex(ValueError, 'technical epoch/stream caps|complete registered k set|eligibility'):
                    auditor.audit(self.manifest, self.output, UTILS)

    def test_ewc_calibration_anchor_is_bound_to_prefit_state(self):
        self.configure_calibration_ewc()
        self.assertEqual(auditor.audit(self.manifest, self.output, UTILS)['status'], 'passed')
        path = self.output / 'completed_units.json'
        records = json.loads(path.read_text())
        records[0]['state_changes']['accumulated_sensitivity_references'][0]['reference_state_sha256'] = 'WRONG_ANCHOR'
        dump(path, records)
        self.rehash()
        with self.assertRaisesRegex(ValueError, 'Sensitivity anchor state mismatch'):
            auditor.audit(self.manifest, self.output, UTILS)

    def test_metric_provenance_mutations_fail_even_after_rehash(self):
        path = self.output / 'metrics.csv'
        with path.open(newline='', encoding='utf-8') as handle:
            original = list(csv.DictReader(handle))
        for field, value in [('run_id', 'OTHER'), ('config_id', 'OTHER'), ('cohort', 'E68'),
                             ('task', 'continual'), ('bn_policy', 'update'), ('optimization_seed', '999')]:
            with self.subTest(field=field):
                rows = copy.deepcopy(original)
                rows[0][field] = value
                write_csv(path, rows)
                self.rehash()
                with self.assertRaisesRegex(ValueError, 'Metric provenance|Metric task/BN|Metric optimization seed'):
                    auditor.audit(self.manifest, self.output, UTILS)

    def test_continual_ewc_anchors_and_historical_receipts_are_immutable(self):
        self.configure_continual_ewc()
        self.assertEqual(auditor.audit(self.manifest, self.output, UTILS)['status'], 'passed')
        path = self.output / 'completed_units.json'
        original = json.loads(path.read_text())
        for field, value, error in [('reference_state_sha256', 'WRONG_ANCHOR', 'Sensitivity anchor state mismatch'),
                                    ('sensitivity_tensor_sha256', {'weight': 'CHANGED'}, 'Historical EWC reference')]:
            with self.subTest(field=field):
                records = copy.deepcopy(original)
                records[-1]['state_changes']['accumulated_sensitivity_references'][0][field] = value
                dump(path, records)
                self.rehash()
                with self.assertRaisesRegex(ValueError, error):
                    auditor.audit(self.manifest, self.output, UTILS)

    def test_effective_seed_cannot_be_changed_with_a_consistent_prediction_edit(self):
        path = self.output / 'completed_units.json'
        records = json.loads(path.read_text())
        records[0]['effective_fit_seed'] += 1
        dump(path, records)
        for row in self.predictions:
            row['effective_fit_seed'] = str(self.k1_seed + 1)
        write_csv(self.output / 'predictions.csv.gz', self.predictions)
        self.rehash()
        with self.assertRaisesRegex(ValueError, 'candidate-independent registered identity key'):
            auditor.audit(self.manifest, self.output, UTILS)


if __name__ == '__main__':
    unittest.main(verbosity=2)
