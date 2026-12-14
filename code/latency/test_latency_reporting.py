"""Test the parent CLI and its reports using temporary, invented child records."""

import contextlib
import csv
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import run_unified_latency as tool


def synthetic_row(key):
    # Constants exercise the report format only. No model or timer is run.
    values = [2.0] * 200
    return {
        'model_key': key, 'status': 'complete', 'display_name': key, 'parameter_count': 1,
        'input_sha256': 'fixture-input', 'numpy_version_runtime': 'fixture-numpy',
        'environment_before': {
            'torch_version_runtime': 'fixture-torch', 'CUDA_VISIBLE_DEVICES': 'fixture-device',
            'torch_threads': 1, 'torch_interop_threads': 1, 'cudnn_benchmark': False,
            'cudnn_deterministic': False, 'cuda_matmul_allow_tf32': False,
            'cudnn_allow_tf32': False, 'autocast_enabled': False,
        },
        'primary_wall_ms_raw_in_order': values,
        'primary_wall_summary': tool.summarize(values),
        'binding': {'expected_checkpoint_sha256': 'fixture-checkpoint'},
    }


class ParentReportingTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        package = self.root / 'package'
        package.mkdir()
        self.stage = self.root / 'latency_inputs' / 'stage'
        self.stage.mkdir(parents=True)
        # Run the real plan loader and manifest checks even in describe-only mode.
        marker = self.stage / 'marker.txt'
        marker.write_bytes(b'synthetic input')
        entry = {'path': marker.name, 'sha256': hashlib.sha256(marker.read_bytes()).hexdigest()}
        manifest = self.stage / 'snapshot_manifest.json'
        manifest.write_text(json.dumps({'files': [entry]}), encoding='utf-8')
        plan = {
            'models': [{'model_key': key, 'display_name': key} for key in ('fixture_a', 'fixture_b')],
            'protocol': {'fixture': True}, 'interpretation': 'Synthetic reporting fixture only',
            'remote_stage_default': str(self.stage), 'ring_runtime_deps_default': str(package),
            'ring_shared_dependency': {'stage_relative_path': marker.name, 'sha256': entry['sha256']},
            'expected_stage_snapshot_manifest_sha256': hashlib.sha256(manifest.read_bytes()).hexdigest(),
        }
        plan_file = package / 'latency_plan.json'
        plan_file.write_text(json.dumps(plan), encoding='utf-8')
        plan_entry = {'path': plan_file.name, 'sha256': hashlib.sha256(plan_file.read_bytes()).hexdigest()}
        (package / 'latency_package_manifest.json').write_text(
            json.dumps({'files': [plan_entry]}), encoding='utf-8')
        here_patch = patch.object(tool, 'HERE', package)
        here_patch.start()
        self.addCleanup(here_patch.stop)

    def cli(self, *args):
        with patch.object(sys, 'argv', ['latency', '--allowed-output-root', str(self.root), *args]):
            return tool.main()

    def run_records(self, output, children, *options):
        def emit(command, env):
            key = command[command.index('--child-model') + 1]
            returncode, row = children[key]
            if row is not None:
                payload = row if isinstance(row, bytes) else json.dumps(row).encode('utf-8')
                (output / (key + '_latency.json')).write_bytes(payload)
            return subprocess.CompletedProcess(command, returncode)

        with patch.object(tool.subprocess, 'run', side_effect=emit) as process:
            code = self.cli('--output-dir', str(output), *options)
        report = json.loads((output / 'latency_summary.json').read_text(encoding='utf-8'))
        with (output / 'latency_summary.csv').open(encoding='utf-8', newline='') as stream:
            table = list(csv.DictReader(stream))
        return code, report, table, process.call_args_list

    def test_describe_only_verifies_the_plan_without_starting_jobs(self):
        output = self.root / 'latency_unused'
        text = io.StringIO()
        with patch.object(tool.subprocess, 'run') as process, contextlib.redirect_stdout(text):
            code = self.cli('--models', 'fixture_b', '--describe-only', '--output-dir', str(output))
        describe = json.loads(text.getvalue())
        self.assertEqual(code, 0)
        self.assertEqual(describe['status'], 'described_not_executed')
        self.assertEqual(describe['models'], [{'model_key': 'fixture_b', 'display_name': 'fixture_b'}])
        self.assertTrue(describe['package']['all_manifest_file_hashes_verified'])
        self.assertFalse(output.exists())
        process.assert_not_called()

    def test_child_cli_without_gpu_assignment_records_only_the_failure(self):
        output = self.root / 'latency_child'
        output.mkdir()  # In a normal run the parent creates this before starting the child.
        text = io.StringIO()
        with patch.dict(tool.os.environ, {'CUDA_VISIBLE_DEVICES': ''}), \
             patch.object(tool.subprocess, 'run') as process, contextlib.redirect_stdout(text):
            code = self.cli('--child-model', 'fixture_a', '--output-dir', str(output))
        self.assertEqual(code, 1)
        self.assertEqual(json.loads(text.getvalue()), {'model': 'fixture_a', 'status': 'failed'})
        receipt = output / 'fixture_a_latency.json'
        self.assertEqual(list(output.iterdir()), [receipt])
        failure = json.loads(receipt.read_text(encoding='utf-8'))
        self.assertEqual((failure['model_key'], failure['status']), ('fixture_a', 'failed'))
        self.assertTrue(failure['package']['all_manifest_file_hashes_verified'])
        self.assertIn('CUDA_VISIBLE_DEVICES', failure['error'])
        self.assertNotIn('primary_wall_ms_raw_in_order', failure)
        self.assertNotIn('primary_wall_summary', failure)
        process.assert_not_called()

    def test_output_must_be_new_and_separate_from_stage(self):
        with patch.object(tool.subprocess, 'run') as process:
            with self.assertRaisesRegex(ValueError, '--output-dir'):
                self.cli()
            for output in (self.stage.parent, self.stage / 'latency_nested'):
                with self.subTest(output=output.name), self.assertRaisesRegex(ValueError, 'overlap'):
                    self.cli('--output-dir', str(output))
            output = self.root / 'latency_existing'
            output.mkdir()
            marker = output / 'keep.txt'
            marker.write_bytes(b'prior result')
            with self.assertRaises(FileExistsError):
                self.cli('--output-dir', str(output))
            self.assertEqual(list(output.iterdir()), [marker])
            self.assertEqual(marker.read_bytes(), b'prior result')
            process.assert_not_called()

    def test_matching_records_keep_requested_order_and_csv_fields(self):
        output = self.root / 'latency_success'
        order = ['fixture_b', 'fixture_a']
        children = {key: (0, synthetic_row(key)) for key in order}
        code, report, table, calls = self.run_records(
            output, children, '--models', ','.join(order), '--no-cuda-event-supplement')
        self.assertEqual((code, report['status'], report['completed_models']), (0, 'complete', 2))
        self.assertTrue(all(report['comparability_checks'].values()))
        self.assertEqual(report['interpretation'], 'Synthetic reporting fixture only')
        self.assertFalse(report['old_latency_values_imported'])
        start = json.loads((output / 'latency_started.json').read_text(encoding='utf-8'))
        self.assertEqual(start['selected_models'], order)
        self.assertEqual([row['model_key'] for row in table], order)
        self.assertEqual([row['model_key'] for row in report['models']], order)
        self.assertEqual(len(calls), len(order))
        for key, row, call in zip(order, table, calls):
            self.assertEqual((row['n'], row['mean_ms'], row['checkpoint_sha256']),
                             ('200', '2.0', 'fixture-checkpoint'))
            self.assertNotIn('primary_wall_ms_raw_in_order', row)
            command = call.args[0]
            self.assertEqual(command[command.index('--child-model') + 1], key)
            self.assertIn('--no-cuda-event-supplement', command)
            expected = {'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1',
                        'PYTHONHASHSEED': '42', 'PYTHONDONTWRITEBYTECODE': '1'}
            self.assertEqual({k: call.kwargs['env'][k] for k in expected}, expected)

    def test_mismatches_are_identified_even_when_both_children_complete(self):
        # Change one comparison input at a time. The original successful child
        # records remain available, even when a pooled comparison is unsuitable.
        changes = [
            ('input_sha256', 'other', 'identical_input_bytes_for_completed_models'),
            ('numpy_version_runtime', 'other', 'same_runtime_numpy_for_completed_models'),
            ('torch_version_runtime', 'other', 'same_runtime_torch_for_completed_models'),
            ('CUDA_VISIBLE_DEVICES', 'other', 'same_visible_GPU_for_completed_models'),
            ('primary_wall_ms_raw_in_order', [2.0], 'all_primary_counts_200'),
        ]
        for name in ('torch_threads', 'torch_interop_threads', 'cudnn_benchmark',
                     'cudnn_deterministic', 'cuda_matmul_allow_tf32', 'cudnn_allow_tf32',
                     'autocast_enabled'):
            changes.append((name, 2 if 'threads' in name else True, 'all_flags_and_threads_match_protocol'))
        for name, value, expected_failure in changes:
            with self.subTest(field=name):
                first, second = synthetic_row('fixture_a'), synthetic_row('fixture_b')
                target = second if name in second else second['environment_before']
                target[name] = value
                code, report, _, _ = self.run_records(
                    self.root / ('latency_' + name), {'fixture_a': (0, first), 'fixture_b': (0, second)})
                self.assertEqual((code, report['status'], report['completed_models']),
                                 (1, 'partial_failure_or_context_difference', 2))
                self.assertEqual([k for k, v in report['comparability_checks'].items() if not v],
                                 [expected_failure])

    def test_child_failures_cannot_supply_a_successful_timing_row(self):
        failed = {'model_key': 'fixture_b', 'status': 'failed', 'error': 'fixture construction failed',
                  'primary_wall_summary': {'mean_ms': 2.0}}
        cases = [('missing', None, 0), ('truncated', b'{"status":', 1),
                 ('incomplete', {'model_key': 'fixture_b', 'status': 'starting'}, 0), ('failed', failed, 1),
                 ('bad_exit', synthetic_row('fixture_b'), 7), ('wrong_model', synthetic_row('fixture_a'), 0)]
        for label, bad_row, child_exit in cases:
            with self.subTest(case=label):
                code, report, table, _ = self.run_records(self.root / ('latency_' + label), {
                    'fixture_a': (0, synthetic_row('fixture_a')), 'fixture_b': (child_exit, bad_row)})
                self.assertEqual((code, report['status'], report['completed_models']),
                                 (1, 'partial_failure_or_context_difference', 1))
                failure = report['models'][1]
                self.assertEqual((failure['model_key'], failure['status']), ('fixture_b', 'failed'))
                self.assertEqual((table[1]['model_key'], table[1]['status'], table[1]['mean_ms']),
                                 ('fixture_b', 'failed', ''))
                if label == 'failed':
                    self.assertEqual(failure['error'], failed['error'])
                else:
                    self.assertNotIn('primary_wall_summary', failure)
                if label == 'bad_exit':
                    self.assertEqual(failure['exit_code'], child_exit)

    def test_partial_complete_record_is_rejected_while_other_model_finishes(self):
        for block, field in [(None, 'input_sha256'), (None, 'primary_wall_ms_raw_in_order'),
                             (None, 'parameter_count'), ('environment_before', 'torch_threads'),
                             ('primary_wall_summary', 'median_ms'), ('binding', 'expected_checkpoint_sha256')]:
            with self.subTest(field=field):
                damaged = synthetic_row('fixture_a')
                section = damaged if block is None else damaged[block]
                del section[field]
                code, report, table, _ = self.run_records(self.root / ('latency_missing_' + field), {
                    'fixture_a': (0, damaged), 'fixture_b': (0, synthetic_row('fixture_b'))})
                self.assertEqual((code, report['completed_models']), (1, 1))
                self.assertEqual([r['status'] for r in report['models']], ['failed', 'complete'])
                self.assertEqual([r['mean_ms'] for r in table], ['', '2.0'])


if __name__ == '__main__':
    unittest.main()
