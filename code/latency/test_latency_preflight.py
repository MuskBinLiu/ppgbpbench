"""CPU-only launch, package and environment checks for the latency runner."""
from contextlib import redirect_stdout
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import run_unified_latency as tool


class PreflightTests(unittest.TestCase):
    def test_invalid_launch_writes_failure_before_model_or_timer(self):
        # The last two cases reach the device-count query. Earlier failures
        # must also work with no Torch/NumPy imports available.
        cases = [
            ('', '1', '0', None, 'assign exactly one'),
            ('0,1', '1', '0', None, 'assign exactly one'),
            ('0', '2', '0', None, 'one process'),
            ('0', '1', '1', None, 'one process'),
            ('0', '1', '0', 0, 'Exactly one visible CUDA device'),
            ('0', '1', '0', 2, 'Exactly one visible CUDA device'),
        ]
        record = {'model_key': 'fixture', 'display_name': 'Synthetic launch test'}
        plan = {'models': [record], 'protocol': {}}
        for visible, world, rank, count, message in cases:
            with self.subTest(visible=visible, world=world, rank=rank, count=count), tempfile.TemporaryDirectory() as tmp:
                env = {'CUDA_VISIBLE_DEVICES': visible, 'WORLD_SIZE': world, 'RANK': rank}
                torch = None if count is None else SimpleNamespace(cuda=SimpleNamespace(device_count=lambda: count))
                modules = {'torch': torch, 'numpy': None if count is None else SimpleNamespace()}
                args = SimpleNamespace(child_model='fixture', stage=Path(tmp), output_dir=Path(tmp))
                stdout = io.StringIO()
                with patch.dict(os.environ, env), patch.dict(sys.modules, modules), \
                     patch.object(tool, 'verify_package', return_value={}), redirect_stdout(stdout):
                    self.assertEqual(tool.child(args, plan), 1)
                receipt = json.loads((Path(tmp) / 'fixture_latency.json').read_bytes())
                self.assertEqual(receipt['status'], 'failed')
                self.assertEqual(receipt['error_type'], 'ValueError')
                self.assertIn(message, receipt['error'])
                self.assertNotIn('primary_wall_summary', receipt)
                self.assertEqual(json.loads(stdout.getvalue()), {'model': 'fixture', 'status': 'failed'})

    def test_local_package_must_match_its_inventory(self):
        with tempfile.TemporaryDirectory() as tmp:
            package = Path(tmp)
            asset = package / 'fixture.txt'
            asset.write_bytes(b'generated fixture')
            digest = hashlib.sha256(asset.read_bytes()).hexdigest()
            inventory = package / 'latency_package_manifest.json'
            inventory.write_text(json.dumps({'files': [{'path': asset.name, 'sha256': digest}]}), encoding='utf-8')
            # The synthetic external stage reuses the bytes but has its own inventory.
            stage = package / 'stage'
            stage.mkdir()
            (stage / asset.name).write_bytes(asset.read_bytes())
            manifest = stage / 'snapshot_manifest.json'
            manifest.write_bytes(inventory.read_bytes())
            plan = {'expected_stage_snapshot_manifest_sha256': hashlib.sha256(manifest.read_bytes()).hexdigest(),
                    'ring_shared_dependency': {'stage_relative_path': asset.name, 'sha256': digest}}
            with patch.object(tool, 'HERE', package):
                self.assertTrue(tool.verify_package(stage, plan)['all_manifest_file_hashes_verified'])
                asset.write_bytes(b'changed fixture')
                with self.assertRaisesRegex(ValueError, 'Latency package changed'):
                    tool.verify_package(stage, plan)

    def test_present_and_absent_package_versions(self):
        def fixture_version(name):
            if name == 'torch':
                return 'fixture-version'
            raise tool.importlib.metadata.PackageNotFoundError(name)

        with patch.object(tool.importlib.metadata, 'version', side_effect=fixture_version):
            reported = tool.versions()
        self.assertEqual(reported['torch'], 'fixture-version')
        self.assertIn('causal-conv1d', reported)
        self.assertTrue(all(value is None for name, value in reported.items() if name != 'torch'))

    def test_telemetry_response_and_unavailable_command(self):
        reply = subprocess.CompletedProcess([], 0, ' fixture telemetry\n', '')
        with patch.dict(os.environ, {'CUDA_VISIBLE_DEVICES': 'fixture-device'}), \
             patch.object(tool.subprocess, 'run', return_value=reply) as run:
            result = tool.nvidia_snapshot()
        self.assertIn('--id=fixture-device', run.call_args.args[0])
        self.assertEqual((result['exit_code'], result['stdout']), (0, 'fixture telemetry'))
        for error in (FileNotFoundError(), subprocess.TimeoutExpired('nvidia-smi', 10)):
            with self.subTest(error=type(error).__name__), patch.object(tool.subprocess, 'run', side_effect=error):
                self.assertEqual(tool.nvidia_snapshot(), {'unavailable': type(error).__name__})

    def test_environment_receipt_records_requested_and_observed_settings(self):
        props = SimpleNamespace(name='fixture GPU', total_memory=1024, major=3, minor=2)
        cudnn = SimpleNamespace(version=lambda: 123, enabled=True, benchmark=False, deterministic=True, allow_tf32=False)
        torch = SimpleNamespace(
            __version__='fixture', __file__='fixture', version=SimpleNamespace(cuda='fixture'),
            cuda=SimpleNamespace(get_device_properties=lambda device: props),
            backends=SimpleNamespace(cudnn=cudnn, cuda=SimpleNamespace(matmul=SimpleNamespace(allow_tf32=True))),
            get_num_threads=lambda: 2, get_num_interop_threads=lambda: 3,
            get_float32_matmul_precision=lambda: 'highest', are_deterministic_algorithms_enabled=lambda: True,
            is_autocast_enabled=lambda: False,
        )
        with patch.dict(os.environ, {'CUDA_VISIBLE_DEVICES': 'fixture-device', 'OMP_NUM_THREADS': '4'}), \
             patch.object(tool, 'versions', return_value={}), patch.object(tool, 'nvidia_snapshot', return_value={}):
            result = tool.environment(torch)
        self.assertEqual(result['gpu_name'], 'fixture GPU')
        self.assertEqual(result['gpu_uuid_if_available'], 'unavailable')
        self.assertEqual(result['compute_capability'], [3, 2])
        self.assertEqual((result['CUDA_VISIBLE_DEVICES'], result['OMP_NUM_THREADS']), ('fixture-device', '4'))
        self.assertEqual((result['torch_threads'], result['torch_interop_threads']), (2, 3))
        self.assertEqual((result['cudnn_benchmark'], result['cudnn_deterministic']), (False, True))
        self.assertEqual((result['cuda_matmul_allow_tf32'], result['cudnn_allow_tf32']), (True, False))
        self.assertFalse(result['autocast_enabled'])


if __name__ == '__main__':
    unittest.main()
