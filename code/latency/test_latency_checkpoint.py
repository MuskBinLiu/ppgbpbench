"""Exercise checkpoint checks and report arithmetic using synthetic CPU inputs."""
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import run_unified_latency as tool

try:
    import torch
except ImportError:
    torch = None


def tiny_model():
    # A buffer and a parameter both belong to state_dict(), but only the
    # parameter should contribute to the parameter-count field in the report.
    model = torch.nn.Module()
    model.register_parameter('weight', torch.nn.Parameter(torch.zeros(2, 2)))
    model.register_buffer('offset', torch.zeros(2))
    return model


@unittest.skipIf(torch is None, 'CPU PyTorch is required for tensor and checkpoint checks')
class CheckpointTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / 'generated.pt'
        self.config = {'name': 'synthetic_pair', 'params': {'width': 2}}
        self.state = {'weight': torch.eye(2), 'offset': torch.tensor([2., 3.])}
        self.payload = {'epoch': 3, 'config': {'model': self.config}, 'model_state_dict': self.state}
        self.record = {'checkpoint': str(self.path), 'expected_epoch': 3,
                       'expected_parameter_count': 4, 'uniform_module_prefix_strip_allowed': False}

    def save(self):
        torch.save(self.payload, self.path)
        self.record['expected_checkpoint_sha256'] = hashlib.sha256(self.path.read_bytes()).hexdigest()

    def load(self, model=None):
        if model is None:
            model = tiny_model()
        with patch.object(tool, 'build_latency_model', return_value=(model, self.config)):
            return tool.load_verified_model(torch, self.record, ring_deps=None)

    def test_child_loads_on_cpu_before_requesting_cuda_transfer(self):
        # PyTorch's interop thread pool can be configured only once per process.
        # A fresh interpreter also isolates global RNG, backend flags and import paths.
        check = 'test_latency_checkpoint.CheckpointTests.check_child_at_transfer'
        env = dict(os.environ, CUDA_VISIBLE_DEVICES='synthetic-no-device', WORLD_SIZE='1', RANK='0')
        run = subprocess.run([sys.executable, '-B', '-m', 'unittest', check],
                             cwd=Path(__file__).parent, env=env, text=True,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=90)
        self.assertEqual(run.returncode, 0, run.stdout)

    def check_child_at_transfer(self):
        """Run only in the isolated interpreter launched by the test above."""
        self.save()
        self.record.update(model_key='fixture', display_name='Synthetic CPU model')
        args = SimpleNamespace(output_dir=self.path.parent, stage=self.path.parent,
                               child_model='fixture', ring_deps=None)
        plan = {'models': [self.record], 'protocol': {}}
        model = tiny_model().double()
        torch.backends.cudnn.benchmark = torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
        # The original architecture is replaced with our tiny model. Mask all real
        # devices, intercept CUDA seeding, and stop before the first actual transfer.
        with patch.object(tool, 'verify_package', return_value={}), \
                patch.object(tool, 'build_latency_model', return_value=(model, self.config)), \
                patch.object(torch.cuda, 'device_count', return_value=1), \
                patch.object(torch.cuda, 'manual_seed_all') as seed_cuda, \
                patch.object(model, 'to', side_effect=RuntimeError('intentional stop at transfer')) as transfer:
            self.assertEqual(tool.child(args, plan), 1)

        transfer.assert_called_once_with('cuda:0')
        self.assertTrue(model.training)  # eval() belongs after a successful transfer.
        self.assertEqual(model.weight.dtype, torch.float32)
        torch.testing.assert_close(model.weight, self.state['weight'])
        torch.testing.assert_close(model.offset, self.state['offset'])
        self.assertEqual((torch.get_num_threads(), torch.get_num_interop_threads()), (1, 1))
        self.assertEqual(torch.initial_seed(), 42)
        seed_cuda.assert_called_with(42)
        self.assertFalse(torch.backends.cudnn.benchmark)
        self.assertFalse(torch.backends.cudnn.deterministic)
        self.assertFalse(torch.backends.cuda.matmul.allow_tf32)
        self.assertFalse(torch.backends.cudnn.allow_tf32)
        receipt = tool.read_json(self.path.parent / 'fixture_latency.json')
        self.assertEqual((receipt['status'], receipt['error']), ('failed', 'intentional stop at transfer'))
        self.assertEqual(receipt['parameter_count'], 4)
        self.assertEqual(receipt['checkpoint_state_load'],
                         {'strict': True, 'checkpoint_sha256': self.record['expected_checkpoint_sha256'],
                          'uniform_module_prefix_stripped': False})
        self.assertNotIn('primary_wall_ms_raw_in_order', receipt)
        self.assertNotIn('supplemental_cuda_event_ms_raw_in_order', receipt)

    def test_loads_generated_parameters_and_buffer_strictly_on_cpu(self):
        # Use both a plain state and an explicitly approved wrapper prefix.
        for prefixed in (False, True):
            with self.subTest(prefixed=prefixed):
                self.record['uniform_module_prefix_strip_allowed'] = prefixed
                prefix = 'module.' if prefixed else ''
                self.payload['model_state_dict'] = {prefix + key: value for key, value in self.state.items()}
                self.save()
                with patch.object(torch, 'load', wraps=torch.load) as loader:
                    model, count, info = self.load()
                loader.assert_called_once_with(self.path, map_location='cpu', weights_only=False)
                torch.testing.assert_close(model.weight, self.state['weight'])
                torch.testing.assert_close(model.offset, self.state['offset'])
                self.assertEqual(count, 4)
                self.assertEqual(info, {'strict': True, 'uniform_module_prefix_stripped': prefixed,
                                        'checkpoint_sha256': self.record['expected_checkpoint_sha256']})

    def test_wrong_digest_stops_before_deserialization(self):
        self.save()
        self.path.write_bytes(b'changed synthetic file')
        with patch.object(torch, 'load') as loader, self.assertRaisesRegex(ValueError, 'Checkpoint SHA'):
            self.load()
        loader.assert_not_called()

    def test_rejects_wrong_epoch_config_and_parameter_count(self):
        for field, value, error in [('expected_epoch', 9, 'epoch'), ('expected_parameter_count', 6, 'count')]:
            with self.subTest(field=field), patch.dict(self.record, {field: value}):
                self.save()
                with self.assertRaisesRegex(ValueError, error):
                    self.load()
        self.payload['config'] = {'model': {'name': 'different_fixture'}}
        self.save()
        with self.assertRaisesRegex(ValueError, 'Embedded model config'):
            self.load()

    def test_requires_exact_parameter_and_buffer_state(self):
        del self.payload['model_state_dict']
        self.save()
        with self.assertRaisesRegex(ValueError, 'explicit model_state_dict'):
            self.load()
        for problem, bad_state in [
            ('missing buffer', {'weight': self.state['weight']}),
            ('extra key', dict(self.state, extra=torch.zeros(1))),
            ('wrong shape', dict(self.state, weight=torch.zeros(2, 3))),
        ]:
            with self.subTest(problem=problem):
                self.payload['model_state_dict'] = bad_state
                self.save()
                with self.assertRaises(RuntimeError):
                    self.load()

    def test_rejects_a_builder_that_reports_incompatible_keys(self):
        self.save()
        model = tiny_model()
        # Some implementations supply their own load_state_dict. An explicit
        # missing-key report must fail even if that implementation returns.
        report = SimpleNamespace(missing_keys=['weight'], unexpected_keys=[])
        with patch.object(model, 'load_state_dict', return_value=report) as load_state:
            with self.assertRaisesRegex(ValueError, 'incompatible keys'):
                self.load(model)
            self.assertIs(load_state.call_args.kwargs['strict'], True)

    def test_parameter_precision_and_finiteness(self):
        model = tiny_model()
        tool.check_model_parameters(torch, model)
        model.double()
        with self.assertRaisesRegex(ValueError, 'float32'):
            tool.check_model_parameters(torch, model)
        model.float()
        with torch.no_grad():
            model.weight[0, 0] = float('nan')
        with self.assertRaisesRegex(ValueError, 'Nonfinite'):
            tool.check_model_parameters(torch, model)

    def test_post_run_check_detects_registered_mutations_and_records_indices(self):
        model = tiny_model()
        before = tool.state_digest(model.state_dict())
        model.mode_select = [0]
        initial_index = tool.non_state_index_digest(model)
        self.assertEqual(tool.check_state_after_forwards(model, before), (before, initial_index))
        # Index attributes are recorded separately from the registered tensors.
        # Ordinary attributes and index values that cannot be encoded as finite
        # JSON are excluded from this diagnostic.
        model.annotation = 'fixture only'
        model.inactive_indices = [float('nan')]
        model.tensor_index = torch.tensor([0])
        self.assertEqual(tool.non_state_index_digest(model), initial_index)
        model.mode_select.append(1)
        same_state, changed_index = tool.check_state_after_forwards(model, before)
        self.assertEqual(same_state, before)
        self.assertNotEqual(changed_index, initial_index)
        for name in ('weight', 'offset'):
            with self.subTest(tensor=name):
                model = tiny_model()
                with torch.no_grad():
                    getattr(model, name).add_(1)
                with self.assertRaisesRegex(ValueError, 'parameters or registered buffers'):
                    tool.check_state_after_forwards(model, before)

    def test_state_digest_binds_names_dtypes_shapes_and_values(self):
        tensor = torch.zeros(2, dtype=torch.float32)
        other = torch.ones(1)
        original = tool.state_digest({'a': tensor, 'b': other})
        self.assertEqual(tool.state_digest({'b': other, 'a': tensor}), original)
        for name, value in [('renamed', tensor), ('a', tensor.to(torch.int32)),
                            ('a', tensor.reshape(1, 2)), ('a', tensor + 1)]:
            with self.subTest(name=name, dtype=value.dtype, shape=value.shape):
                self.assertNotEqual(tool.state_digest({name: value, 'b': other}), original)


class CheckpointFileTests(unittest.TestCase):
    def test_changed_bytes_are_rejected_even_when_size_and_timestamp_match(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'fixture.bin'
            path.write_bytes(b'one')
            digest = hashlib.sha256(b'one').hexdigest()
            before = path.stat()
            tool.check_checkpoint_unchanged(path, before, digest)
            os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns + 10_000_000_000))
            with self.assertRaisesRegex(ValueError, 'Checkpoint file changed'):
                tool.check_checkpoint_unchanged(path, before, digest)
            path.write_bytes(b'two')
            os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
            self.assertEqual(path.stat().st_mtime_ns, before.st_mtime_ns)
            with self.assertRaisesRegex(ValueError, 'Checkpoint file changed'):
                tool.check_checkpoint_unchanged(path, before, digest)


class ForwardSummaryTests(unittest.TestCase):
    def test_supplied_values_stay_in_separate_summaries(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest('NumPy is required for the output-difference calculation')
        # These are invented counters with a known mean, not measured durations.
        # Exercise reporting only; no model, clock, result files or GPU are used.
        primary = [4.0, 2.0] * 100
        memory = {'peak_allocated_bytes': 10, 'peak_reserved_bytes': 20}
        first = np.array([[1.0, 10.0]])
        last = np.array([[2.0, 6.0]])
        for events in ([], [9.0] * 200):
            with self.subTest(has_supplement=bool(events)):
                result = tool.summarize_forward_passes(primary, events, memory, first, last)
                self.assertEqual(result['warmup_calls'], 50)
                self.assertEqual(result['primary_timed_calls'], 200)
                self.assertEqual(result['primary_wall_ms_raw_in_order'], primary)
                self.assertEqual(result['primary_wall_summary']['n'], 200)
                self.assertEqual(result['primary_wall_summary']['mean_ms'], 3)
                self.assertEqual(result['supplemental_cuda_event_ms_raw_in_order'], events)
                self.assertTrue(result['supplemental_event_pass_excluded_from_primary_timing'])
                if events:
                    self.assertEqual(result['supplemental_cuda_event_summary']['mean_ms'], 9)
                else:
                    self.assertIsNone(result['supplemental_cuda_event_summary'])
                self.assertEqual(result['timed_peak_memory'], memory)
                self.assertEqual(result['first_last_timed_output_max_abs_delta'], 4)


if __name__ == '__main__':
    unittest.main()
