"""Pure stdlib protocol tests; no torch, dataset, checkpoint or CUDA access."""
import importlib.util
import ast
import json
from pathlib import Path
import unittest

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('latency_tool', HERE / 'run_unified_latency.py')
tool = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tool)


class ProtocolTests(unittest.TestCase):
    def test_summary(self):
        result = tool.summarize([1, 2, 3, 4])
        self.assertEqual(result['mean_ms'], 2.5)
        self.assertEqual(result['median_ms'], 2.5)
        self.assertAlmostEqual(result['p10_ms_linear'], 1.3)
        self.assertAlmostEqual(result['p90_ms_linear'], 3.7)
        self.assertAlmostEqual(result['p95_ms_linear'], 3.85)
        self.assertAlmostEqual(result['sample_SD_ms_ddof1'], (5 / 3) ** .5)

    def test_invalid_timings(self):
        for values in [[], [1], [0, 1], [-1, 2], [float('nan'), 1], [float('inf'), 2]]:
            with self.assertRaises(ValueError):
                tool.summarize(values)

    def test_model_selection(self):
        plan = {'models': [{'model_key': 'a'}, {'model_key': 'b'}]}
        self.assertEqual(tool.selected_models(plan, 'b,a'), [{'model_key': 'b'}, {'model_key': 'a'}])
        for names in ['a,a', 'missing']:
            with self.assertRaises(ValueError):
                tool.selected_models(plan, names)

    def test_strict_prefix_policy(self):
        with self.assertRaises(ValueError):
            tool.normalize_state_keys({'module.a': 1})
        self.assertEqual(tool.normalize_state_keys({'module.a': 1}, True), ({'a': 1}, True))
        with self.assertRaises(ValueError):
            tool.normalize_state_keys({'module.a': 1, 'b': 2}, True)

    def test_fixed_25_model_plan(self):
        plan = json.loads((HERE / 'latency_plan.json').read_text())
        self.assertEqual(len(plan['models']), 25)
        self.assertEqual(len({m['model_key'] for m in plan['models']}), 25)
        self.assertEqual(plan['protocol']['warmup_forward_calls'], 50)
        self.assertEqual(plan['protocol']['primary_timed_forward_calls'], 200)
        self.assertEqual(plan['protocol']['shape'], [1, 1, 1000])
        self.assertFalse(plan['protocol']['autocast'])
        self.assertIn('p95_linear', plan['protocol']['statistics'])
        self.assertTrue(all(m['checkpoint'].endswith('/best.pt') for m in plan['models']))
        self.assertTrue(all(len(m['expected_checkpoint_sha256']) == 64 for m in plan['models']))

    def test_ring_builder_and_shared_factory_names(self):
        definitions = {node.name for node in ast.walk(ast.parse((HERE / 'ring_adapter.py').read_text(encoding='utf-8'))) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))}
        self.assertIn('build_ringbp', definitions)
        source_path = HERE / 'external_implementation/src/training/factories.py'
        if not source_path.is_file():
            self.skipTest('Exact external implementation snapshot excluded; real factory-source binding is an external prerequisite')
        source_factory = source_path.read_text(encoding='utf-8')
        plan = json.loads((HERE / 'latency_plan.json').read_text())
        for model in plan['models']:
            if model['builder'] == 'verified_A06_v2_factory':
                self.assertIn('registry.register("' + model['model_config']['name'] + '"', source_factory)



class CandidatePortabilityChecks(unittest.TestCase):
    """Execute the parent CLI with synthetic plans and a mocked child process."""
    def setup_paths(self, root):
        stage, allowed = root / 'external_snapshot', root / 'allowed'
        stage.mkdir();allowed.mkdir()
        plan = {'models': [{'model_key': 'synthetic'}], 'protocol': {}, 'interpretation': 'synthetic_failure_control',
                'remote_stage_default': str(stage), 'ring_runtime_deps_default': str(root)}
        return stage, allowed, plan

    def test_nondefault_allowed_root_is_forwarded_to_actual_parent_child_argv(self):
        import tempfile
        from types import SimpleNamespace
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as temp:
            stage, allowed, plan = self.setup_paths(Path(temp))
            output = allowed / 'latency_synthetic'
            argv = ['latency', '--stage', str(stage), '--output-dir', str(output), '--allowed-output-root', str(allowed)]
            with patch.object(tool.sys, 'argv', argv), patch.object(tool, 'read_json', return_value=plan), \
                 patch.object(tool, 'verify_package', return_value={'synthetic_only': True}), \
                 patch.object(tool.subprocess, 'run', return_value=SimpleNamespace(returncode=1)) as child:
                self.assertEqual(tool.main(), 1)  # No fake model result is promoted to success.
            command = child.call_args.args[0]
            self.assertEqual(command[command.index('--allowed-output-root') + 1], str(allowed))
            self.assertEqual(command[command.index('--output-dir') + 1], str(output))
            self.assertEqual(command[command.index('--child-model') + 1], 'synthetic')

    def test_nondefault_allowed_root_rejects_output_outside_parent_before_child(self):
        import tempfile
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as temp:
            stage, allowed, plan = self.setup_paths(Path(temp))
            output = Path(temp) / 'latency_outside'
            argv = ['latency', '--stage', str(stage), '--output-dir', str(output), '--allowed-output-root', str(allowed)]
            with patch.object(tool.sys, 'argv', argv), patch.object(tool, 'read_json', return_value=plan), \
                 patch.object(tool, 'verify_package', return_value={'synthetic_only': True}), \
                 patch.object(tool.subprocess, 'run') as child:
                with self.assertRaises(ValueError):tool.main()
            child.assert_not_called()
            self.assertFalse(output.exists())

if __name__ == '__main__':
    unittest.main()
