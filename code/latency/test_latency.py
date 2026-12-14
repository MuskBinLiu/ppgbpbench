"""Pure stdlib protocol tests; no torch, dataset, checkpoint or CUDA access."""
import importlib.util
import ast
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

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

    def test_ring_builder_is_defined_in_public_adapter(self):
        tree = ast.parse((HERE / 'ring_adapter.py').read_text(encoding='utf-8'))
        definitions = {node.name for node in tree.body if isinstance(node, ast.FunctionDef)}
        self.assertIn('build_ringbp', definitions)

    def test_shared_factory_dispatch_for_all_configured_models(self):
        models = tool.read_json(HERE / 'latency_plan.json')['models']
        shared = [m for m in models if m['builder'] == 'verified_A06_v2_factory']
        ring = [m for m in models if m['builder'] == 'isolated_ring_adapter']
        self.assertEqual(len(shared), 24)
        self.assertEqual([m['model_key'] for m in ring], ['ringbp_ppg_only'])

        # Build the expected names from the public model keys, independently of the
        # model_config names consumed by the runner. iTransformer has a distinct builder.
        aliases = {'tsl_itransformer': 'tsl_itransformer_patch'}
        constructors = {aliases.get(m['model_key'], m['model_key']): object() for m in shared}

        def build(name, params):
            return constructors[name], params

        factories = SimpleNamespace(build_model_registry=lambda: SimpleNamespace(build=build))
        with patch.dict(sys.modules, {'training.factories': factories}):
            for record in shared:
                with self.subTest(model=record['model_key']):
                    model, config = tool.build_latency_model(record, ring_deps=None)
                    constructor, received = model
                    expected_name = aliases.get(record['model_key'], record['model_key'])
                    self.assertIs(constructor, constructors[expected_name])
                    self.assertEqual(received, record['model_config']['params'])
                    self.assertIsNot(received, record['model_config']['params'])
                    self.assertEqual(config, record['model_config'])
            # The lookup must fail before weights can be applied to a model.
            unknown = dict(shared[0], model_config={'name': 'missing_synthetic_builder'})
            with self.assertRaises(KeyError):
                tool.build_latency_model(unknown, ring_deps=None)

    def test_isolated_ring_dispatch_uses_its_own_configuration(self):
        models = tool.read_json(HERE / 'latency_plan.json')['models']
        ring = next(m for m in models if m['model_key'] == 'ringbp_ppg_only')
        with tempfile.TemporaryDirectory() as temp:
            package = Path(temp)
            # JSON is a subset of YAML. The stand-in adapter consumes its parameter
            # so we can also check that the checkpoint comparison retains the original.
            expected = {'name': 'toy_ring', 'params': {'width': 3}}
            (package / ring['config_file']).write_text(json.dumps({'model': expected}), encoding='utf-8')
            (package / 'ring_adapter.py').write_text(
                "def build_ringbp(params):\n    return ('toy_ring', params.pop('width'))\n",
                encoding='utf-8',
            )
            ring_deps = str(package / 'optional-ring-deps')
            with patch.object(tool, 'HERE', package), patch.object(sys, 'path', sys.path.copy()), patch.dict(sys.modules, {
                'yaml': SimpleNamespace(safe_load=json.loads), 'training.factories': None,
            }):
                for dependency_dir in (None, ring_deps):
                    with self.subTest(extra_dependencies=dependency_dir is not None):
                        model, config = tool.build_latency_model(ring, ring_deps=dependency_dir)
                        self.assertEqual(model, ('toy_ring', 3))
                        self.assertEqual(config, expected)
                self.assertEqual(sys.path[0], ring_deps)

    def test_shared_factory_names_in_pinned_external_source(self):
        source_path = HERE / 'external_implementation/src/training/factories.py'
        if not source_path.is_file():
            self.skipTest('Exact external implementation snapshot excluded; real factory-source binding is an external prerequisite')
        inventory = tool.read_json(HERE.parents[1] / 'prerequisites/implementation_snapshot_files.json')
        hashes = [item['sha256'] for item in inventory['files']
                  if item['path'] == 'code_snapshot/src/training/factories.py']
        self.assertEqual([tool.sha256(source_path)], hashes)
        source_factory = source_path.read_text(encoding='utf-8')
        plan = json.loads((HERE / 'latency_plan.json').read_text())
        for model in plan['models']:
            if model['builder'] == 'verified_A06_v2_factory':
                self.assertIn('registry.register("' + model['model_config']['name'] + '"', source_factory)


class SnapshotBindingTests(unittest.TestCase):
    def test_snapshot_verification_binds_manifest_source_and_ring_dependency(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            # Stand-ins are plain text, never imported or run. A manifest and
            # a separate Ring dependency pin both refer to the same fixture.
            stage = root / 'snapshot'
            stage.mkdir()
            asset = stage / 'fixture.txt'
            asset.write_bytes(b'invented fixture')
            asset_digest = hashlib.sha256(asset.read_bytes()).hexdigest()
            manifest = stage / 'snapshot_manifest.json'
            manifest.write_text(json.dumps({'files': [{'path': asset.name, 'sha256': asset_digest}]}),
                                encoding='utf-8')
            plan = {
                'expected_stage_snapshot_manifest_sha256': hashlib.sha256(manifest.read_bytes()).hexdigest(),
                'ring_shared_dependency': {'stage_relative_path': asset.name, 'sha256': asset_digest},
            }
            (root / 'latency_package_manifest.json').write_text('{"files": []}', encoding='utf-8')

            with patch.object(tool, 'HERE', root):
                receipt = tool.verify_package(stage, plan)
                self.assertTrue(receipt['all_manifest_file_hashes_verified'])
                wrong_ring = dict(plan, ring_shared_dependency={
                    'stage_relative_path': asset.name, 'sha256': '0' * 64,
                })
                with self.assertRaisesRegex(ValueError, 'Ring shared temporal trunk'):
                    tool.verify_package(stage, wrong_ring)
                asset.write_bytes(b'changed fixture')
                with self.assertRaisesRegex(ValueError, 'Frozen source package changed'):
                    tool.verify_package(stage, plan)
                manifest.write_text('{"files": []}', encoding='utf-8')
                with self.assertRaisesRegex(ValueError, 'snapshot manifest'):
                    tool.verify_package(stage, plan)


class CandidatePortabilityChecks(unittest.TestCase):
    """Execute the parent CLI with synthetic plans and a mocked child process."""

    def setup_paths(self, root):
        stage, allowed = root / 'external_snapshot', root / 'allowed'
        stage.mkdir();allowed.mkdir()
        plan = {'models': [{'model_key': 'synthetic'}], 'protocol': {}, 'interpretation': 'synthetic_failure_control',
                'remote_stage_default': str(stage), 'ring_runtime_deps_default': str(root)}
        return stage, allowed, plan

    def test_nondefault_allowed_root_is_forwarded_to_actual_parent_child_argv(self):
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
