"""Unified latency on authenticated best checkpoints; no training/source edits.

Stdlib import/--describe-only is safe without CUDA. Runtime requires one GPU
explicitly assigned by the root agent. Each model runs in a fresh subprocess.
"""
from __future__ import annotations
import argparse
import collections
import datetime as dt
import gc
import hashlib
import importlib.metadata
import importlib.util
import json
import math
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time
import traceback

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
OUTPUT_PREFIX = str(Path.cwd() / "latency_outputs") + os.sep


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_new(path, value):
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def summarize(values):
    values = sorted(float(v) for v in values)
    if len(values) < 2 or any(not math.isfinite(v) or v <= 0 for v in values):
        raise ValueError('Require at least two finite positive timing values')
    def percentile(fraction):
        index = fraction * (len(values) - 1)
        lo, hi = math.floor(index), math.ceil(index)
        return values[lo] + (values[hi] - values[lo]) * (index - lo)
    return {'n': len(values), 'mean_ms': statistics.mean(values), 'sample_SD_ms_ddof1': statistics.stdev(values),
            'median_ms': statistics.median(values), 'p10_ms_linear': percentile(.1), 'p90_ms_linear': percentile(.9), 'p95_ms_linear': percentile(.95),
            'min_ms': values[0], 'max_ms': values[-1]}


def selected_models(plan, requested):
    names = requested.split(',') if requested else [m['model_key'] for m in plan['models']]
    if len(names) != len(set(names)):
        raise ValueError('Duplicate requested model')
    result = [next((m for m in plan['models'] if m['model_key'] == name), None) for name in names]
    if not names or None in result:
        raise ValueError('Unknown or empty model selection')
    return result


def normalize_state_keys(state, allowed=False):
    keys = list(state)
    if keys and all(k.startswith('module.') for k in keys):
        if not allowed:
            raise ValueError('Uniform module prefix is not approved in this manifest')
        return {k[7:]: value for k, value in state.items()}, True
    if any(k.startswith('module.') for k in keys):
        raise ValueError('Mixed module prefixes cannot be silently remapped')
    return state, False


def verify_package(stage, plan):
    manifest = read_json(HERE / 'latency_package_manifest.json')
    for item in manifest['files']:
        path = HERE / item['path']
        if Path(item['path']).is_absolute() or '..' in Path(item['path']).parts or sha256(path) != item['sha256']:
            raise ValueError('Latency package changed: ' + item['path'])
    stage = Path(stage)
    manifest_path = stage / 'snapshot_manifest.json'
    if sha256(manifest_path) != plan['expected_stage_snapshot_manifest_sha256']:
        raise ValueError('A06-v2 snapshot manifest is not the prepared version')
    for item in read_json(manifest_path)['files']:
        path = stage / item['path']
        if Path(item['path']).is_absolute() or '..' in Path(item['path']).parts or sha256(path) != item['sha256']:
            raise ValueError('Frozen source package changed: ' + item['path'])
    dependency = plan['ring_shared_dependency']
    if sha256(stage / dependency['stage_relative_path']) != dependency['sha256']:
        raise ValueError('Ring shared temporal trunk differs from original reconstruction')
    return {'latency_package_manifest_sha256': sha256(HERE / 'latency_package_manifest.json'),
            'source_snapshot_manifest_sha256': sha256(manifest_path), 'all_manifest_file_hashes_verified': True}


def state_digest(state):
    digest = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        cpu = tensor.detach().cpu().contiguous()
        digest.update(json.dumps([name, str(cpu.dtype), list(cpu.shape)], separators=(',', ':')).encode())
        digest.update(cpu.numpy().tobytes())
    return digest.hexdigest()


def versions():
    result = {}
    for name in ['torch', 'torchvision', 'numpy', 'pandas', 'scipy', 'einops', 'reformer-pytorch', 'PyYAML', 'mamba-ssm', 'causal-conv1d']:
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result[name] = None
    return result


def nvidia_snapshot():
    target = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    command = ['nvidia-smi', '--id=' + target, '--query-gpu=uuid,name,driver_version,pci.bus_id,memory.total,memory.used,utilization.gpu,temperature.gpu,power.draw,clocks.sm,clocks.mem', '--format=csv,noheader,nounits']
    try:
        process = subprocess.run(command, capture_output=True, text=True, timeout=10)
        return {'command': command, 'exit_code': process.returncode, 'stdout': process.stdout.strip(), 'stderr': process.stderr.strip()}
    except (OSError, subprocess.TimeoutExpired) as error:
        return {'unavailable': type(error).__name__}


def environment(torch):
    props = torch.cuda.get_device_properties(0)
    return {'python': sys.version, 'python_executable': sys.executable, 'platform': platform.platform(),
            'package_versions': versions(), 'torch_version_runtime': torch.__version__, 'torch_module_file': torch.__file__, 'torch_cuda': torch.version.cuda,
            'cudnn_version': torch.backends.cudnn.version(), 'gpu_name': props.name,
            'gpu_uuid_if_available': str(getattr(props, 'uuid', 'unavailable')),
            'gpu_total_memory_bytes': props.total_memory, 'compute_capability': [props.major, props.minor],
            'CUDA_VISIBLE_DEVICES': os.environ.get('CUDA_VISIBLE_DEVICES'), 'logical_device': 'cuda:0',
            'OMP_NUM_THREADS': os.environ.get('OMP_NUM_THREADS'), 'MKL_NUM_THREADS': os.environ.get('MKL_NUM_THREADS'),
            'PYTHONHASHSEED': os.environ.get('PYTHONHASHSEED'), 'torch_threads': torch.get_num_threads(),
            'torch_interop_threads': torch.get_num_interop_threads(),
            'cudnn_enabled': torch.backends.cudnn.enabled, 'cudnn_benchmark': torch.backends.cudnn.benchmark,
            'cudnn_deterministic': torch.backends.cudnn.deterministic,
            'cuda_matmul_allow_tf32': torch.backends.cuda.matmul.allow_tf32,
            'cudnn_allow_tf32': torch.backends.cudnn.allow_tf32,
            'float32_matmul_precision': torch.get_float32_matmul_precision(),
            'deterministic_algorithms_enabled': torch.are_deterministic_algorithms_enabled(),
            'autocast_enabled': torch.is_autocast_enabled(), 'CUBLAS_WORKSPACE_CONFIG': os.environ.get('CUBLAS_WORKSPACE_CONFIG'),
            'CUDA_MODULE_LOADING': os.environ.get('CUDA_MODULE_LOADING'), 'nvidia_smi': nvidia_snapshot()}


def non_state_index_digest(model):
    values = []
    for module_name, module in model.named_modules():
        for key, value in vars(module).items():
            if any(term in key.lower() for term in ['index', 'indice', 'mode_select']):
                if isinstance(value, (str, int, float, bool, list, tuple)):
                    try:
                        encoded = json.dumps(value, sort_keys=True, allow_nan=False)
                    except (TypeError, ValueError):
                        continue
                    values.append([module_name, key, encoded])
    return hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()


def build_latency_model(record, ring_deps):
    """Construct the model and return the config to compare with the checkpoint."""
    if record['builder'] == 'isolated_ring_adapter':
        # The child has already imported the common torch before adding optional Ring dependencies.
        if ring_deps:
            sys.path.insert(0, ring_deps)
        import yaml
        config = yaml.safe_load((HERE / record['config_file']).read_text(encoding='utf-8'))
        model_config = config['model']
        spec = importlib.util.spec_from_file_location('_latency_original_ring_adapter', HERE / 'ring_adapter.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        model = module.build_ringbp(dict(model_config.get('params', {})))
    else:
        model_config = record['model_config']
        from training.factories import build_model_registry
        model = build_model_registry().build(model_config['name'], dict(model_config.get('params', {})))
    return model, model_config


def load_verified_model(torch, record, ring_deps):
    """Bind checkpoint bytes, architecture and weights on CPU before device transfer."""
    checkpoint_path = Path(record['checkpoint'])
    if sha256(checkpoint_path) != record['expected_checkpoint_sha256']:
        raise ValueError('Checkpoint SHA does not match prepared historical best')
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    if checkpoint.get('epoch') != record['expected_epoch']:
        raise ValueError('Checkpoint epoch differs from evidence')
    model, model_config = build_latency_model(record, ring_deps)
    if checkpoint.get('config', {}).get('model') != model_config:
        raise ValueError('Embedded model config differs from prepared original config')
    state = checkpoint.get('model_state_dict')
    if state is None:
        raise ValueError('Expected explicit model_state_dict; no fallback or partial loading')
    state, stripped = normalize_state_keys(state, record['uniform_module_prefix_strip_allowed'])
    incompatible = model.load_state_dict(state, strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise ValueError('Strict state loading returned incompatible keys')
    parameter_count = sum(p.numel() for p in model.parameters())
    if record.get('expected_parameter_count') is not None and parameter_count != record['expected_parameter_count']:
        raise ValueError('Parameter count differs from corrected architecture receipt')
    load_info = {'strict': True, 'uniform_module_prefix_stripped': stripped,
                 'checkpoint_sha256': record['expected_checkpoint_sha256']}
    return model, parameter_count, load_info


def check_checkpoint_unchanged(path, before_stat, expected_digest):
    after_stat = path.stat()
    if ((before_stat.st_size, before_stat.st_mtime_ns) != (after_stat.st_size, after_stat.st_mtime_ns)
            or sha256(path) != expected_digest):
        raise ValueError('Checkpoint file changed during measurement')


def check_model_parameters(torch, model):
    if any(p.dtype != torch.float32 for p in model.parameters() if p.is_floating_point()):
        raise ValueError('Model floating parameters are not float32')
    if not all(bool(torch.isfinite(p).all().item()) for p in model.parameters() if p.is_floating_point() or p.is_complex()):
        raise ValueError('Nonfinite model parameter')


def check_state_after_forwards(model, before_state):
    """Reject changed parameters or registered buffers and record index metadata."""
    after_state = state_digest(model.state_dict())
    after_indices = non_state_index_digest(model)
    if before_state != after_state:
        raise ValueError('Evaluation changed model parameters or registered buffers')
    return after_state, after_indices


def make_cpu_input(torch, seed):
    """Create the same float32 input bytes for each model without using the global RNG."""
    generator = torch.Generator(device='cpu').manual_seed(seed)
    tensor = torch.randn((1, 1, 1000), device='cpu', dtype=torch.float32, generator=generator)
    return tensor, hashlib.sha256(tensor.numpy().tobytes()).hexdigest()


def run_forward_passes(torch, model, prepared_input, *, include_cuda_events):
    """Run the three measurement phases on the already prepared model and input."""
    first_output = last_output = None
    primary_ms, gpu_ms = [], []
    with torch.no_grad():
        # All input/model transfer and validity checks precede primary timing.
        for _ in range(50):
            output = model(prepared_input)
            if tuple(output.shape) != (1, 2) or not bool(torch.isfinite(output).all().item()):
                raise ValueError('Invalid warmup output shape or values')
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(0)
        for repetition in range(200):
            torch.cuda.synchronize()
            start = time.perf_counter_ns()
            output = model(prepared_input)
            torch.cuda.synchronize()
            elapsed = (time.perf_counter_ns() - start) / 1e6
            primary_ms.append(elapsed)
            # Host transfer/finite checks are outside the synchronized timer.
            if tuple(output.shape) != (1, 2) or not bool(torch.isfinite(output).all().item()):
                raise ValueError('Invalid timed output shape or values')
            if repetition == 0:
                first_output = output.detach().cpu().numpy().copy()
            last_output = output.detach().cpu().numpy().copy()
        primary_memory = {'peak_allocated_bytes': torch.cuda.max_memory_allocated(0), 'peak_reserved_bytes': torch.cuda.max_memory_reserved(0)}
        # Optional event measurements run separately after primary wall timing.
        if include_cuda_events:
            event_pairs = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(200)]
            for first, last in event_pairs:
                torch.cuda.synchronize()
                first.record()
                output = model(prepared_input)
                last.record()
                torch.cuda.synchronize()
                gpu_ms.append(float(first.elapsed_time(last)))
                if tuple(output.shape) != (1, 2) or not bool(torch.isfinite(output).all().item()):
                    raise ValueError('Invalid supplemental-event output')
    return primary_ms, gpu_ms, primary_memory, first_output, last_output


def summarize_forward_passes(primary_ms, gpu_ms, primary_memory, first_output, last_output):
    """Summarize one completed run, keeping the two timing methods separate."""
    import numpy as np
    return {
        'warmup_calls': 50, 'primary_timed_calls': 200,
        'primary_wall_ms_raw_in_order': primary_ms, 'primary_wall_summary': summarize(primary_ms),
        'supplemental_cuda_event_ms_raw_in_order': gpu_ms,
        'supplemental_cuda_event_summary': summarize(gpu_ms) if gpu_ms else None,
        'supplemental_event_pass_excluded_from_primary_timing': True,
        'timed_peak_memory': primary_memory, 'all_outputs_finite_shape_1x2': True,
        'first_last_timed_output_max_abs_delta': float(np.max(np.abs(first_output - last_output))),
    }


def child(args, plan):
    record = selected_models(plan, args.child_model)[0]
    output_file = Path(args.output_dir) / (record['model_key'] + '_latency.json')
    result = {'model_key': record['model_key'], 'display_name': record['display_name'], 'status': 'starting',
              'created_utc': dt.datetime.now(dt.timezone.utc).isoformat(), 'protocol': plan['protocol'],
              'binding': record, 'package': verify_package(args.stage, plan), 'source_files_modified': False}
    try:
        visible = os.environ.get('CUDA_VISIBLE_DEVICES', '')
        if not visible or ',' in visible or visible.strip() in {'-1', 'all'}:
            raise ValueError('Root must explicitly assign exactly one CUDA_VISIBLE_DEVICES GPU')
        if int(os.environ.get('WORLD_SIZE', '1')) != 1 or int(os.environ.get('RANK', '0')) != 0:
            raise ValueError('Latency protocol is one process, not distributed')
        import torch
        import numpy as np
        if torch.cuda.device_count() != 1:
            raise ValueError('Exactly one visible CUDA device is required')
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.manual_seed(42)
        torch.cuda.manual_seed_all(42)
        stage = Path(args.stage)
        sys.path.insert(0, str(stage / 'code_snapshot/Time-Series-Library'))
        sys.path.insert(0, str(stage / 'code_snapshot/src'))
        checkpoint_path = Path(record['checkpoint'])
        before_stat = checkpoint_path.stat()
        model, parameter_count, load_info = load_verified_model(torch, record, args.ring_deps)
        result['parameter_count'] = parameter_count
        result['numpy_version_runtime'] = np.__version__
        result['checkpoint_state_load'] = load_info
        gc.collect()
        model = model.float().to('cuda:0').eval()
        check_model_parameters(torch, model)
        cpu_input, result['input_sha256'] = make_cpu_input(torch, plan['protocol']['input_seed'])
        prepared_input = cpu_input.to('cuda:0')
        torch.cuda.synchronize()
        result['environment_before'] = environment(torch)
        before_state = state_digest(model.state_dict())
        before_indices = non_state_index_digest(model)
        primary_ms, gpu_ms, primary_memory, first_output, last_output = run_forward_passes(
            torch, model, prepared_input, include_cuda_events=not args.no_cuda_event_supplement)
        after_state, after_indices = check_state_after_forwards(model, before_state)
        check_checkpoint_unchanged(checkpoint_path, before_stat, record['expected_checkpoint_sha256'])
        result.update({'status': 'complete',
                       **summarize_forward_passes(primary_ms, gpu_ms, primary_memory, first_output, last_output),
                       'registered_model_state_sha256_before': before_state, 'registered_model_state_sha256_after': after_state,
                       'non_state_index_digest_before': before_indices, 'non_state_index_digest_after': after_indices,
                       'model_state_unchanged': True, 'checkpoint_file_unchanged': True,
                       'environment_after': environment(torch), 'package_after': verify_package(args.stage, plan),
                       'interpretation': plan['interpretation']})
        del model, prepared_input
        gc.collect()
        torch.cuda.empty_cache()
    except Exception as error:
        result.update({'status': 'failed', 'error_type': type(error).__name__, 'error': str(error), 'traceback': traceback.format_exc()})
    result['finished_utc'] = dt.datetime.now(dt.timezone.utc).isoformat()
    write_new(output_file, result)
    print(json.dumps({'model': record['model_key'], 'status': result['status']}, allow_nan=False), flush=True)
    return 0 if result['status'] == 'complete' else 1


REPORT_STATISTICS = ('mean_ms', 'sample_SD_ms_ddof1', 'median_ms', 'p10_ms_linear',
                     'p90_ms_linear', 'p95_ms_linear', 'n')


def read_child_result(path, model_key, returncode):
    """Keep a failed child in the comparison, even if it left an unusable file."""
    failure = {'model_key': model_key, 'status': 'failed', 'exit_code': returncode}
    try:
        row = read_json(path)
    except (FileNotFoundError, json.JSONDecodeError, UnicodeDecodeError):
        return dict(failure, error='Child exited without a readable result record')
    if not isinstance(row, dict) or row.get('model_key') != model_key:
        return dict(failure, error='Child result does not identify the requested model')
    if row.get('status') == 'failed':
        return row
    if returncode != 0 or row.get('status') != 'complete':
        return dict(failure, error='Child exit code and result do not confirm completion')
    # Validate the inputs to the cross-model checks and CSV before counting
    # this record as complete. A damaged child must not prevent its peers
    # from appearing in the report.
    required_blocks = {
        'binding': ('expected_checkpoint_sha256',),
        'primary_wall_summary': REPORT_STATISTICS,
        'environment_before': ('torch_version_runtime', 'CUDA_VISIBLE_DEVICES', 'torch_threads',
                               'torch_interop_threads', 'cudnn_benchmark', 'cudnn_deterministic',
                               'cuda_matmul_allow_tf32', 'cudnn_allow_tf32', 'autocast_enabled'),
    }
    for block, fields in required_blocks.items():
        data = row.get(block)
        if not isinstance(data, dict) or any(field not in data for field in fields):
            return dict(failure, error='Incomplete child result field: ' + block)
    env = row['environment_before']
    context = (row.get('input_sha256'), row.get('numpy_version_runtime'),
               env['torch_version_runtime'], env['CUDA_VISIBLE_DEVICES'])
    if not all(isinstance(value, str) and value for value in context):
        return dict(failure, error='Incomplete child comparison context')
    if not isinstance(row.get('primary_wall_ms_raw_in_order'), list):
        return dict(failure, error='Missing primary timing series')
    if 'display_name' not in row or 'parameter_count' not in row:
        return dict(failure, error='Missing model description or parameter count')
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', type=Path)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--allowed-output-root', type=Path, default=Path.cwd() / 'latency_outputs')
    parser.add_argument('--ring-deps')
    parser.add_argument('--models', help='Explicit subset; default all 25; failures are retained, never filled with old values')
    parser.add_argument('--describe-only', action='store_true')
    parser.add_argument('--no-cuda-event-supplement', action='store_true')
    parser.add_argument('--child-model', help=argparse.SUPPRESS)
    args = parser.parse_args()
    plan = read_json(HERE / 'latency_plan.json')
    args.stage = args.stage or Path(plan['remote_stage_default'])
    args.ring_deps = args.ring_deps or plan['ring_runtime_deps_default']
    selected = selected_models(plan, args.models)
    verified = verify_package(args.stage, plan)
    if args.describe_only:
        print(json.dumps({'status': 'described_not_executed', 'models': selected, 'protocol': plan['protocol'], 'package': verified}, indent=2))
        return 0
    if args.output_dir is None:
        raise ValueError('--output-dir must name a new latency result directory')
    output = args.output_dir.resolve()
    if Path(args.allowed_output_root).resolve() not in output.parents or 'latency' not in output.name.lower():
        raise ValueError('Output must be a new latency-named directory within the isolated revision result root')
    if output == args.stage.resolve() or args.stage.resolve() in output.parents or output in args.stage.resolve().parents:
        raise ValueError('Output must not overlap the immutable source package')
    if args.child_model:
        return child(args, plan)
    output.mkdir(exist_ok=False, parents=True)
    write_new(output / 'latency_started.json', {'protocol': plan['protocol'], 'package': verified, 'selected_models': [m['model_key'] for m in selected], 'created_utc': dt.datetime.now(dt.timezone.utc).isoformat(), 'old_latency_values_imported': False})
    rows = []
    for record in selected:
        command = [sys.executable, '-u', str(Path(__file__).resolve()), '--stage', str(args.stage), '--output-dir', str(output), '--allowed-output-root', str(args.allowed_output_root), '--ring-deps', args.ring_deps, '--child-model', record['model_key']]
        if args.no_cuda_event_supplement:
            command.append('--no-cuda-event-supplement')
        environment_variables = dict(os.environ)
        environment_variables.update({'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'PYTHONHASHSEED': '42', 'PYTHONDONTWRITEBYTECODE': '1'})
        process = subprocess.run(command, env=environment_variables)
        path = output / (record['model_key'] + '_latency.json')
        rows.append(read_child_result(path, record['model_key'], process.returncode))
    successful = [r for r in rows if r['status'] == 'complete']
    comparability = {
        'identical_input_bytes_for_completed_models': len({r['input_sha256'] for r in successful}) == 1,
        'same_runtime_torch_for_completed_models': len({r['environment_before']['torch_version_runtime'] for r in successful}) == 1,
        'same_runtime_numpy_for_completed_models': len({r['numpy_version_runtime'] for r in successful}) == 1,
        'same_visible_GPU_for_completed_models': len({r['environment_before']['CUDA_VISIBLE_DEVICES'] for r in successful}) == 1,
        'all_primary_counts_200': all(len(r['primary_wall_ms_raw_in_order']) == 200 for r in successful),
        'all_flags_and_threads_match_protocol': all(r['environment_before']['torch_threads'] == 1
            and r['environment_before']['torch_interop_threads'] == 1
            and r['environment_before']['cudnn_benchmark'] is False
            and r['environment_before']['cudnn_deterministic'] is False
            and r['environment_before']['cuda_matmul_allow_tf32'] is False
            and r['environment_before']['cudnn_allow_tf32'] is False
            and r['environment_before']['autocast_enabled'] is False for r in successful),
    }
    complete = len(successful) == len(rows) and all(comparability.values())
    write_new(output / 'latency_summary.json', {'status': 'complete' if complete else 'partial_failure_or_context_difference', 'selected_models': len(selected), 'completed_models': len(successful), 'comparability_checks': comparability, 'models': rows, 'old_latency_values_imported': False, 'interpretation': plan['interpretation']})
    import csv
    with (output / 'latency_summary.csv').open('x', encoding='utf-8', newline='') as stream:
        fields = ['model_key', 'display_name', 'status', 'parameter_count', *REPORT_STATISTICS, 'checkpoint_sha256']
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            values = {k: row.get(k, '') for k in ['model_key', 'display_name', 'status', 'parameter_count']}
            if row['status'] == 'complete':
                values.update(row['primary_wall_summary'])
            values = {k: v for k, v in values.items() if k in fields}
            values['checkpoint_sha256'] = row.get('binding', {}).get('expected_checkpoint_sha256', '')
            writer.writerow(values)
    return 0 if complete else 1


if __name__ == '__main__':
    raise SystemExit(main())
