"""New true-patient A06v3 pins and generic, CPU-only statistical primitives.

No model scores are read by importing this module. Old case/S630 statistics and
constants are deliberately not imported.
"""
from __future__ import annotations
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import numpy as np

PINS = {
    'queue': '6c4f1fa783f7e7447508845770610a12f5c846ab17f33a0fff7f42e469ac033e',
    'package_manifest': 'd361ec294c348971dc9769090b589de14d8b3024e3437d50ad57ace91402ebe1',
    'identity_manifest': 'ace092189cf0978110a5748fd36aae4550ceb8817f761637625fbbe6a352d00e',
    'preflight': 'ce246d57af352d3d61c0a04fb249741bec8b26d3be04493991d7ea2fceaa32a9',
}
MODELS = ('resnet1d8', 'vit1d', 'itransformer_p20', 'film')
SEEDS = (42, 43, 44)
N_PATIENTS, N_CASES, N_WINDOWS, FULL_TEST_WINDOWS = 641, 664, 199740, 798958
CONSTANTS = (118.0680733961999, 64.06125245779451)
B, BOOTSTRAP_SEED = 2000, 20261127


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text('utf-8-sig'))


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1048576), b''):
            digest.update(block)
    return digest.hexdigest()


def safe_relative(value):
    path = PurePosixPath(value)
    require(path.parts and not path.is_absolute() and '..' not in path.parts and ':' not in value and '\\' not in value, 'Unsafe relative artifact path')
    return path


def validate_campaign(stage):
    stage = Path(stage).resolve()
    require(sha(stage / 'queue.json') == PINS['queue'] and sha(stage / 'package_manifest.json') == PINS['package_manifest'], 'Unregistered true-patient v3 campaign')
    queue, manifest = read(stage / 'queue.json'), read(stage / 'package_manifest.json')
    require(queue['identity_manifest_sha256'] == PINS['identity_manifest'] and sha(stage / 'identity/identity_manifest.json') == PINS['identity_manifest'], 'V3 true-patient identity changed')
    for row in manifest['files']:
        path = stage.joinpath(*safe_relative(row['path']).parts)
        require(sha(path) == row['sha256'] and path.stat().st_size == row['bytes'], 'Frozen v3 package input changed: ' + row['path'])
    require(queue['new_fits'] == 12 and queue['split_seed'] == 42 and len(queue['jobs']) == 12 and queue['test_stride'] == 4, 'V3 fitting scope differs')
    require([(j['model'], j['optimization_seed']) for j in queue['jobs']] == [(m, s) for m in MODELS for s in SEEDS], 'All4models x3 new fits required')
    for job in queue['jobs']:
        require(sha(stage / job['config']) == job['config_sha256'], 'V3 configuration changed')
        config = read(stage / job['config'])
        require(config['seed'] == job['optimization_seed'] and config['training']['auto_resume'] is False and config['evaluation']['final_datasets'] == [], 'V3 seed/resume/test-selection boundary changed')
        require(config['_revision']['initialization'] == 'from_scratch' and config['_revision']['historical_weight_reuse'] is False, 'Legacy weights cannot count as v3 repeats')
    return queue


def validate_preflight(path):
    require(sha(path) == PINS['preflight'], 'Actual full v3 preflight SHA differs')
    value = read(path)
    require(value['schema'] == 'ppgbpbench.A06-true-patient-preflight.v3' and value['status'] == 'passed', 'Actual completed v3 preflight required')
    require(value['queue_sha256'] == PINS['queue'] and value['package_manifest_sha256'] == PINS['package_manifest'] and value['identity_manifest_sha256'] == PINS['identity_manifest'], 'V3 preflight lineage differs')
    require(value['partitions'] == {'train': {'windows': 2827813, 'patients': 2242, 'cases': 2319}, 'val': {'windows': 399448, 'patients': 320, 'cases': 335}, 'test': {'windows': FULL_TEST_WINDOWS, 'patients': N_PATIENTS, 'cases': N_CASES}}, 'V3 patient/case/window cohort differs')
    require(value['test_subset'] == {'stride': 4, 'windows': N_WINDOWS, 'patients': N_PATIENTS} and all(x == 0 for x in value['true_patient_intersections'].values()), 'V3 test stride or true-patient split boundary differs')
    training = value['train_constant']
    require(training['training_only'] is True and training['windows'] == 2827813 and np.allclose(training['SBP_DBP_mean_mmHg'], CONSTANTS, rtol=0, atol=1e-10), 'New v3 train-only baseline constants differ')
    return value


def selected_complete_budget(values, maximum, patience):
    # Reconstruct early stopping from validation history. A truncated run
    # could otherwise look like a complete repeat with an unusually good epoch.
    require(bool(values) and 1 <= len(values) <= maximum, 'Missing/excess validation history')
    best, best_epoch, count, first_stop = math.inf, None, 0, None
    for epoch, value in enumerate(values, 1):
        require(math.isfinite(value), 'Nonfinite validation history')
        if value < best - .005:
            best, best_epoch, count = value, epoch, 0
        elif patience is not None:
            count += 1
        if patience is not None and count >= patience and first_stop is None:
            first_stop = epoch
    require(first_stop is None or first_stop == len(values), 'Fit continued beyond declared patience stop')
    require(len(values) == maximum or first_stop == len(values), 'Incomplete fit budget, not a completed repeat')
    return best_epoch, best


def v3_key_bytes(values):
    # Exactly the v3 score writer identity + target JSON, including newline.
    return (json.dumps(values, separators=(',', ':')) + '\n').encode('utf-8')


def patient_endpoints(counts, signed_sums, absolute_sums):
    counts = np.asarray(counts, dtype=np.float64)
    signed, absolute = np.asarray(signed_sums, dtype=np.float64), np.asarray(absolute_sums, dtype=np.float64)
    require(counts.ndim == 1 and signed.shape == absolute.shape == (len(counts), 2), 'One row per true patient, with2BP components required')
    require(np.isfinite(counts).all() and np.isfinite(signed).all() and np.isfinite(absolute).all() and (counts > 0).all(), 'Invalid patient sufficient statistics')
    require((absolute >= 0).all() and (np.abs(signed) <= absolute + 1e-7).all(), 'Signed/absolute error inconsistency')
    result = {}
    # For each patient, abs(mean error) measures error in their mean BP.
    # Mean(abs(error)) also counts window-level over- and underestimates that cancel.
    for metric, errors in [('patient_mean_BP_absolute_error', np.abs(signed / counts[:, None])), ('patient_macro_window_MAE', absolute / counts[:, None])]:
        result[metric] = np.column_stack([errors, errors.mean(axis=1)])
    return result


def shared_patient_weights(patients, draws=B, seed=BOOTSTRAP_SEED):
    # Each row gives the multiplicity of each patient in one bootstrap sample.
    # All fits use the same patient order and draws to preserve paired comparisons.
    require(len(patients) == len(set(patients)) and len(patients) >= 2, 'Unique actual-patient units required')
    value = np.random.default_rng(seed).multinomial(len(patients), np.full(len(patients), 1 / len(patients)), size=draws)
    return value, hashlib.sha256(value.astype('<i8').tobytes()).hexdigest()


def conditional_summary(patient_errors, weights):
    value = np.asarray(patient_errors, dtype=np.float64)
    require(value.ndim == 2 and value.shape[1] == 3 and value.shape[0] == weights.shape[1], 'Patient/BP bootstrap alignment differs')
    point, boot = value.mean(axis=0), weights @ value / value.shape[0]
    return point, np.quantile(boot, [.025, .975], axis=0), boot


def summarize_three_fits(per_seed_patient_errors, weights):
    """Average errors across3 fits, NOT predictions, and retain patient clustering.

    CI conditions on these3 specified fits. Seed SD is descriptive ddof1 and is
    not included in the patient-sampling CI. No641x3 pseudo-replication.
    """
    errors = np.asarray(per_seed_patient_errors, dtype=np.float64)
    require(errors.ndim == 3 and errors.shape[0] == 3 and errors.shape[1:] == (weights.shape[1], 3) and np.isfinite(errors).all(), 'Exactly3complete fits with common patient/components required')
    per_seed_points = errors.mean(axis=1)
    # Keep one row per patient after averaging that patient's three fit errors.
    # Bootstrap those rows; variation across seeds is summarized separately below.
    mean_errors = errors.mean(axis=0)
    point, ci, boot = conditional_summary(mean_errors, weights)
    return {'point': point, 'CI95': ci, 'bootstrap': boot, 'mean_patient_errors': mean_errors,
            'three_seed_points': per_seed_points, 'seed_SD_ddof1': per_seed_points.std(axis=0, ddof=1)}


def completed_twelve_gate(worker_audits, queue):
    """Both complete six-score audits are required before raw score access."""
    require(len(worker_audits) == 2, 'Both worker score audits required')
    all_fit, all_score, stream_hashes = {}, {}, set()
    for slot, audit in enumerate(worker_audits):
        require(audit.get('schema') == 'ppgbpbench.A06v3-six-independent-scores-audit.v1' and audit.get('status') == 'passed', 'Independent six-score audit not complete')
        require(audit.get('label_identity_independently_checked_against_original_source_arrays') is True and audit.get('source_test_performance_values_used_for_selection') is False, 'Independent label/selection boundary missing')
        fit = audit.get('fit_audit', {})
        require(fit.get('schema') == 'ppgbpbench.A06v3-six-fit-audit.v1' and fit.get('status') == 'passed' and fit.get('from_scratch_fits') == 6, 'Six completed new fits required')
        require(fit.get('queue_sha256') == PINS['queue'] and fit.get('preflight_sha256') == PINS['preflight'] and fit.get('identity_manifest_sha256') == PINS['identity_manifest'], 'V3 audit lineage differs')
        expected = {j['id'] for j in queue['jobs'][slot::2]}
        fits, scores = fit.get('jobs', []), audit.get('scores', [])
        require(len(fits) == len(scores) == 6 and {r['job_id'] for r in fits} == {r['job_id'] for r in scores} == expected, 'Missing/duplicate/wrong slot fit-score inventory')
        require(not (set(all_fit) & expected), 'Duplicated fit across workers')
        for row in scores:
            require((row['windows'], row['true_patients'], row['cases']) == (N_WINDOWS, N_PATIENTS, N_CASES), 'Score audit uses wrong true-patient cohort')
        all_fit.update({r['job_id']: r for r in fits});all_score.update({r['job_id']: r for r in scores})
        stream_hashes.add(audit['common_scoring_key_and_target_sha256'])
    require(len(all_fit) == len(all_score) == 12 and len(stream_hashes) == 1, 'All12 scores must share one exact registered new test stream')
    return all_fit, all_score, next(iter(stream_hashes))
