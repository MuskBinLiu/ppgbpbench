"""Pure statistics for synthetic tests / future explicitly authorized analysis.

Every input row is one CASE with sufficient statistics for two BP components.
No IO entry point and no model/archive data are opened by this module.
"""
from __future__ import annotations
import hashlib
import numpy as np

ESTIMANDS = (
    'legacy_case_equal_absolute_case_mean_BP_error',
    'legacy_case_equal_within_case_window_MAE',
    'patient_equal_absolute_patient_mean_BP_error',
    'patient_equal_within_patient_window_MAE',
    'legacy_window_equal_pooled_MAE',
)


def grouped_components(case_ids, patient_ids, n_windows, error_sum, abs_error_sum):
    # Rows describe surgical cases; columns are SBP and DBP. Signed errors
    # can cancel across windows; absolute errors retain every window's magnitude.
    cases = list(map(str, case_ids))
    patients = list(map(str, patient_ids))
    n = np.asarray(n_windows, dtype=np.float64)
    error = np.asarray(error_sum, dtype=np.float64)
    absolute = np.asarray(abs_error_sum, dtype=np.float64)
    if len(cases) != len(set(cases)) or len(cases) != len(patients) or n.shape != (len(cases),):
        raise ValueError('Case identities/counts must be unique and aligned')
    if error.shape != (len(cases), 2) or absolute.shape != error.shape:
        raise ValueError('Each case requires SBP and DBP sufficient statistics')
    if not all(np.isfinite(x).all() for x in (n, error, absolute)) or (n <= 0).any() or (n != np.floor(n)).any():
        raise ValueError('Nonfinite statistics or nonpositive/noninteger case window counts')
    if (absolute < 0).any() or (np.abs(error) > absolute + 1e-7).any():
        raise ValueError('Signed/absolute sufficient statistics are inconsistent')
    unique = sorted(set(patients), key=lambda x: (int(x) if x.isdecimal() else 0, x))
    lookup = {p: i for i, p in enumerate(unique)}
    index = np.array([lookup[p] for p in patients])
    # Merge cases belonging to the same patient before resampling. Keep
    # both the case count and window count so each metric keeps its own denominator.
    count_cases = np.bincount(index, minlength=len(unique)).astype(np.float64)
    count_windows = np.bincount(index, weights=n, minlength=len(unique))
    patient_error = np.zeros((len(unique), 2))
    patient_absolute = np.zeros_like(patient_error)
    legacy_mean = np.zeros_like(patient_error)
    legacy_mae = np.zeros_like(patient_error)
    np.add.at(patient_error, index, error)
    np.add.at(patient_absolute, index, absolute)
    np.add.at(legacy_mean, index, np.abs(error / n[:, None]))
    np.add.at(legacy_mae, index, absolute / n[:, None])
    # Patient means pool all windows of all cases belonging to that patient.
    # Legacy case estimands are ratios with sampled case count denominator.
    components = {
        ESTIMANDS[0]: (legacy_mean, count_cases),
        ESTIMANDS[1]: (legacy_mae, count_cases),
        ESTIMANDS[2]: (np.abs(patient_error / count_windows[:, None]), np.ones(len(unique))),
        ESTIMANDS[3]: (patient_absolute / count_windows[:, None], np.ones(len(unique))),
        ESTIMANDS[4]: (patient_absolute, count_windows),
    }
    return unique, components


def draw_weights(patients, draws=2000, seed=20261127):
    # A row of weights counts how often each patient was drawn. Reusing that
    # row for both models in a contrast keeps their patient samples paired.
    if len(patients) != len(set(patients)) or len(patients) < 2:
        raise ValueError('At least two unique patients required')
    rng = np.random.default_rng(seed)
    weights = rng.multinomial(len(patients), np.full(len(patients), 1 / len(patients)), size=draws)
    return weights, hashlib.sha256(weights.astype('<i8').tobytes()).hexdigest()


def evaluate(numerator, denominator, weights):
    numerator = np.asarray(numerator, dtype=np.float64)
    denominator = np.asarray(denominator, dtype=np.float64)
    if numerator.shape != (denominator.size, 2) or weights.ndim != 2 or weights.shape[1] != denominator.size:
        raise ValueError('Bootstrap arrays do not align with patient clusters')
    # Third column is the arithmetic mean of the component-specific errors.
    numerator = np.column_stack([numerator, numerator.mean(axis=1)])
    point = numerator.sum(axis=0) / denominator.sum()
    boot = (weights @ numerator) / (weights @ denominator)[:, None]
    return point, boot, np.quantile(boot, [0.025, 0.975], axis=0)


def verify_freeze(freeze, candidate_sha256, selected_key_sha256):
    """Analysis must check this before opening ANY model score file.

    A review receipt is created only by root after inspecting identity-only outputs.
    This helper never generates such authorization.
    """
    artifact = freeze.get('artifact_bindings', {}).get('test_unseen_stride4_identity.csv.gz', {})
    if (freeze.get('schema') != 'ppgbpbench.historical-source-identity-freeze.v1'
            or freeze.get('status') != 'root_frozen_identity_based_sensitivity_before_recomputation'
            or freeze.get('candidate_receipt_sha256') != candidate_sha256
            or artifact.get('identity_sha256') != selected_key_sha256
            or freeze.get('model_score_recomputation_authorized') is not True):
        raise ValueError('Missing, stale, or unapproved identity-only subset freeze; score access denied')


def average_ranks(values):
    values = np.asarray(values, dtype=np.float64)
    if values.ndim == 1:
        return average_ranks(values[None, :])[0]
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError('Finite 1D or 2D model errors required')
    result = np.empty_like(values)
    for i, row in enumerate(values):
        order = np.argsort(row, kind='stable')
        sorted_values = row[order]
        starts = np.r_[0, np.flatnonzero(sorted_values[1:] != sorted_values[:-1]) + 1]
        stops = np.r_[starts[1:], row.size]
        # Ties share the midpoint of their one-based ranks. Compare unrounded
        # errors so values that coincide only after display rounding remain distinct.
        for start, stop in zip(starts, stops):
            result[i, order[start:stop]] = (start + 1 + stop) / 2
    return result


def rank_correlations(left, right):
    """Columns are the same fixed model inventory; rows are shared draw number.

    Source draws are patient clusters. External-domain draws are independent
    within each domain's authenticated provided-ID unit; no cross-domain pairing.
    Undefined all-tied ranks stay NaN and must be counted, never replaced by zero.
    """
    a, b = average_ranks(left), average_ranks(right)
    if a.shape != b.shape:
        raise ValueError('Rank comparison arrays differ')
    a, b = a - a.mean(axis=-1, keepdims=True), b - b.mean(axis=-1, keepdims=True)
    denominator = np.sqrt(np.sum(a * a, axis=-1) * np.sum(b * b, axis=-1))
    numerator = np.sum(a * b, axis=-1)
    return np.divide(numerator, denominator, out=np.full_like(numerator, np.nan), where=denominator > 0)

