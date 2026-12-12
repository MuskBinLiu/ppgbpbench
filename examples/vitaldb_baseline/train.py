"""Fit and evaluate a PPG-only CPU baseline on a prepared public VitalDB subset."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import tempfile

import numpy as np
from scipy.signal import butter, periodogram, sosfiltfilt


SAMPLING_HZ = 100
WINDOW_SAMPLES = 10 * SAMPLING_HZ
PENALTIES = (0.01, 0.1, 1.0, 10.0)


def split_patients(subject, seed=42):
    """Shuffle unique patient IDs, then assign all their windows to one fold."""
    patients = np.unique(subject)
    if len(patients) < 6:
        raise ValueError("At least six distinct patients are needed for this example.")
    shuffled = np.random.default_rng(seed).permutation(patients)
    held_out = max(1, len(patients) // 6)
    groups = {
        "train": shuffled[2 * held_out:],
        "validation": shuffled[held_out:2 * held_out],
        "test": shuffled[:held_out],
    }
    return {name: np.isin(subject, selected) for name, selected in groups.items()}


def ppg_features(ppg):
    """Describe the shape and frequency content of each 10-second PPG window."""
    ppg = np.asarray(ppg, dtype=float)
    if ppg.ndim != 2 or ppg.shape[1] != WINDOW_SAMPLES or not np.isfinite(ppg).all():
        raise ValueError("Expected finite, 1,000-sample PPG windows.")

    # Each filter sees just one window. Scaling by that window's own range
    # removes absolute sensor amplitude without using any patient history.
    bandpass = butter(3, (0.5, 8.0), fs=SAMPLING_HZ, btype="bandpass", output="sos")
    filtered = sosfiltfilt(bandpass, ppg, axis=1)
    span = np.ptp(filtered, axis=1, keepdims=True)
    if (span <= 1e-10).any():
        raise ValueError("A PPG window has no usable pulsatile range.")
    pulse = (filtered - filtered.min(axis=1, keepdims=True)) / span

    # Quantiles describe pulse shape. Slopes are in normalized amplitude per
    # second. No pressure samples, patient identifiers, or case metadata enter.
    levels = np.quantile(pulse, [0.1, 0.25, 0.5, 0.75, 0.9], axis=1).T
    slopes = np.diff(pulse, axis=1) * SAMPLING_HZ
    slope_quantiles = np.quantile(slopes, [0.1, 0.9], axis=1).T
    frequencies, power = periodogram(pulse, fs=SAMPLING_HZ, window="hann", axis=1)
    pulse_band = (frequencies >= 0.7) & (frequencies <= 3.0)
    peak_hz = frequencies[pulse_band][np.argmax(power[:, pulse_band], axis=1)]
    bands = [(0.5, 1.2), (1.2, 2.0), (2.0, 4.0), (4.0, 8.0)]
    band_power = np.column_stack([
        power[:, (frequencies >= low) & (frequencies < high)].sum(axis=1)
        for low, high in bands
    ])
    relative_power = band_power / band_power.sum(axis=1, keepdims=True)
    return np.column_stack((levels, pulse.std(axis=1), slope_quantiles, peak_hz, relative_power))


def patient_weights(patients):
    """Give each patient equal total weight, divided among their own windows."""
    unique, inverse, counts = np.unique(patients, return_inverse=True, return_counts=True)
    return 1.0 / (len(unique) * counts[inverse])


def patient_macro_mae(predicted, reference, patients):
    """Average absolute window errors within each patient, then across patients."""
    return np.average(np.abs(predicted - reference), axis=0, weights=patient_weights(patients))


@dataclass
class RidgeModel:
    center: np.ndarray
    scale: np.ndarray
    target_mean: np.ndarray
    coefficients: np.ndarray

    def predict(self, features):
        return ((features - self.center) / self.scale) @ self.coefficients + self.target_mean


def fit_ridge(features, targets, patients, alpha):
    """Fit a patient-weighted ridge regression with unpenalized intercepts."""
    weights = patient_weights(patients)
    center = np.average(features, axis=0, weights=weights)
    spread = np.sqrt(np.average((features - center) ** 2, axis=0, weights=weights))
    scale = np.where(spread > 1e-10, spread, 1.0)
    scaled = (features - center) / scale
    target_mean = np.average(targets, axis=0, weights=weights)
    weighted_design = scaled.T * weights
    gram = weighted_design @ scaled + alpha * np.eye(scaled.shape[1])
    coefficients = np.linalg.solve(gram, weighted_design @ (targets - target_mean))
    return RidgeModel(center, scale, target_mean, coefficients)


def load_dataset(path):
    """Check the private prepared arrays, including the case-to-patient mapping."""
    with np.load(path, allow_pickle=False) as data:
        ppg, bp, subject, case = (data[key] for key in ("ppg", "bp", "subject", "case"))
    n = len(ppg)
    if bp.shape != (n, 2) or case.shape != (n,) or subject.shape != (n,):
        raise ValueError("Inconsistent prepared array shapes.")
    if not all(np.issubdtype(ids.dtype, np.integer) and np.all(ids > 0) for ids in (case, subject)):
        raise ValueError("Expected positive integer case and patient IDs.")
    if not np.isfinite(bp).all() or np.any(bp[:, 0] <= bp[:, 1]):
        raise ValueError("Expected finite paired SBP and DBP reference values.")
    if len(np.unique(np.column_stack((case, subject)), axis=0)) != len(np.unique(case)):
        raise ValueError("A surgical case maps to more than one patient.")
    return ppg, bp, subject, case


def evaluate(work_dir, seed):
    ppg, reference, subject, case = load_dataset(work_dir / "prepared.npz")
    folds = split_patients(subject, seed)
    patient_sets = {name: set(subject[mask]) for name, mask in folds.items()}
    fold_pairs = (("train", "validation"), ("train", "test"), ("validation", "test"))
    shared = {
        f"{left}_{right}": len(patient_sets[left] & patient_sets[right])
        for left, right in fold_pairs
    }
    if any(shared.values()):
        raise ValueError("A patient was assigned to more than one split.")
    train, valid, test = (folds[name] for name in ("train", "validation", "test"))
    features = ppg_features(ppg)

    # Select the regularization strength solely on validation-patient MAE.
    # Keep the selected training fit frozen for the single test evaluation.
    validation_scores = []
    models = []
    for alpha in PENALTIES:
        model = fit_ridge(features[train], reference[train], subject[train], alpha)
        error = patient_macro_mae(model.predict(features[valid]), reference[valid], subject[valid])
        models.append(model)
        validation_scores.append(float(np.mean(error)))
    best = int(np.argmin(validation_scores))
    model = models[best]
    estimate = model.predict(features[test])
    model_mae = patient_macro_mae(estimate, reference[test], subject[test])
    constant_mae = patient_macro_mae(model.target_mean, reference[test], subject[test])

    # Only joint cohort counts and aggregate errors leave this function.
    # Arrays, split membership, and predictions stay in the private work area.
    groups = {
        name: {"patients": len(patient_sets[name]), "cases": len(np.unique(case[mask])),
               "windows": int(mask.sum())}
        for name, mask in folds.items()
    }
    return {
        "split_seed": seed, "splits": groups, "shared_patients": shared, "feature_count": features.shape[1],
        "validation_mean_mae_mmhg_by_alpha": dict(zip(map(str, PENALTIES), validation_scores)),
        "selected_alpha": PENALTIES[best],
        "test_patient_macro_mae_mmhg": {
            "ridge": {"SBP": float(model_mae[0]), "DBP": float(model_mae[1])},
            "training_mean": {"SBP": float(constant_mae[0]), "DBP": float(constant_mae[1])},
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", required=True, type=Path, help="private directory used by prepare.py")
    parser.add_argument("--seed", type=int, default=42, help="patient split seed (default 42)")
    args = parser.parse_args()
    work = args.work_dir.resolve()
    if work.is_relative_to(Path(__file__).resolve().parents[2]):
        parser.error("Use a private work directory outside the repository.")
    summary = evaluate(work, args.seed)
    report = json.dumps(summary, indent=2, allow_nan=False) + "\n"
    with tempfile.NamedTemporaryFile("w", dir=work, encoding="utf-8", delete=False) as temp:
        temp.write(report)
    Path(temp.name).replace(work / "baseline_summary.json")
    print(report, end="")


if __name__ == "__main__":
    main()
