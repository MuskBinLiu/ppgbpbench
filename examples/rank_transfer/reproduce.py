"""Recompute the paper's four source-to-target rank correlations from model means."""

import csv
from pathlib import Path

import numpy as np
from scipy.stats import rankdata


SOURCE = "VitalDB"
TARGETS = ("MIMIC-III", "CAS-BP", "Aurora-BP", "Ring-BP-Dynamic")
SCORES = Path(__file__).with_name("model_scores.csv")


def read_scores(path):
    """Return a model-by-dataset matrix of mean SBP errors in mmHg."""
    with path.open(encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames != ["model_key", "model_name", SOURCE, *TARGETS]:
            raise ValueError("Expected two model identifiers and five dataset columns.")
        rows = list(reader)

    keys = [row["model_key"] for row in rows]
    if len(keys) != 25 or len(set(keys)) != 25 or not all(keys):
        raise ValueError("The paper compares exactly 25 distinct model implementations.")

    # Keep the archived row order. The seed generates row indices, so reordering
    # models would change which model each finite bootstrap draw selects.
    errors = np.array([[float(row[name]) for name in (SOURCE, *TARGETS)] for row in rows])
    if not np.isfinite(errors).all() or (errors < 0).any():
        raise ValueError("Every model and dataset needs a finite, nonnegative error.")
    return errors


def rank_correlations(source, target):
    """Compute one Spearman correlation per row. A constant row yields NaN."""
    # Rank within each draw. A sampled model can appear twice or more. Each
    # occurrence is kept and receives the average rank of the tied observations.
    source_ranks = rankdata(source, method="average", axis=1)
    target_ranks = rankdata(target, method="average", axis=1)
    source_ranks -= source_ranks.mean(axis=1, keepdims=True)
    target_ranks -= target_ranks.mean(axis=1, keepdims=True)

    # Spearman's rho is the Pearson correlation of the two sets of ranks.
    numerator = (source_ranks * target_ranks).sum(axis=1)
    denominator = np.linalg.norm(source_ranks, axis=1) * np.linalg.norm(target_ranks, axis=1)
    return np.divide(numerator, denominator, out=np.full_like(numerator, np.nan), where=denominator > 0)


def compare_domains(errors):
    """Return the observed correlation and pointwise 95% interval for each target."""
    n_models = len(errors)
    rng = np.random.default_rng(42)
    # Resample model implementations. A model's source and target scores stay
    # paired. Reuse the same 2,000 draws for all four target datasets.
    draws = rng.integers(0, n_models, size=(2000, n_models))
    source = errors[:, 0]
    results = []
    for column, dataset in enumerate(TARGETS, start=1):
        target = errors[:, column]
        observed = rank_correlations(source[None, :], target[None, :])[0]
        sampled = rank_correlations(source[draws], target[draws])
        valid = sampled[np.isfinite(sampled)]
        if not np.isfinite(observed) or not len(valid):
            raise ValueError(f"Model ranks do not vary enough for {dataset}.")
        low, high = np.quantile(valid, [0.025, 0.975], method="linear")
        results.append((dataset, observed, low, high))
    return results


if __name__ == "__main__":
    print("External dataset       Spearman rho       95% interval")
    for name, rho, low, high in compare_domains(read_scores(SCORES)):
        print(f"{name:20} {rho:14.2f}       [{low:.2f}, {high:.2f}]")
