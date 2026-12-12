"""Statistical core for matched calibration summaries.

The caller must supply participant-level metrics and groups that have already
passed the original identity, label, provenance and input audits. This module
does not perform those audits, train models or supply restricted inputs.
"""
import numpy as np

# k counts recorded calibration dates. Each COUNTS entry gives the number of
# eligible participants and test windows on dates after the first k dates.
KS = [1, 3, 7, 14, 21, 30]
METHODS = ['finetune', 'personal_mean', 'frozen_source']
TARGETS = ['SBP', 'DBP', 'Mean']
COUNTS = {
    1: (86, 122339), 3: (86, 108141), 7: (69, 82547),
    14: (52, 49400), 21: (45, 26224), 30: (16, 8189),
}


def require(ok, why):
    if not ok:
        raise ValueError(why)


def paired_bootstrap(matrix, code):
    # Each row is one participant. Its 3 × 3 block holds errors in mmHg for
    # METHODS × TARGETS in the order above. Each error already averages over
    # that person's windows; Mean is the average of their SBP and DBP errors.
    require(
        matrix.ndim == 3 and matrix.shape[1:] == (3, 3) and np.isfinite(matrix).all(),
        'Invalid bootstrap matrix',
    )
    n = len(matrix)
    rng = np.random.default_rng(np.random.SeedSequence([20261127, code]))
    # One draw samples n participants with replacement. For n=3, weights
    # [2, 0, 1] give (2 × person A's error + person C's error) / 3.
    # Apply that same weighting to all nine method/endpoint combinations.
    weights = rng.multinomial(n, np.full(n, 1 / n), size=2000).astype(np.int32)
    # Flatten the nine columns only for the matrix multiplication. Return the
    # observed 3 × 3 means and a separate 3 × 3 result for each of 2,000 draws.
    return (
        matrix.mean(axis=0),
        (weights @ matrix.reshape(n, -1) / n).reshape((2000, 3, 3)),
    )


def stats(name, values, groups):
    summary = []
    # In fixed22plus, all budgets use the same test windows from recorded date
    # 22 onward. A 30-date calibration would include dates in that test set.
    for protocol, ks in [('remaining_dates', KS), ('fixed22plus', KS[:-1])]:
        for k in ks:
            # groups describes the held-out windows for each person and k.
            # Sorting assignment keys keeps participants in the same row order
            # across methods and across budgets that share the same test cohort.
            ids = sorted(s for p, s, b in groups if p == protocol and b == k)
            matrix = np.stack([
                np.stack([values[(protocol, s, k, m)] for m in METHODS])
                for s in ids
            ])
            expected_n, expected_test = COUNTS[k] if protocol == 'remaining_dates' else (45, 26224)
            require(
                len(ids) == expected_n
                and sum(len(groups[(protocol, s, k)]['test']) for s in ids) == expected_test,
                'Summary coverage mismatch',
            )
            # Use a distinct random stream at each remaining-dates budget as
            # eligibility changes. The fixed cohort reuses one stream across k.
            # These stream identifiers reproduce the registered ResNet analysis.
            code = 100000 + k if protocol == 'remaining_dates' else 220045
            point, boot = paired_bootstrap(matrix, code)
            for j, method in enumerate(METHODS):
                for t, target in enumerate(TARGETS):
                    lo, hi = np.quantile(boot[:, j, t], [.025, .975], method='linear')
                    summary.append({
                        'model': name, 'protocol': protocol, 'k': k,
                        'n_participants': len(ids), 'n_test_windows': expected_test,
                        'method': method, 'target': target, 'estimate': float(point[j, t]),
                        'ci_lower': float(lo), 'ci_upper': float(hi),
                    })
            for left, right in [(0, 1), (0, 2), (1, 2)]:
                for t, target in enumerate(TARGETS):
                    # Subtract the two methods within each shared draw, then
                    # take percentiles. A negative result favors the left method
                    # because smaller absolute error is better.
                    paired = boot[:, left, t] - boot[:, right, t]
                    lo, hi = np.quantile(paired, [.025, .975], method='linear')
                    summary.append({
                        'model': name, 'protocol': protocol, 'k': k,
                        'n_participants': len(ids), 'n_test_windows': expected_test,
                        'contrast': METHODS[left] + ' minus ' + METHODS[right],
                        'target': target, 'estimate': float(point[left, t] - point[right, t]),
                        'ci_lower': float(lo), 'ci_upper': float(hi),
                    })
    return summary
