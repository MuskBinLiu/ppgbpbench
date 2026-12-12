"""Fit-level penalty-to-task loss calculations for the PPGBP-Bench adaptation analysis."""
from collections import defaultdict
from pathlib import Path
import argparse
import json
import math

import numpy as np

METHODS = ('finetune', 'ewc', 'lwf', 'lora')
TASKS = ('calibration', 'continual')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def penalty_units(path, run, completed):
    """Validate scalar log arithmetic and report ratios of sums, never mean ratios."""
    logs = defaultdict(list)
    with Path(path).open(encoding='utf-8') as handle:
        for line in handle:
            row = json.loads(line)
            logs[(row['subject_id'], row['unit'])].append(row)
    require(set(logs) == set(completed), 'Missing/extra objective-log fitting unit')
    coefficient = float(run['config']['method_params'].get('coefficient', 0.0))
    result = []
    for key, rows in sorted(logs.items()):
        unit = completed[key]
        require([r['epoch'] for r in rows] == list(range(1, unit['epochs_executed'] + 1)), 'Missing/duplicate objective epoch')
        if run['config']['task'] == 'continual':
            require(len(rows) == 5, 'Continual initial5/update5 budget changed')
        elif key[1] == 'k1':
            require(len(rows) == run['config']['training']['epochs'], 'k1 fixed epoch cap changed')
        else:
            require(1 <= len(rows) <= run['config']['training']['epochs'], 'Prefix validation fit exceeded its frozen epoch budget')
        # In order: prediction loss, raw penalty, coefficient-weighted penalty,
        # and the total objective. Each accumulator covers all training examples
        # seen across the epochs of this fit.
        totals = np.zeros(4, dtype=np.float64)
        count = 0
        for r in rows:
            n = r['n_objective_samples']
            require(type(n) is int and n == unit['n_fit'] and n > 0, 'Objective sample count differs from fit pool')
            require(r['method'] == run['config']['method'] and r['bn_policy'] == run['config']['bn_policy'] and r['later_test_labels_used_for_selection'] is False, 'Objective method/BN/label-boundary changed')
            require(r['fitting_keys_sha256'] == unit['fitting_keys_sha256'] and r['validation_keys_sha256'] == unit['validation_keys_sha256'], 'Objective key receipt changed')
            values = np.asarray([r[x] for x in ('task_loss_sum', 'unweighted_penalty_sum', 'weighted_penalty_sum', 'total_loss_sum')], dtype=float)
            means = np.asarray([r[x] for x in ('task_loss', 'unweighted_penalty', 'weighted_penalty', 'total_loss')], dtype=float)
            require(np.isfinite(values).all() and np.all(values >= 0), 'Nonfinite/negative objective scalar')
            require(np.allclose(values, n * means, rtol=2e-5, atol=1e-5), 'Logged sums and sample-weighted means disagree')
            require(np.isclose(values[0] + values[2], values[3], rtol=2e-5, atol=1e-5) and np.isclose(coefficient * values[1], values[2], rtol=2e-5, atol=1e-5), 'Objective decomposition/coefficient changed')
            totals += values
            count += n
            # Divide accumulated sums only after counting this epoch. Averaging
            # epoch-level ratios would give small and large task losses equal weight.
            ratio = float(totals[2] / totals[0]) if totals[0] else None
            declared = r['fit_cumulative_weighted_to_task_ratio']
            require(declared is None if ratio is None else declared is not None and math.isclose(declared, ratio, rel_tol=1e-12, abs_tol=1e-12), 'Cumulative weighted/task ratio disagrees')
        ratio = float(totals[2] / totals[0]) if totals[0] else None
        final = unit['fit_cumulative_weighted_to_task_ratio']
        require(final is None if ratio is None else final is not None and math.isclose(final, ratio, rel_tol=1e-12, abs_tol=1e-12), 'Completed-unit ratio disagrees')
        result.append({'subject_id': key[0], 'unit': key[1], 'fit_stage': 'calibration_' + key[1] if key[1].startswith('k') else ('initial_calibration' if key[1] == 'initial_calibration' else 'continual_update'),
            'task': run['config']['task'], 'method': run['config']['method'], 'config_id': run['config_id'], 'coefficient': coefficient,
            'bn_policy': run['config']['bn_policy'], 'epochs_executed': len(rows), 'selected_epoch': unit['best_epoch'],
            'objective_sample_exposures': count, 'task_loss_exposure_mean': float(totals[0] / count),
            'raw_penalty_exposure_mean': float(totals[1] / count), 'weighted_penalty_exposure_mean': float(totals[2] / count),
            'total_loss_exposure_mean': float(totals[3] / count), 'weighted_to_task_ratio': ratio,
            'ratio_scope': 'All executed optimizer epochs, including epochs after the restored validation-best state; ratio of sample-weighted sums.'})
    return result


def aggregate_penalties(penalties):
    """Export only method/stage-level distributions of per-fit objective ratios."""
    from collections import defaultdict
    groups = defaultdict(lambda: {'values': [], 'total': 0})
    for row in penalties:
        task, method, stage = row['task'], row['method'], row['fit_stage']
        require(task in TASKS and method in METHODS, 'Unknown objective diagnostic group')
        require(stage in {'calibration_k1', 'calibration_k3', 'calibration_k7', 'calibration_k14', 'calibration_k21', 'calibration_k30', 'initial_calibration', 'continual_update'}, 'Unknown objective fit stage')
        require((task == 'calibration' and stage.startswith('calibration_k')) or
                (task == 'continual' and stage in {'initial_calibration', 'continual_update'}), 'Inconsistent task/stage')
        group = groups[(task, method, stage)]
        group['total'] += 1
        ratio = row['weighted_to_task_ratio']
        if ratio is not None:
            require(np.isfinite(ratio) and ratio >= 0, 'Invalid objective ratio')
            group['values'].append(float(ratio))
    output = []
    for (task, method, stage), group in sorted(groups.items()):
        values = group['values']
        # Each defined ratio contributes one fit to these quartiles. A zero total
        # task loss gives an undefined ratio; its fit stays in the coverage count.
        q = np.quantile(values, [.25, .5, .75]) if values else [None, None, None]
        output.append({'task': task, 'method': method, 'fit_stage': stage, 'fit_units': group['total'],
                       'nonmissing_fit_units': len(values), 'undefined_ratios': group['total'] - len(values),
                       'ratio_q1': None if q[0] is None else float(q[0]),
                       'ratio_median': None if q[1] is None else float(q[1]),
                       'ratio_q3': None if q[2] is None else float(q[2])})
    return output


def summarize_run(directory):
    """Summarize one independently verified, completed run without writing fit records."""
    run = json.loads((directory / "run_metadata.json").read_text(encoding="utf-8"))
    units = json.loads((directory / "completed_units.json").read_text(encoding="utf-8"))
    require(run["status"] == "completed" and not run["pilot"], "A completed, non-pilot run is required")
    completed = {(row["subject_id"], row["unit"]): row for row in units}
    require(len(completed) == len(units) == run["completed_units"] and bool(units),
            "Duplicate, missing or empty completed fitting units")
    fits = penalty_units(directory / "training_losses.jsonl", run, completed)
    return aggregate_penalties(fits)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Directory of an authorized, independently verified run")
    args = parser.parse_args()
    print(json.dumps(summarize_run(args.directory), indent=2, allow_nan=False))
