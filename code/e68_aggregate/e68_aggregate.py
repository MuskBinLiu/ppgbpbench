"""Aggregate-only arithmetic for independently audited E68 participant/date metrics."""
from collections import defaultdict
import argparse
import csv
import itertools
import json
from pathlib import Path
import numpy as np

METHODS = ('finetune', 'ewc', 'lwf', 'lora')
TASKS = ('calibration', 'continual')
KS = (1, 3, 7, 14, 21, 30)
FIXED_KS = KS[:-1]
TARGETS = ('SBP', 'DBP', 'Mean')
B, SEED = 2000, 20261127

def require(condition, message):
    if not condition:
        raise ValueError(message)

def weights(n, stream):
    # Each row is one bootstrap sample. Column j counts how often participant j was drawn.
    # Repeated draws of a participant carry all of that person's dates and methods together.
    require(n > 0, 'Empty bootstrap cohort')
    return np.random.default_rng(np.random.SeedSequence([SEED, stream])).multinomial(n, np.full(n, 1.0 / n), size=B)

def estimate_cluster(numerators, denominators, draws):
    """Both participant-equal and date-equal estimands retain whole participants."""
    x = np.asarray(numerators, dtype=float)
    d = np.asarray(denominators, dtype=float)
    require(x.ndim == 2 and d.shape == (len(x),) and draws.shape[1] == len(x), 'Bootstrap shape mismatch')
    require(np.isfinite(x).all() and np.isfinite(d).all() and np.all(d > 0), 'Invalid participant-cluster totals')
    # x has one row per participant and one column per endpoint (SBP, DBP, Mean).
    # d gives the contribution of that participant to the denominator. Multiplying
    # both arrays by the same counts preserves the ratio within each bootstrap sample.
    return x.sum(axis=0) / d.sum(), (draws @ x) / (draws @ d)[:, None]

def summary_rows(point, replicates, context):
    lo, hi = np.quantile(replicates, [.025, .975], axis=0)
    return [dict(context, target=t, estimate=float(point[i]), ci_lower=float(lo[i]), ci_upper=float(hi[i])) for i, t in enumerate(TARGETS)]

def calculate(metrics):
    summaries, paired, budgets, phase_changes, draw_store = [], [], [], [], {}
    calibration = [r for r in metrics if r['task'] == 'calibration']
    fixed_draw = None
    fixed_ids = sorted({r['subject_id'] for r in calibration if r['protocol'] == 'fixed22plus'})
    fixed_samples = {}
    for protocol in ('remaining_dates', 'fixed22plus'):
        for k in KS if protocol == 'remaining_dates' else FIXED_KS:
            selected = [r for r in calibration if r['protocol'] == protocol and r['k'] == k]
            ids = sorted({r['subject_id'] for r in selected})
            methods = list(METHODS) + ['frozen_source', 'personal_mean']
            keyed = {(r['subject_id'], r['method']): r for r in selected}
            require(len(keyed) == len(selected) == len(ids) * len(methods), 'Calibration participant/method matrix incomplete')
            if protocol == 'fixed22plus':
                require(ids == fixed_ids and k != 30, 'Fixed22+ participants changed/k30 included')
                # Every budget on the fixed test set has the same ordered patients. Reusing
                # their draws pairs the estimates across both budgets and methods.
                if fixed_draw is None:
                    fixed_draw = weights(len(ids), 220045)
                    draw_store['fixed22plus'] = fixed_draw
                draw = fixed_draw
            else:
                # Eligibility on remaining dates can change with k. Each budget gets its own draw stream.
                draw = weights(len(ids), 100000 + k)
                draw_store['remaining_k' + str(k)] = draw
            computed = {}
            n_test = sum(keyed[(sid, methods[0])]['n_test'] for sid in ids)
            for method in methods:
                for sid in ids:
                    require(keyed[(sid, method)]['test_keys_sha256'] == keyed[(sid, methods[0])]['test_keys_sha256'], 'Calibration methods use different tests')
                x = np.asarray([[keyed[(sid, method)][t] for t in TARGETS] for sid in ids])
                point, reps = estimate_cluster(x, np.ones(len(ids)), draw)
                computed[method] = (point, reps)
                context = dict(task='calibration', protocol=protocol, phase='post_calibration', aggregation='participant_equal', k=k, method=method, n_participants=len(ids), n_test=n_test)
                summaries += summary_rows(point, reps, context)
                if protocol == 'fixed22plus':
                    fixed_samples[(k, method)] = (point, reps)
            # Subtract corresponding bootstrap estimates first. Their percentiles give
            # the interval for the paired difference, including the covariance of the methods.
            for a, b in itertools.combinations(methods, 2):
                paired += summary_rows(computed[a][0] - computed[b][0], computed[a][1] - computed[b][1], dict(task='calibration', protocol=protocol, phase='post_calibration', aggregation='participant_equal', k=k, contrast=a + '_minus_' + b, n_participants=len(ids), n_test=n_test))
    # Compare budgets only on the fixed test cohort. A negative high-minus-low
    # MAE means the larger calibration budget had lower error.
    for low, high in itertools.combinations(FIXED_KS, 2):
        for method in list(METHODS) + ['frozen_source', 'personal_mean']:
            a, b = fixed_samples[(high, method)], fixed_samples[(low, method)]
            budgets += summary_rows(a[0] - b[0], a[1] - b[1], dict(task='calibration', protocol='fixed22plus', phase='post_calibration', aggregation='participant_equal', method=method, contrast=f'k{high}_minus_k{low}', n_participants=len(fixed_ids), n_test=26224))
    continual = [r for r in metrics if r['task'] == 'continual']
    ids = sorted({r['subject_id'] for r in continual})
    draw = weights(len(ids), 400068)
    draw_store['continual_all_phases'] = draw
    phase_computed = {}
    omitted = []
    expected_days = {(r['subject_id'], r['day_index']) for r in continual if r['method'] == METHODS[0] and r['phase'] == 'pre_update'}
    for phase in ('pre_update', 'post_update', 'retention_final'):
        selected = [r for r in continual if r['phase'] == phase]
        all_methods = list(METHODS) + sorted({r['method'] for r in selected} - set(METHODS))
        methods = []
        keyed = {(r['subject_id'], r['day_index'], r['method']): r for r in selected}
        require(len(keyed) == len(selected), 'Duplicate continual day-method')
        for method in all_methods:
            actual = {(r['subject_id'], r['day_index']) for r in selected if r['method'] == method}
            if actual != expected_days:
                require(method not in METHODS, 'Missing primary method participant/date/phase')
                omitted.append({'phase': phase, 'method': method, 'reason': 'Not available at every canonical date; no complete-cohort paired estimate manufactured.'})
            else:
                methods.append(method)
        computed = defaultdict(dict)
        for method in methods:
            participant_sum, n_dates = [], []
            for sid in ids:
                days = sorted(day for s, day in expected_days if s == sid)
                rows = [keyed[(sid, day, method)] for day in days]
                for r in rows:
                    anchor = keyed[(sid, r['day_index'], METHODS[0])]
                    require(r['test_keys_sha256'] == anchor['test_keys_sha256'], 'Continual method/phase test UIDs differ')
                participant_sum.append(np.asarray([[r[t] for t in TARGETS] for r in rows]).sum(axis=0))
                n_dates.append(len(days))
            sums, counts = np.asarray(participant_sum), np.asarray(n_dates)
            # A date-equal mean divides summed daily errors by the total observed dates.
            # A participant-equal mean first averages each person's dates, then counts that person once.
            for aggregation in ('participant_date_equal', 'participant_equal'):
                numerator, denominator = (sums, counts) if aggregation == 'participant_date_equal' else (sums / counts[:, None], np.ones(len(ids)))
                point, reps = estimate_cluster(numerator, denominator, draw)
                computed[aggregation][method] = (point, reps)
                phase_computed[(phase, aggregation, method)] = (point, reps)
                context = dict(task='continual', protocol='rq4_prepost', phase=phase, aggregation=aggregation, method=method, n_participants=len(ids), n_dates=len(expected_days), n_test=sum(r['n_test'] for r in selected if r['method'] == method))
                summaries += summary_rows(point, reps, context)
        for aggregation, data in computed.items():
            for a, b in itertools.combinations(methods, 2):
                paired += summary_rows(data[a][0] - data[b][0], data[a][1] - data[b][1], dict(task='continual', protocol='rq4_prepost', phase=phase, aggregation=aggregation, contrast=a + '_minus_' + b, n_participants=len(ids), n_dates=len(expected_days)))
    # Use matched dates for both changes. Post minus pre measures the immediate change.
    # Final retention minus post measures the change in error on those dates after further updates.
    for method in METHODS:
        for aggregation in ('participant_date_equal', 'participant_equal'):
            for later, earlier in (('post_update', 'pre_update'), ('retention_final', 'post_update')):
                a, b = phase_computed[(later, aggregation, method)], phase_computed[(earlier, aggregation, method)]
                phase_changes += summary_rows(a[0] - b[0], a[1] - b[1], dict(task='continual', protocol='rq4_prepost', aggregation=aggregation, method=method, contrast=later + '_minus_' + earlier, n_participants=len(ids), n_dates=len(expected_days)))
    return summaries, paired, budgets, phase_changes, draw_store, omitted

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
        q = np.quantile(values, [.25, .5, .75]) if values else [None, None, None]
        output.append({'task': task, 'method': method, 'fit_stage': stage, 'fit_units': group['total'],
                       'nonmissing_fit_units': len(values), 'undefined_ratios': group['total'] - len(values),
                       'ratio_q1': None if q[0] is None else float(q[0]),
                       'ratio_median': None if q[1] is None else float(q[1]),
                       'ratio_q3': None if q[2] is None else float(q[2])})
    return output



def load_metrics(path):
    """Load pre-audited group metrics; participant identifiers stay in memory."""
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        required = {'task', 'protocol', 'subject_id', 'k', 'day_index', 'method', 'phase',
                    'n_test', 'test_keys_sha256', *TARGETS}
        require(reader.fieldnames is not None and required <= set(reader.fieldnames), 'Missing metric fields')
        rows = []
        for raw in reader:
            row = dict(raw)
            for key in ('k', 'day_index', 'n_test'):
                row[key] = int(row[key])
            for target in TARGETS:
                row[target] = float(row[target])
            require(row['subject_id'] and row['test_keys_sha256'] and row['n_test'] > 0, 'Invalid metric identity/count')
            require(np.isfinite([row[t] for t in TARGETS]).all() and all(row[t] >= 0 for t in TARGETS), 'Invalid metric value')
            if row['task'] == 'calibration':
                require(row['protocol'] in ('remaining_dates', 'fixed22plus') and
                        row['phase'] == 'post_calibration' and row['day_index'] == 0 and
                        row['k'] in (KS if row['protocol'] == 'remaining_dates' else FIXED_KS) and
                        row['method'] in (*METHODS, 'frozen_source', 'personal_mean'), 'Invalid calibration group')
            elif row['task'] == 'continual':
                require(row['protocol'] == 'rq4_prepost' and row['k'] == 0 and row['day_index'] > 0 and
                        row['phase'] in ('pre_update', 'post_update', 'retention_final') and
                        row['method'] in (*METHODS, 'history_train_mean', 'initial_calibration_mean',
                                          'latest_labelled_date_mean', 'same_date_train_mean'), 'Invalid continual group')
            else:
                raise ValueError('Unknown task')
            rows.append(row)
    require(rows, 'No metric rows')
    return rows


def load_ratios(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        require(reader.fieldnames is not None and {'task', 'method', 'fit_stage', 'weighted_to_task_ratio'} <= set(reader.fieldnames), 'Missing ratio fields')
        rows = []
        for row in reader:
            value = row['weighted_to_task_ratio']
            rows.append({'task': row['task'], 'method': row['method'], 'fit_stage': row['fit_stage'],
                         'weighted_to_task_ratio': None if value == '' else float(value)})
    require(rows, 'No fit-ratio rows')
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--metrics', type=Path, required=True, help='Independently audited participant/date metrics CSV')
    parser.add_argument('--fit-ratios', type=Path, help='Optional independently audited per-fit ratios CSV')
    args = parser.parse_args()
    try:
        # The draw matrices index individual participants. Keep only cohort-level results in the CLI output.
        summary, paired, budgets, phases, _, omitted = calculate(load_metrics(args.metrics))
        ratios = aggregate_penalties(load_ratios(args.fit_ratios)) if args.fit_ratios else []
        result = {'schema': 'ppgbpbench.e68-aggregate-arithmetic.v1',
                  'scope': 'Input arithmetic only; no input, run, cohort, provenance or completeness audit.',
                  'summary': summary, 'paired_method_differences': paired,
                  'fixed22plus_budget_differences': budgets, 'paired_phase_changes': phases,
                  'objective_ratio_summary': ratios, 'unavailable_full_date_baselines': omitted}
        print(json.dumps(result, indent=2, allow_nan=False))
    except (OSError, ValueError, KeyError, IndexError, TypeError, ZeroDivisionError):
        parser.exit(2, 'Input failed parsing or arithmetic checks; inspect privately. No aggregate output was produced.\n')


if __name__ == '__main__':
    main()
