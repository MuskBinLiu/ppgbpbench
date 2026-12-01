"""Independent CPU identity/objective/state-policy audit of adaptation outputs."""
from __future__ import annotations
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
from config_tools import MANIFEST_SHA, SOURCE_SHA, check_role_gate, check_frozen_run_seeds, hash_object, validate_config
from campaign_scope import REGISTRY_SHA, required_ks, require_formal_development, primary_eligible, expected_fit_seed

AUDIT_GUARD_VERSION = 'adaptation-guard-004-d18-scope'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def audit(manifest, output, utils, settings=None):
    sys.path.insert(0, str(utils))
    import numpy as np
    from protocol_io import file_sha256, iter_csv, keys_sha256, read_json
    from run_adaptation import StoppingRule
    run = read_json(output / 'run_metadata.json')
    config = validate_config(run['config'])
    require(run['status'] == 'completed', 'Run did not complete')
    require(run['config_id'] == hash_object(config), 'Config identity mismatch')
    require(run['checkpoint_sha256'] == SOURCE_SHA, 'Source initialization mismatch')
    require(run['canonical_manifest_sha256'] == file_sha256(manifest / 'manifest_metadata.json') == MANIFEST_SHA, 'Manifest version mismatch')
    meta = read_json(manifest / 'manifest_metadata.json')
    receipt = read_json(settings) if settings else None
    allowed = check_role_gate(run['cohort'], config, run['config_sha256'], meta, receipt)
    require(all(type(run.get(field)) is int for field in ('optimization_seed', 'construction_seed', 'inference_seed')), 'Run must declare all three integer seeds')
    check_frozen_run_seeds(run['cohort'], receipt, run['optimization_seed'], run['construction_seed'], run['inference_seed'])
    if run['cohort'] == 'E68':
        require(file_sha256(settings) == run['frozen_settings_receipt_sha256'], 'Frozen-setting receipt changed')
    require(set(run['participants']) <= set(allowed), 'Participants cross development/evaluation roles')
    require(type(run['pilot']) is bool and run.get('eligible_for_primary_tables') is primary_eligible(run['pilot'], run['cohort'], config), 'Pilot/primary-table eligibility contradicts run declaration')
    for name in ('epoch_cap', 'max_stream_dates'):
        require(run[name] is None or type(run[name]) is int and run[name] >= 1, 'Invalid technical cap: ' + name)
    if not run['pilot']:
        require(set(run['participants']) == set(allowed), 'A nonpilot run lacks full cohort coverage')
        require(run['epoch_cap'] is None and run['max_stream_dates'] is None, 'A nonpilot run has technical epoch/stream caps')
        require(not config.get('technical_smoke_candidate_not_tuned'), 'A technical-smoke config cannot be nonpilot')
        if config['task'] == 'calibration':
            require(run['k_values'] == required_ks(run['cohort'], config), 'A nonpilot calibration run lacks the complete registered k set')
        if run['cohort'] == 'D18':
            require_formal_development(config, meta)
    for name, digest in run['output_hashes'].items():
        require(file_sha256(output / name) == digest, 'Output hash changed: ' + name)
    windows = {row['window_uid']: row for row in iter_csv(manifest / 'windows.csv.gz')}
    members = defaultdict(lambda: defaultdict(list))
    if config['task'] == 'calibration':
        for row in iter_csv(manifest / 'rq3_membership.csv.gz'):
            if row['subject_id'] in run['participants'] and int(row['k']) in run['k_values']:
                members[(row['protocol'], row['subject_id'], int(row['k']))][row['role']].append(row['window_uid'])
        units = {(sid, 'k' + str(k)): roles for (protocol, sid, k), roles in members.items() if protocol == 'remaining_dates'}
    else:
        canonical_steps = {(row['subject_id'], int(row['day_index'])): row for row in iter_csv(manifest / 'rq4_steps.csv')}
        days = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
        for row in iter_csv(manifest / 'rq4_membership.csv.gz'):
            if row['subject_id'] in run['participants']:
                days[row['subject_id']][int(row['date_index'])][row['role']].append(row['window_uid'])
        units = {}
        ncal, history = int(meta['protocol']['calibration_days']), int(meta['protocol']['history_days'])
        for sid in run['participants']:
            past = [days[sid][i]['calibration'] for i in range(1, ncal + 1)]
            initial = [uid for group in past for uid in group]
            units[(sid, 'initial_calibration')] = {'fit': initial, 'validation': [], 'test': []}
            seen = list(initial)
            for date in sorted(i for i in days[sid] if i > ncal):
                day = date - ncal
                if run['max_stream_dates'] is not None and day > run['max_stream_dates']:
                    break
                current, test = days[sid][date].get('train', []), days[sid][date]['test']
                recent = past[-(history - 1):] if history > 1 else []
                fit = [uid for group in recent for uid in group] + current
                units[(sid, 'day' + str(day))] = {'fit': fit, 'validation': [], 'test': test,
                        'initial': initial, 'prior': list(seen), 'latest': list(past[-1]), 'current': current}
                past.append(current)
                seen.extend(current)
    completed = read_json(output / 'completed_units.json')
    complete_map = {(row['subject_id'], row['unit']): row for row in completed}
    require(len(complete_map) == len(completed) == run['completed_units'] and set(complete_map) == set(units), 'Fitting unit coverage mismatch')
    for key, record in complete_map.items():
        require(record['effective_fit_seed'] == expected_fit_seed(run['optimization_seed'], key[0], key[1]), 'Effective fitting seed differs from the candidate-independent registered identity key')
        roles = units[key]
        require(record['fitting_keys_sha256'] == keys_sha256(roles['fit']), 'Fitting identity mismatch')
        require(record['validation_keys_sha256'] == keys_sha256(roles.get('validation', [])), 'Prefix validation identity mismatch')
        require(record['n_fit'] == len(roles['fit']) and record['n_validation'] == len(roles.get('validation', [])), 'Fitting count mismatch')
        require(not set(roles['fit'] + roles.get('validation', [])) & set(roles['test']), 'Fit/test overlap')
        changes, declaration = record['state_changes'], record['declaration']
        require(not changes['unexpected_frozen_parameter_changes'], 'Frozen base parameters changed')
        if config['bn_policy'] == 'frozen':
            require(not changes['changed_buffers'] and changes['frozen_buffer_check_passed'], 'Frozen BN/model buffers changed')
        if config['method'] == 'head_only':
            require(set(declaration['trainable_parameter_names']) == {'fc.weight', 'fc.bias'}, 'Head-only optimized non-head parameters')
        if config['method'] == 'lora':
            require(all('lora_' in name for name in declaration['trainable_parameter_names']), 'LoRA optimized base parameters')
        if config['method'] == 'lwf':
            require(changes['teacher_state_sha256'] == record['initial_state_sha256'], 'LwF teacher is not the frozen prefit state')
        references = changes['accumulated_sensitivity_references']
        if config['method'] == 'ewc':
            if config['task'] == 'calibration' or key[1] == 'initial_calibration':
                expected_reference_keys = [key]
            else:
                expected_reference_keys = [(key[0], 'initial_calibration')] + [
                    (key[0], 'day' + str(day)) for day in range(1, int(key[1][3:]) + 1)]
            require(len(references) == len(expected_reference_keys), 'EWC reference count mismatch')
            for reference, reference_key in zip(references, expected_reference_keys):
                require(reference['keys_sha256'] == keys_sha256(units[reference_key]['fit']), 'Sensitivity used nonfitting identities')
                require(reference['windows'] == len(units[reference_key]['fit']), 'Sensitivity pool count mismatch')
                require('not per-example Fisher' in reference['definition'], 'Sensitivity mislabeled as per-example Fisher')
                anchor_record = complete_map[reference_key]
                anchor = anchor_record['initial_state_sha256'] if config['task'] == 'calibration' else anchor_record['selected_state_sha256']
                require(reference['reference_state_sha256'] == anchor, 'Sensitivity anchor state mismatch')
                if config['task'] == 'continual':
                    anchor_references = anchor_record['state_changes']['accumulated_sensitivity_references']
                    require(anchor_references and reference == anchor_references[-1], 'Historical EWC reference receipt was changed')
            if config['task'] == 'continual' and key[1] != 'initial_calibration':
                day = int(key[1][3:])
                previous_key = (key[0], 'initial_calibration' if day == 1 else 'day' + str(day - 1))
                previous_references = complete_map[previous_key]['state_changes']['accumulated_sensitivity_references']
                require(references[:-1] == previous_references, 'Historical EWC reference prefix was changed')
    groups = defaultdict(list)
    frozen_by_uid = {}
    for row in iter_csv(output / 'predictions.csv.gz'):
        require(row['run_id'] == run['run_id'] and row['config_id'] == run['config_id'] and row['cohort'] == run['cohort'], 'Prediction provenance mismatch')
        require(row['task'] == config['task'] and row['bn_policy'] == config['bn_policy'], 'Prediction task/BN policy mismatch')
        require(int(row['optimization_seed']) == run['optimization_seed'], 'Prediction optimization seed mismatch')
        window = windows[row['window_uid']]
        require(row['subject_id'] == window['subject_id'] and row['recorded_date'] == window['recorded_date'], 'Prediction source identity mismatch')
        require(row['reference_event_id'] == window['reference_event_id'] and row['label_available_time'] == window['label_available_time'], 'Unverified event/availability field was changed')
        for bp in ['sbp', 'dbp']:
            require(float(row[bp]) == float(window[bp]), 'Original canonical reference was changed')
            require(float(row['model_target_' + bp]) == float(np.float32(float(window[bp]))), 'Model target cast mismatch')
            require(np.isfinite(float(row[bp + '_pred'])), 'Nonfinite prediction')
        group = (row['protocol'], row['subject_id'], row['k'], row['day_index'], row['method'], row['phase'])
        if config['task'] == 'calibration':
            require(row['split_seed'] == '', 'Calibration prefix partition was relabeled as a randomized split')
            if row['method'] == config['method']:
                require(int(row['effective_fit_seed']) == complete_map[(row['subject_id'], 'k' + row['k'])]['effective_fit_seed'], 'Calibration fit seed mismatch')
        else:
            sid, day = row['subject_id'], int(row['day_index'])
            require(int(row['split_seed']) == int(canonical_steps[(sid, day)]['split_seed']), 'Continual split seed changed')
            if row['method'] == config['method']:
                if row['phase'] == 'pre_update':
                    seed_unit = 'initial_calibration' if day == 1 else 'day' + str(day - 1)
                elif row['phase'] == 'post_update':
                    seed_unit = 'day' + str(day)
                else:
                    last_day = max(int(unit[3:]) for subject, unit in complete_map if subject == sid and unit.startswith('day'))
                    seed_unit = 'day' + str(last_day)
                require(int(row['effective_fit_seed']) == complete_map[(sid, seed_unit)]['effective_fit_seed'], 'Continual phase effective seed mismatch')
        groups[group].append(row)
        if row['method'] == 'frozen_source':
            value = (row['sbp_pred'], row['dbp_pred'])
            require(row['window_uid'] not in frozen_by_uid or frozen_by_uid[row['window_uid']] == value, 'Frozen predictions vary across budgets')
            frozen_by_uid[row['window_uid']] = value
    expected_groups = {}
    if config['task'] == 'calibration':
        for (protocol, sid, k), roles in members.items():
            for method in [config['method'], 'frozen_source', 'personal_mean']:
                expected_groups[(protocol, sid, str(k), '', method, 'post_calibration')] = roles['test']
    else:
        for (sid, unit), roles in units.items():
            if unit == 'initial_calibration':
                continue
            day = unit[3:]
            for phase in ['pre_update', 'post_update', 'retention_final']:
                expected_groups[('rq4_prepost', sid, '', day, config['method'], phase)] = roles['test']
            for method in ['history_train_mean', 'initial_calibration_mean'] + (['latest_labelled_date_mean'] if roles['latest'] else []):
                expected_groups[('rq4_prepost', sid, '', day, method, 'pre_update')] = roles['test']
            if roles['current']:
                expected_groups[('rq4_prepost', sid, '', day, 'same_date_train_mean', 'post_update')] = roles['test']
    require(set(groups) == set(expected_groups), 'Prediction phase/method/protocol coverage mismatch')
    metrics = list(iter_csv(output / 'metrics.csv'))
    for row in metrics:
        require(row['run_id'] == run['run_id'] and row['config_id'] == run['config_id'] and row['cohort'] == run['cohort'], 'Metric provenance mismatch')
        require(row['task'] == config['task'] and row['bn_policy'] == config['bn_policy'], 'Metric task/BN policy mismatch')
        require(int(row['optimization_seed']) == run['optimization_seed'], 'Metric optimization seed mismatch')
    metric_map = {(r['protocol'], r['subject_id'], r['k'], r['day_index'], r['method'], r['phase']): r for r in metrics}
    require(len(metrics) == len(metric_map) == run['metric_rows'] and set(metric_map) == set(groups), 'Metrics coverage mismatch')
    for key, rows in groups.items():
        uids = [row['window_uid'] for row in rows]
        require(uids == expected_groups[key] and len(uids) == len(set(uids)), 'Test identity/order mismatch')
        metric = metric_map[key]
        require(metric['test_keys_sha256'] == keys_sha256(uids) and int(metric['n_test']) == len(uids), 'Metric test keys/count mismatch')
        target = np.asarray([[float(row['sbp']), float(row['dbp'])] for row in rows])
        prediction = np.asarray([[float(row['sbp_pred']), float(row['dbp_pred'])] for row in rows])
        error = np.abs(prediction - target)
        require(np.allclose([error[:, 0].mean(), error[:, 1].mean(), error.mean()], [float(metric[n]) for n in ['sbp_mae', 'dbp_mae', 'mean_mae']], rtol=0, atol=1e-10), 'Metric arithmetic mismatch')
        require(np.allclose(error.sum(axis=0), [float(metric[n]) for n in ['sbp_sum_abs_error', 'dbp_sum_abs_error']], rtol=0, atol=1e-8), 'Absolute-error sum mismatch')
        protocol, sid, k, day, method, phase = key
        baseline_keys = None
        if method == 'personal_mean':
            roles = members[(protocol, sid, int(k))]
            baseline_keys = roles['fit'] + roles.get('validation', [])
        elif method in ['history_train_mean', 'initial_calibration_mean', 'latest_labelled_date_mean', 'same_date_train_mean']:
            roles = units[(sid, 'day' + day)]
            baseline_keys = roles[{'history_train_mean': 'prior', 'initial_calibration_mean': 'initial', 'latest_labelled_date_mean': 'latest', 'same_date_train_mean': 'current'}[method]]
        if baseline_keys is not None:
            mean = np.asarray([[float(windows[uid]['sbp']), float(windows[uid]['dbp'])] for uid in baseline_keys]).mean(axis=0)
            require(np.allclose(prediction, mean, rtol=0, atol=1e-10), 'Baseline used wrong label-access pool')
        if protocol == 'fixed22plus':
            original = {row['window_uid']: (row['sbp_pred'], row['dbp_pred']) for row in groups[('remaining_dates', sid, k, '', method, phase)]}
            require(all(original[row['window_uid']] == (row['sbp_pred'], row['dbp_pred']) for row in rows), 'Fixed-test comparison refit or rescored differently')
    logs = defaultdict(list)
    with (output / 'training_losses.jsonl').open(encoding='utf-8') as handle:
        for line in handle:
            row = json.loads(line)
            require(row['later_test_labels_used_for_selection'] is False, 'Later labels used for selection')
            require(np.isclose(row['task_loss'] + row['weighted_penalty'], row['total_loss'], rtol=2e-5, atol=1e-5), 'Objective decomposition mismatch')
            coefficient = config['method_params'].get('coefficient', 0.0)
            require(np.isclose(coefficient * row['unweighted_penalty'], row['weighted_penalty'], rtol=2e-5, atol=1e-5), 'Penalty weighting mismatch')
            logs[(row['subject_id'], row['unit'])].append(row)
    require(set(logs) == set(complete_map), 'Training-log fitting unit coverage mismatch')
    for key, record in complete_map.items():
        records, roles = logs[key], units[key]
        require(type(record['epochs_executed']) is int and record['epochs_executed'] >= 1, 'Invalid executed epoch count')
        require([row['epoch'] for row in records] == list(range(1, record['epochs_executed'] + 1)), 'Epoch log coverage mismatch')
        stopping, task_sum, weighted_sum = StoppingRule(config['early_stopping']), 0.0, 0.0
        first_stop = None
        for row in records:
            require(first_stop is None, 'Training continued after the first legal early stop')
            require(row['n_objective_samples'] == len(roles['fit']), 'An epoch did not use the complete declared fitting pool')
            require(row['fitting_keys_sha256'] == keys_sha256(roles['fit']) and row['validation_keys_sha256'] == keys_sha256(roles.get('validation', [])), 'Training log key mismatch')
            task_sum += row['task_loss_sum']
            weighted_sum += row['weighted_penalty_sum']
            ratio = weighted_sum / task_sum if task_sum else None
            require(row['fit_cumulative_weighted_to_task_ratio'] == ratio, 'Cumulative loss ratio mismatch')
            if roles.get('validation'):
                require(np.isfinite(row['validation_mae']), 'Nonfinite prefix validation loss')
                improved, stop = stopping.observe(row['epoch'], row['validation_mae'])
                require((improved, stop) == (row['improved'], row['stopping']), 'Prefix-only stopping replay mismatch')
                if stop:
                    first_stop = row['epoch']
            else:
                require(row['validation_mae'] is None, 'k1/continual selected an epoch with validation')
                require(row['improved'] is False and row['stopping'] is False, 'A fixed-budget fit declared validation stopping')
        require(record['best_epoch'] == (stopping.best_epoch if roles.get('validation') else record['epochs_executed']), 'Selected epoch mismatch')
        if config['task'] == 'continual':
            expected = min(5, run['epoch_cap']) if run['epoch_cap'] else 5
            require(record['epochs_executed'] == expected, 'Continual initial5/update5 budget changed')
        elif key[1] == 'k1':
            expected = min(config['training']['epochs'], run['epoch_cap']) if run['epoch_cap'] else config['training']['epochs']
            require(record['epochs_executed'] == expected, 'k1 fixed epoch cap changed')
        else:
            require(bool(roles.get('validation')), 'k>1 calibration lacks prefix validation')
            cap = min(config['training']['epochs'], run['epoch_cap']) if run['epoch_cap'] else config['training']['epochs']
            require(record['epochs_executed'] <= cap, 'Calibration executed beyond the declared epoch cap')
            require(record['epochs_executed'] == cap or first_stop == record['epochs_executed'], 'k>1 fit ended before its cap without a legal prefix-only early stop')
    if config['task'] == 'continual':
        event_rows = [json.loads(line) for line in (output / 'events.jsonl').read_text(encoding='utf-8').splitlines()]
        for sid in run['participants']:
            previous = complete_map[(sid, 'initial_calibration')]['selected_state_sha256']
            day_units = sorted((int(unit[3:]), record) for (subject, unit), record in complete_map.items() if subject == sid and unit.startswith('day'))
            for day, record in day_units:
                require(record['pre_update_state_sha256'] == previous, 'A new/independent model was substituted between continual dates')
                previous = record['post_update_state_sha256']
            final = [row for row in event_rows if row.get('event') == 'trajectory_complete' and row.get('subject_id') == sid]
            require(len(final) == 1 and final[0]['final_state_sha256'] == previous, 'Final retention state mismatch')
        for (sid, unit), record in complete_map.items():
            if not unit.startswith('day'):
                continue
            day = int(unit[3:])
            ordered = [row for row in event_rows if row.get('subject_id') == sid and row.get('day_index') == day]
            require([row['event'] for row in ordered] == ['pre_update_predictions_locked', 'update_begin', 'post_update_predictions_locked'], 'Pre/update/post lock sequence changed')
            require(ordered[0]['current_date_labels_used_for_model_fitting'] is False, 'Pre-update label boundary changed')
            require(ordered[0]['state_sha256'] == record['pre_update_state_sha256'] == record['initial_state_sha256'], 'Pre-update state continuity mismatch')
            require(ordered[2]['state_sha256'] == record['post_update_state_sha256'] == record['selected_state_sha256'], 'Post-update state continuity mismatch')
    return {'schema': 'ppgbpbench.adaptation-audit.v1', 'status': 'passed', 'run_id': run['run_id'],
            'guard_version': AUDIT_GUARD_VERSION, 'auditor_sha256': file_sha256(Path(__file__)),
            'campaign_registry_sha256': REGISTRY_SHA,
            'run_metadata_sha256': file_sha256(output / 'run_metadata.json'), 'pilot': run['pilot'],
            'cohort': run['cohort'], 'task': config['task'], 'method': config['method'],
            'fitting_units': len(completed), 'prediction_groups': len(groups), 'predictions': sum(map(len, groups.values())),
            'not_established': ['Event-level cuff mapping', 'Actual acquisition-time label availability', 'Clinical prospective validation', 'Performance across unexecuted seeds or configurations']}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest-dir', type=Path, required=True)
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--utils-dir', type=Path, default=Path(__file__).resolve().parent.parent)
    p.add_argument('--settings-receipt', type=Path)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    result = audit(a.manifest_dir, a.run_dir, a.utils_dir, a.settings_receipt)
    if a.output.exists():
        raise FileExistsError('Refusing existing audit receipt')
    a.output.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result))
