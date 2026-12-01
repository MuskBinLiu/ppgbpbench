"""CPU-only ALL12-gated true-patient A06v3 analysis; preparation, no auto-run.

Both successful workers, all12 validation-budget and score audits, and independent
data-only reference must be bound before any raw model predictions are opened.
"""
from __future__ import annotations
import argparse
import csv
import datetime as dt
import gzip
import itertools
import json
from pathlib import Path
import sys
import uuid
import numpy as np
from v3_statistics_common import (B, BOOTSTRAP_SEED, CONSTANTS, MODELS, SEEDS, N_PATIENTS, N_CASES, N_WINDOWS, PINS,
    completed_twelve_gate, conditional_summary, patient_endpoints, read, require, selected_complete_budget, sha,
    shared_patient_weights, summarize_three_fits, v3_key_bytes, validate_campaign, validate_preflight)

sys.dont_write_bytecode = True
METRICS = ('patient_mean_BP_absolute_error', 'patient_macro_window_MAE')


def csv_rows(path):
    opener = gzip.open if str(path).endswith('.gz') else open
    with opener(path, 'rt', encoding='utf-8-sig', newline='') as f:
        yield from csv.DictReader(f)


def parse_identity(row):
    return [int(row['test_partition_index']), int(row['legacy_global_row']), row['patient_id'], row['caseid'],
            row['window_uid'], row['legacy_window_id'], float(row['target_sbp']), float(row['target_dbp'])]


def write_csv(path, records):
    require(bool(records), 'No scientific rows to publish')
    with Path(path).open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator='\n')
        writer.writeheader();writer.writerows(records)


def worker_gate(directory, terminal_sha, slot, queue, bind):
    directory = Path(directory).resolve()
    terminal_path = directory / 'terminal.json'
    bind(terminal_path, terminal_sha)
    terminal = read(terminal_path)
    require(terminal.get('status') == 'succeeded' and terminal.get('slot') == slot and terminal.get('slots') == 2, 'Worker is incomplete/failed or wrong slot; no score analysis')
    require(terminal.get('from_scratch_fits') == terminal.get('independent_scores') == 6 and terminal.get('automatic_restart') is False and terminal.get('legacy_launcher_invoked') is False, 'Worker did not finish six new independent fits/scores')
    require(terminal.get('queue_sha256') == PINS['queue'] and terminal.get('preflight_sha256') == PINS['preflight'] and terminal.get('identity_manifest_sha256') == PINS['identity_manifest'], 'Worker terminal belongs to another source cohort')
    require(terminal.get('active_child') is None and len(terminal.get('steps', [])) == 2 and all(r['exit_code'] == 0 for r in terminal['steps']), 'Worker actions did not both finish successfully')
    expected = [j['id'] for j in queue['jobs'][slot::2]]
    require(terminal['jobs'] == expected, 'Worker terminal job inventory differs')
    settings = directory / 'launch_settings.json';bind(settings, terminal['settings_sha256'])
    config = read(settings)
    require(config['slot'] == slot and config['slots'] == 2 and config['job_ids'] == expected and config['queue_sha256'] == PINS['queue'] and config['preflight_sha256'] == PINS['preflight'], 'Actual worker settings differ')
    bind(directory / 'driver.py', config['driver_sha256']);bind(directory / 'guard.py', config['guard_sha256'])
    bind(directory / 'six_fit_audit.json', terminal['fit_audit_sha256'])
    bind(directory / 'six_score_audit.json', terminal['score_audit_sha256'])
    audit = read(directory / 'six_score_audit.json')
    require(audit['fit_audit'] == read(directory / 'six_fit_audit.json'), 'Worker fit/score audit receipts differ')
    return audit


def analyze(args):
    stage, runs = Path(args.campaign_dir).resolve(), Path(args.runs_dir).resolve()
    queue = validate_campaign(stage);preflight = validate_preflight(args.preflight_json)
    output = Path(args.output_dir).resolve()
    require(not output.exists() and output.parent.is_dir(), 'Analysis output must be new under an existing parent')
    inputs = {}
    def bind(path, expected=None):
        path = Path(path).resolve();actual = sha(path)
        require(expected is None or actual == expected, 'Actual input SHA mismatch: ' + str(path))
        inputs[str(path)] = actual
    bind(args.preflight_json, PINS['preflight']);bind(stage / 'queue.json', PINS['queue']);bind(stage / 'package_manifest.json', PINS['package_manifest'])
    # This must precede opening any model prediction/metric files.
    audits = [worker_gate(getattr(args, 'slot' + str(s) + '_dir'), getattr(args, 'slot' + str(s) + '_terminal_sha256'), s, queue, bind) for s in (0, 1)]
    fit_audits, score_audits, common_stream = completed_twelve_gate(audits, queue)
    for job in queue['jobs']:
        directory = runs / job['id'];audit = fit_audits[job['id']]
        for name, key in [('fit_started.json', 'fit_started_sha256'), ('selection_frozen.json', 'selection_frozen_sha256'), ('history.json', 'history_sha256'), ('best.pt', 'best_checkpoint_sha256')]:
            bind(directory / name, audit[key])
        start, selection, history = [read(directory / name) for name in ('fit_started.json', 'selection_frozen.json', 'history.json')]
        config_path = stage / job['config'];bind(config_path, job['config_sha256']);config = read(config_path)
        require(start['job'] == job and start['initialization'] == 'from_scratch' and start['legacy_fit_or_checkpoint_reused'] is False and start['source_test_selection'] is False and start['true_patient_disjoint'] is True, 'Fit lineage/selection changed')
        require(start['queue_sha256'] == PINS['queue'] and start['preflight_sha256'] == PINS['preflight'] and start['config_sha256'] == job['config_sha256'] and start['windows_manifest_sha256'] == preflight['windows_manifest_sha256'], 'Fit metadata does not bind the reviewed v3 configuration/data')
        require(start['optimization_seed'] == job['optimization_seed'] and start['split_seed'] == 42 and start['identity_manifest_sha256'] == PINS['identity_manifest'] and audit['config_sha256'] == job['config_sha256'], 'Fit seed/config/actual-patient identity mismatch')
        epoch, value = selected_complete_budget(history['val_mean_mae'], int(config['training']['epochs']), config['training'].get('early_stopping_patience'))
        require(selection['selection_partition'] == 'true_patient_grouped_source_val' and selection['source_test_metrics_used_for_selection'] is False and selection['legacy_fit_or_checkpoint_reused'] is False, 'Validation-only selection boundary changed')
        require((selection['best_epoch'], selection['best_validation_mean_mae'], selection['epochs_run']) == (epoch, value, len(history['val_mean_mae'])), 'Validation-best or full fit budget mismatch')
        require(selection['job_id'] == job['id'] and selection['optimization_seed'] == job['optimization_seed'] and selection['split_seed'] == 42 and selection['identity_manifest_sha256'] == PINS['identity_manifest'] and selection['windows_manifest_sha256'] == preflight['windows_manifest_sha256'], 'Selected job/data identity changed')
        require(selection['config_sha256'] == job['config_sha256'] and selection['best_checkpoint_sha256'] == audit['best_checkpoint_sha256'] and selection['minimum_improvement'] == .005, 'Selected config/checkpoint/minimum-improvement differs')
    reference_root = Path(args.reference_dir).resolve();reference_receipt_path = reference_root / 'reference_receipt.json'
    bind(reference_receipt_path, args.reference_receipt_sha256);reference = read(reference_receipt_path)
    require(reference.get('schema') == 'ppgbpbench.A06v3-source-data-reference.v1' and reference.get('status') == 'passed_independent_data_only_export', 'Independent completed v3 reference required')
    require(reference['queue_sha256'] == PINS['queue'] and reference['preflight_sha256'] == PINS['preflight'] and reference['identity_manifest_sha256'] == PINS['identity_manifest'] and reference['scoring_key_and_target_sha256'] == common_stream, 'Independent reference/test stream mismatch')
    require((reference['patients'], reference['cases'], reference['windows']) == (N_PATIENTS, N_CASES, N_WINDOWS) and reference['PPG_weights_predictions_or_model_scores_read'] is False and reference['test_errors_or_performance_computed'] is False and reference['old_cohort_or_constant_used'] is False, 'Reference cohort/independence differs')
    require(reference['exporter_sha256'] == sha(Path(__file__).with_name('export_v3_reference_cpu.py')) and reference['common_helpers_sha256'] == sha(Path(__file__).with_name('v3_statistics_common.py')), 'Reference tool version differs')
    require(reference['new_train_constant']['training_only'] is True and reference['new_train_constant']['predeclared_values'] == list(CONSTANTS), 'Wrong cohort training constant')
    reference_path = reference_root / reference['reference_file'];bind(reference_path, reference['reference_sha256'])
    keys = [parse_identity(r) for r in csv_rows(reference_path)]
    require(len(keys) == N_WINDOWS and len({r[4] for r in keys}) == N_WINDOWS and [r[0] for r in keys] == list(range(0, 798958, 4)), 'Reference UID/index multiplicity differs')
    patients = sorted({r[2] for r in keys}, key=int);lookup = {p: i for i, p in enumerate(patients)}
    require(len(patients) == N_PATIENTS and len({r[3] for r in keys}) == N_CASES, 'Reference patient/case coverage differs')
    digest = __import__('hashlib').sha256()
    counts = np.zeros(N_PATIENTS);constant_signed = np.zeros((N_PATIENTS,2));constant_absolute = np.zeros_like(constant_signed)
    for r in keys:
        digest.update(v3_key_bytes(r));i=lookup[r[2]];diff=np.asarray(CONSTANTS)-np.array(r[6:8]);counts[i]+=1;constant_signed[i]+=diff;constant_absolute[i]+=np.abs(diff)
    require(digest.hexdigest() == common_stream, 'Reference parsed key/target SHA differs')
    baseline = patient_endpoints(counts,constant_signed,constant_absolute)
    weights, weights_sha = shared_patient_weights(patients)
    fitted, summary_rows, paired_rows, seeds_rows, conditional_rows, audit_rows = {}, [], [], [], [], []
    def add_summary(model, seed, metric, errors):
        point, ci, boot = conditional_summary(errors,weights)
        for j,bp in enumerate(('SBP','DBP','Mean')):
            summary_rows.append({'model':model,'optimization_seed':seed,'metric':metric,'component':bp,'estimate':float(point[j]),'CI95_low':float(ci[0,j]),'CI95_high':float(ci[1,j]),'patients':N_PATIENTS,'cases':N_CASES,'windows':N_WINDOWS,'CI_scope':'patient_sampling_conditional_on_this_fit','bootstrap_draws':B,'bootstrap_seed':BOOTSTRAP_SEED})
        return point,ci,boot
    baseline_boot = {metric:add_summary('new_v3_training_mean_constant','fixed',metric,baseline[metric])[2] for metric in METRICS}
    for job in queue['jobs']:
        directory=runs/job['id'];audit=score_audits[job['id']]
        metric_path=directory/'source_test_metrics.json';prediction_path=directory/'source_test_predictions.csv.gz'
        bind(metric_path,audit['score_receipt_sha256']);bind(prediction_path,audit['predictions_sha256']);scored=read(metric_path)
        require(scored['job_id']==job['id'] and scored['selection_frozen_sha256']==inputs[str((directory/'selection_frozen.json').resolve())] and scored['best_checkpoint_sha256']==fit_audits[job['id']]['best_checkpoint_sha256'], 'Independent score checkpoint/selection binding differs')
        require(scored['checkpoint_selection_used_test'] is False and scored['legacy_test_counts_reused'] is False and scored['legacy_fit_or_checkpoint_reused'] is False and scored['scoring_key_and_target_sha256']==common_stream, 'Scoring lineage changed')
        require(scored['optimization_seed'] == job['optimization_seed'] and scored['split_seed'] == 42 and scored['source_test_stride'] == 4 and scored['identity_manifest_sha256'] == PINS['identity_manifest'] and scored['windows_manifest_sha256'] == preflight['windows_manifest_sha256'], 'Independent score seed/identity/stride differs')
        require((scored['windows'], scored['true_patients'], scored['cases']) == (N_WINDOWS, N_PATIENTS, N_CASES) and scored['predictions_sha256'] == audit['predictions_sha256'], 'Score receipt prediction/cohort binding differs')
        signed=np.zeros((N_PATIENTS,2));absolute=np.zeros_like(signed);observed=np.zeros(N_PATIENTS);digest=__import__('hashlib').sha256();n=0
        for row in csv_rows(prediction_path):
            require(n<N_WINDOWS,'Extra prediction row');identity=parse_identity(row)
            require(identity==keys[n],'Prediction UID/order/patient/case/label differs from independent reference')
            prediction=np.array([float(row['pred_sbp']),float(row['pred_dbp'])]);require(np.isfinite(prediction).all(),'Nonfinite new source predictions')
            error=prediction-np.array(identity[6:8]);i=lookup[identity[2]];observed[i]+=1;signed[i]+=error;absolute[i]+=np.abs(error);digest.update(v3_key_bytes(identity));n+=1
        require(n==N_WINDOWS and np.array_equal(observed,counts) and digest.hexdigest()==common_stream,'Incomplete or changed patient prediction stream')
        errors=patient_endpoints(counts,signed,absolute);fitted[job['model'],job['optimization_seed']]=errors
        require(np.allclose(errors['patient_macro_window_MAE'].mean(axis=0)[:2],scored['metrics']['true_patient_equal_weight_mae'],rtol=0,atol=1e-8),'Raw prediction arithmetic does not reproduce independent scorer')
        for metric in METRICS:
            add_summary(job['model'],job['optimization_seed'],metric,errors[metric])
            delta=errors[metric]-baseline[metric];point,ci,_=conditional_summary(delta,weights)
            for j,bp in enumerate(('SBP','DBP','Mean')):paired_rows.append({'aggregation':'specified_single_fit','left_model':job['model'],'right_model':'new_v3_training_mean_constant','optimization_seed':job['optimization_seed'],'metric':metric,'component':bp,'left_minus_right':float(point[j]),'CI95_low':float(ci[0,j]),'CI95_high':float(ci[1,j]),'patients':N_PATIENTS,'CI_scope':'paired_patient_sampling_conditional_on_specified_fits'})
        audit_rows.append({'job_id':job['id'],'source_test_metrics_sha256':audit['score_receipt_sha256'],'predictions_sha256':audit['predictions_sha256'],'checkpoint_sha256':fit_audits[job['id']]['best_checkpoint_sha256'],'patient_windows_identical_to_reference':True})
    require(len(fitted)==12,'Missing new model-seed fit')
    model_mean={}
    for model in MODELS:
        for metric in METRICS:
            value=summarize_three_fits(np.array([fitted[model,seed][metric] for seed in SEEDS]),weights);model_mean[model,metric]=value['mean_patient_errors']
            for j,bp in enumerate(('SBP','DBP','Mean')):
                seeds_rows.append({'model':model,'metric':metric,'component':bp,'seed42':float(value['three_seed_points'][0,j]),'seed43':float(value['three_seed_points'][1,j]),'seed44':float(value['three_seed_points'][2,j]),'three_seed_mean':float(value['point'][j]),'seed_SD_ddof1':float(value['seed_SD_ddof1'][j]),'n_seeds':3,'scope':'descriptive_between_three_completed_fits'})
                conditional_rows.append({'model':model,'metric':metric,'component':bp,'estimate':float(value['point'][j]),'CI95_low':float(value['CI95'][0,j]),'CI95_high':float(value['CI95'][1,j]),'patients':N_PATIENTS,'n_fits':3,'CI_scope':'patient_sampling_conditional_on_these_three_fits; not_training_seed_population_uncertainty'})
    pairs=list(itertools.combinations(MODELS,2))+[(m,'new_v3_training_mean_constant') for m in MODELS]
    for left,right in pairs:
        for metric in METRICS:
            left_errors=model_mean[left,metric];right_errors=baseline[metric] if right=='new_v3_training_mean_constant' else model_mean[right,metric]
            point,ci,_=conditional_summary(left_errors-right_errors,weights)
            for j,bp in enumerate(('SBP','DBP','Mean')):paired_rows.append({'aggregation':'average_patient_errors_across_three_fits','left_model':left,'right_model':right,'optimization_seed':'42/43/44','metric':metric,'component':bp,'left_minus_right':float(point[j]),'CI95_low':float(ci[0,j]),'CI95_high':float(ci[1,j]),'patients':N_PATIENTS,'CI_scope':'paired_patient_sampling_conditional_on_these_three_fits_per_model'})
    # Inputs are immutable even if a caller points at actively changing output dirs.
    for path,expected in inputs.items():require(sha(path)==expected,'Analysis input changed during reading')
    staging=output.with_name(output.name+'.staging_'+uuid.uuid4().hex[:10]);staging.mkdir()
    for name,records in [('per_fit_patient_CIs.csv',summary_rows),('three_seed_descriptive_mean_SD.csv',seeds_rows),('three_fit_mean_patient_conditional_CIs.csv',conditional_rows),('paired_patient_differences.csv',paired_rows)]:write_csv(staging/name,records)
    report={'schema':'ppgbpbench.A06v3-twelvefit-patient-statistics.v1','status':'completed_all_twelve_new_fits_and_independent_scores','created_utc':dt.datetime.now(dt.timezone.utc).isoformat(),'protocol':'new patient-grouped A06v3, strictly separate from historical S665/S630','patients':N_PATIENTS,'cases':N_CASES,'test_windows':N_WINDOWS,'new_train_only_constants':list(CONSTANTS),'models':list(MODELS),'optimization_seeds':list(SEEDS),'split_seed':42,'bootstrap':{'draws':B,'seed':BOOTSTRAP_SEED,'draw_weights_sha256':weights_sha,'unit':'actual_patient_cluster','shared_draws_across_models_seeds_endpoints_BP_and_constant':True},'actual_fit_score_audits':audit_rows,'common_key_target_sha256':common_stream,'inputs':inputs,'tool_sha256':{p.name:sha(p) for p in [Path(__file__),Path(__file__).with_name('v3_statistics_common.py'),Path(__file__).with_name('export_v3_reference_cpu.py')]},'outputs':{p.name:sha(p) for p in staging.iterdir()},'limits':['All intervals are pointwise and conditional on the specified completed fits; no multiplicity/winner-selection correction.','Three-seed SD(ddof1,n3) is descriptive; conditional test-patient CIs do not include training-seed population uncertainty.','Three-fit mean averages each patient error, not predictions; it is not an ensemble.','641x3 is never treated as independent people.','No paired inference against historical630/187191 or historical665case/193531 cohorts.','Only4representative architectures repeated; no extension to all25 or clinical-device validation.']}
    (staging/'analysis_provenance.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf-8');staging.rename(output)
    print(json.dumps({'status':report['status'],'output_dir':str(output),'provenance_sha256':sha(output/'analysis_provenance.json')},indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('campaign-dir','preflight-json','runs-dir','reference-dir','reference-receipt-sha256','slot0-dir','slot0-terminal-sha256','slot1-dir','slot1-terminal-sha256','output-dir'):
        parser.add_argument('--'+key,required=True)
    analyze(parser.parse_args())
