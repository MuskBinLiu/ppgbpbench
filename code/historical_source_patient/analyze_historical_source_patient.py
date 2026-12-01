"""Gated CPU reanalysis of immutable historical saved sufficient statistics.

No training or inference. Identity freeze is checked BEFORE any model file opens.
"""
from __future__ import annotations
import argparse
import collections
import csv
import datetime as dt
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys
import uuid

import numpy as np
import pandas as pd
from prepare_identity_subset import MANIFEST_SHA, numeric_id, record_bytes, require, sha
from patient_cluster_statistics import ESTIMANDS, draw_weights, evaluate, grouped_components, rank_correlations, verify_freeze

sys.dont_write_bytecode = True
ROOT_FREEZE_SHA = '3ab3e8f3a67cc332eb90b97346eaee5473a18b7bb7ba19ae2f401e03234f69fe'
CANDIDATE_SHA = '1725d9b3838a860e7235a8da84a8006fe5ab936979a08f35a1ccb387a817199f'
PARTICIPANT_SHA = 'fea7fd21619e64daaa42022198c8df80045633a34a67aea1200f17b85f1eef41'
IDENTITY_SHA = 'c8b221f9f6726fbcf13c74022b5dbad9dfc41fddefdd2d0331d88965d3674d71'
BOARD_SHA = '6d07cc3b36561194971ecb31bbe945d8a11ea7eeb2ee1603feb3607ae1636bd0'
TRAIN_RECEIPT_SHA = '84f73a32135a8c456f13f6e6363760eafb268a1cb622bbb79cf02d92284f7257'
ANCHOR_LABEL_SHA = '0e367c6d367804cffe8c92c263a381f33ed3a4ed645a31791b057c42ca41d122'
ANCHOR_CSV_SHA = '400ada26f73725fe265404c0628e04ff41a4a2c65c3dcb6944246b9e363580e9'
CONSTANTS = np.array([117.7934875746903, 63.814220455939314])
TARGETS = ['MIMIC-III', 'CAS-BP', 'Aurora-BP', 'Ring-Dynamic']
EXPECTED_TARGET = {'MIMIC-III': (3325, 10156940), 'CAS-BP': (1047, 233006), 'Aurora-BP': (548, 72088), 'Ring-Dynamic': (100, 15405)}
B, SEED = 2000, 20261127


def rows(path):
    opener = gzip.open if str(path).endswith('.gz') else open
    with opener(path, 'rt', encoding='utf-8-sig', newline='') as f:
        yield from csv.DictReader(f)


def bind_gate(freeze_path, candidate_path):
    require(sha(freeze_path) == ROOT_FREEZE_SHA, 'Root freeze SHA changed')
    require(sha(candidate_path) == CANDIDATE_SHA, 'Identity candidate SHA changed')
    freeze = json.loads(Path(freeze_path).read_text('utf-8'))
    candidate = json.loads(Path(candidate_path).read_text('utf-8'))
    verify_freeze(freeze, sha(candidate_path), candidate['artifacts']['test_unseen_stride4_identity.csv.gz']['identity_sha256'])
    require(freeze['artifact_bindings'] == candidate['artifacts'], 'Freeze/artifact bindings differ')
    for name, value in candidate['artifacts'].items():
        require(sha(Path(candidate_path).parent / name) == value['file_sha256'], 'Identity artifact SHA changed')
    return freeze, candidate


def legacy_case_key(case):
    return hashlib.sha256(('ppgbpbench.master.20261023|VitalDB|' + str(case)).encode()).hexdigest()[:24]


def reconstruct_reference(manifest, frozen_keys, anchor_csv):
    """Verify canonical saved keys and float32-equivalent manifest labels.

    Keep exact historical CSV labels for historical arithmetic. Their decimal
    serialization need not equal the binary float32 value when parsed float64.
    """
    require(sha(manifest) == MANIFEST_SHA['test'], 'Original test manifest changed')
    require(sha(anchor_csv) == ANCHOR_CSV_SHA, 'Exact historical P20 anchor SHA differs')
    identity = list(rows(frozen_keys))
    require(len(identity) == 193531, 'Legacy frozen window count differs')
    frames, ordinal = [], 0
    for chunk in pd.read_csv(manifest, usecols=['subject_id', 'window_id', 'sbp', 'dbp'], dtype={'subject_id': str, 'window_id': str}, chunksize=100000):
        positions = np.arange(ordinal, ordinal + len(chunk))
        chosen = chunk.loc[positions % 4 == 0].copy()
        chosen['sbp'] = chosen['sbp'].to_numpy(dtype=np.float32).astype(np.float64)
        chosen['dbp'] = chosen['dbp'].to_numpy(dtype=np.float32).astype(np.float64)
        chosen['source_index'] = positions[positions % 4 == 0]
        frames.append(chosen); ordinal += len(chunk)
    require(ordinal == 774121, 'Original test manifest length differs')
    frame = pd.concat(frames, ignore_index=True)
    for i, row in enumerate(frame.itertuples(index=False)):
        frozen = identity[i]
        require(numeric_id(row.subject_id) == frozen['case_id'] and str(row.window_id) == frozen['window_id'] and int(row.source_index) == int(frozen['source_index']), 'Reconstructed reference keys differ from frozen identity')
    anchor = pd.read_csv(anchor_csv, dtype={'subject_id': str, 'window_id': str}, keep_default_na=False)
    require(len(anchor) == len(frame) and set(['subject_id', 'window_id', 'sbp', 'dbp']) <= set(anchor), 'Historical anchor columns/coverage differ')
    require(np.array_equal(anchor[['subject_id', 'window_id']].to_numpy(), frame[['subject_id', 'window_id']].to_numpy()), 'Exact saved anchor keys differ from identity-only global stride selection')
    require(np.isfinite(anchor[['sbp', 'dbp']].to_numpy(dtype=np.float64)).all(), 'Nonfinite canonical reference')
    require(np.array_equal(anchor[['sbp', 'dbp']].to_numpy(dtype=np.float32), frame[['sbp', 'dbp']].to_numpy(dtype=np.float32)), 'Historical anchor labels are not float32-equivalent to original manifest')
    frame[['sbp', 'dbp']] = anchor[['sbp', 'dbp']]
    # Reproduce archived exact ordered key/label hash, including parser conventions.
    records = np.empty(len(frame), dtype=[('ordinal', '<u8'), ('h1', '<u8'), ('h2', '<u8'), ('sbp', '<f8'), ('dbp', '<f8')])
    records['ordinal'] = np.arange(len(frame), dtype='<u8')
    keys = frame[['subject_id', 'window_id']]
    for field, seed in [('h1', '0123456789123456'), ('h2', 'fedcba9876543210')]:
        records[field] = pd.util.hash_pandas_object(keys, index=False, hash_key=seed).to_numpy(dtype='<u8')
    records['sbp'], records['dbp'] = frame['sbp'], frame['dbp']
    observed = hashlib.sha256(records.tobytes()).hexdigest()
    require(observed == ANCHOR_LABEL_SHA, 'Exact canonical saved key/label hash differs; stop rather than guess')
    case_ids = sorted({r['case_id'] for r in identity}, key=int)
    mapping = {r['case_id']: r['patient_id'] for r in identity}
    unseen = {r['case_id'] for r in identity if r['strict_unseen_patient'] == '1'}
    data = {}
    for case, group in frame.groupby('subject_id', sort=False):
        case = numeric_id(case)
        values = group[['sbp', 'dbp']].to_numpy(dtype=np.float64)
        diff = CONSTANTS - values
        data[case] = {'n': len(values), 'target_sum': values.sum(axis=0), 'target_sq_sum': (values * values).sum(axis=0),
                      'error_sum': diff.sum(axis=0), 'abs_error_sum': np.abs(diff).sum(axis=0)}
    return case_ids, mapping, unseen, data, observed


def source_arrays(group, case_ids, reference):
    output = {'n': [], 'error_sum': [], 'abs_error_sum': []}
    expected_ids = {legacy_case_key(c) for c in case_ids}
    require(set(group) == expected_ids, 'Model case pseudonyms do not map one-to-one to frozen true case IDs')
    for case in case_ids:
        pair = group[legacy_case_key(case)]
        require(set(pair) == {'sbp', 'dbp'}, 'Missing BP component for historical case')
        n = [int(pair[bp]['n_windows']) for bp in ('sbp', 'dbp')]
        require(n[0] == n[1] == reference[case]['n'], 'Model/reference case window count mismatch')
        error, absolute = [], []
        for j, bp in enumerate(('sbp', 'dbp')):
            row = pair[bp]
            for field in ('target_sum', 'target_sq_sum'):
                require(math.isclose(float(row[field]), reference[case][field][j], rel_tol=3e-12, abs_tol=3e-8), 'Model/canonical target sufficient statistics differ')
            require(math.isclose(float(row['pred_sum']) - float(row['target_sum']), float(row['error_sum']), rel_tol=3e-10, abs_tol=1e-7), 'Signed-error sum inconsistent with saved prediction/reference sums')
            require(math.isclose(abs(float(row['error_sum']) / n[0]), float(row['subject_mean_error']), rel_tol=3e-11, abs_tol=3e-10), 'Legacy case endpoint does not reproduce')
            error.append(float(row['error_sum'])); absolute.append(float(row['abs_error_sum']))
        output['n'].append(n[0]); output['error_sum'].append(error); output['abs_error_sum'].append(absolute)
    return {key: np.asarray(value, dtype=np.float64) for key, value in output.items()}


def write_csv(path, records):
    require(bool(records), 'No analysis rows to write')
    with Path(path).open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator='\n')
        writer.writeheader(); writer.writerows(records)


def interval(values):
    valid = np.asarray(values)[np.isfinite(values)]
    require(valid.size > 0, 'No defined bootstrap rank correlations')
    q = np.quantile(valid, [.025, .975])
    return float(q[0]), float(q[1]), int(valid.size)


def main(args):
    # Never reorder: this gate must precede ANY model score file read.
    freeze, candidate = bind_gate(Path(args.freeze_json), Path(args.identity_candidate_json))
    master, destination = Path(args.master_dir).resolve(), Path(args.output_dir).resolve()
    require(not destination.exists(), 'Output must be new')
    fixed_inputs = {'participant_scores.csv': PARTICIPANT_SHA, 'cohort_window_identity_checks.json': IDENTITY_SHA, 'source_target_long.csv': BOARD_SHA}
    for name, expected in fixed_inputs.items():
        require(sha(master / name) == expected, 'Immutable historical master artifact changed: ' + name)
    constant_receipt = Path(args.training_provenance_json)
    require(sha(constant_receipt) == TRAIN_RECEIPT_SHA, 'Historical train-only constant provenance changed')
    # This is the old certified train constant; never substitute A06v3 train means.
    cases, patient_map, unseen, reference, label_sha = reconstruct_reference(Path(args.test_manifest_csv), Path(args.identity_candidate_json).parent / 'test_legacy_stride4_identity.csv.gz', Path(args.source_anchor_csv))
    identity_audit = json.loads((master / 'cohort_window_identity_checks.json').read_text('utf-8'))
    require(identity_audit['status'] == 'passed', 'Historical saved-record identity receipt failed')
    checks = {(r['domain'], r['model_key']): r for r in identity_audit['checks']}
    by_domain = {d: {} for d in ['VitalDB'] + TARGETS}
    for row in rows(master / 'participant_scores.csv'):
        d = row['domain']
        if d not in by_domain or row['target'] not in ('sbp', 'dbp'):
            continue
        group = by_domain[d].setdefault(row['model_key'], {}).setdefault(row['participant_id'], {})
        require(row['target'] not in group, 'Duplicate saved case/provided-ID model target')
        group[row['target']] = row
    models = sorted(by_domain['VitalDB'])
    require(len(models) == 25, 'Historical model inventory differs')
    board = {(r['domain'], r['model_key'], r['target']): r for r in rows(master / 'source_target_long.csv')}
    source = {model: source_arrays(by_domain['VitalDB'][model], cases, reference) for model in models}
    source['training_mean_constant'] = {'n': np.array([reference[c]['n'] for c in cases]),
                                         'error_sum': np.array([reference[c]['error_sum'] for c in cases]),
                                         'abs_error_sum': np.array([reference[c]['abs_error_sum'] for c in cases])}
    for model in models:
        check = checks[('VitalDB', model)]
        require(check['status'] in ('matched', 'canonical') and check['selected_rows'] == 193531 and check['selected_subjects'] == 665 and check['ordered_key_label_sha256'] == label_sha, 'Source saved-record identity does not match reconstructed canonical anchor')
        value = source[model]
        for j, bp in enumerate(('sbp', 'dbp')):
            for field, point in [('subject_mean_error', np.mean(np.abs(value['error_sum'][:, j] / value['n']))), ('subject_macro_window_mae', np.mean(value['abs_error_sum'][:, j] / value['n']))]:
                require(math.isclose(float(point), float(board[('VitalDB', model, bp)][field]), rel_tol=3e-11, abs_tol=3e-10), 'Historical full-pool case point not reproduced')
    streams = np.random.SeedSequence(SEED).spawn(6)
    estimates, boots, summary, differences, rank_rows, sampling = {}, {}, [], [], [], {}
    for cohort, stream in zip(('full_legacy_test', 'strict_unseen_test'), streams[:2]):
        indices = np.array([i for i, c in enumerate(cases) if cohort == 'full_legacy_test' or c in unseen])
        selected_cases = [cases[i] for i in indices]
        selected_patients = [patient_map[c] for c in selected_cases]
        people = sorted(set(selected_patients), key=int)
        expected = candidate['test_cohorts'][cohort]
        require(len(people) == expected['patients'] and len(indices) == expected['cases'], 'Frozen cohort membership mismatch')
        weights, weights_sha = draw_weights(people, B, stream)
        sampling[cohort] = {'unit': 'actual_patient_cluster', 'patients': len(people), 'cases': len(indices), 'windows': expected['historical_stride4_windows'], 'spawn_key': list(stream.spawn_key), 'draw_weights_sha256': weights_sha}
        estimates[cohort], boots[cohort] = {}, {}
        for model in models + ['training_mean_constant']:
            value = source[model]
            p, parts = grouped_components(selected_cases, selected_patients, value['n'][indices], value['error_sum'][indices], value['abs_error_sum'][indices])
            require(p == people and int(value['n'][indices].sum()) == expected['historical_stride4_windows'], 'Patient aggregation or window coverage differs')
            for metric, components in parts.items():
                point, boot, ci = evaluate(*components, weights)
                estimates[cohort][model, metric] = point
                boots[cohort][model, metric] = boot
                for j, bp in enumerate(('SBP', 'DBP', 'Mean')):
                    summary.append({'cohort': cohort, 'model_key': model, 'metric': metric, 'component': bp, 'estimate': float(point[j]), 'CI95_low': float(ci[0, j]), 'CI95_high': float(ci[1, j]), 'n_patients': len(people), 'n_cases': len(indices), 'n_windows': expected['historical_stride4_windows'], 'bootstrap_draws': B, 'seed': SEED, 'CI_unit': 'actual_patient_cluster_conditional_on_historical_fit'})
        for model in models:
            for metric in ESTIMANDS:
                delta = estimates[cohort][model, metric] - estimates[cohort]['training_mean_constant', metric]
                delta_boot = boots[cohort][model, metric] - boots[cohort]['training_mean_constant', metric]
                ci = np.quantile(delta_boot, [.025, .975], axis=0)
                for j, bp in enumerate(('SBP', 'DBP', 'Mean')):
                    differences.append({'cohort': cohort, 'model_key': model, 'reference': 'training_mean_constant', 'metric': metric, 'component': bp, 'model_minus_reference': float(delta[j]), 'CI95_low': float(ci[0, j]), 'CI95_high': float(ci[1, j]), 'n_patients': len(people), 'bootstrap_draws': B, 'seed': SEED})
    external_points, external_boots = {}, {}
    for domain, stream in zip(TARGETS, streams[2:]):
        groups = by_domain[domain]
        require(sorted(groups) == models, 'External model inventory differs')
        ids = sorted(groups[models[0]])
        n_ids, n_windows = EXPECTED_TARGET[domain]
        require(len(ids) == n_ids, 'External provided-ID count differs')
        target_values = np.empty((len(ids), len(models)))
        hashes = set()
        for j, model in enumerate(models):
            require(set(groups[model]) == set(ids), 'External provided-ID cohort differs across models')
            check = checks[(domain, model)]
            require(check['status'] in ('matched', 'canonical') and check['selected_rows'] == n_windows and check['selected_subjects'] == n_ids, 'External identity count differs')
            hashes.add(check['ordered_key_label_sha256'])
            require(sum(int(groups[model][pid]['sbp']['n_windows']) for pid in ids) == n_windows, 'External window count differs')
            for i, pid in enumerate(ids):
                row = groups[model][pid]['sbp']; ref = groups[models[0]][pid]['sbp']
                require(int(row['n_windows']) == int(ref['n_windows']), 'External per-ID window count differs')
                for field in ('target_sum', 'target_sq_sum'):
                    require(math.isclose(float(row[field]), float(ref[field]), rel_tol=3e-12, abs_tol=3e-8), 'External per-ID target differs')
                target_values[i, j] = abs(float(row['error_sum']) / int(row['n_windows']))
            require(math.isclose(target_values[:, j].mean(), float(board[(domain, model, 'sbp')]['subject_mean_error']), rel_tol=3e-11, abs_tol=3e-10), 'External historical point not reproduced')
        require(len(hashes) == 1, 'External saved-record hash differs across models')
        weights, weights_sha = draw_weights(ids, B, stream)
        external_points[domain], external_boots[domain] = target_values.mean(axis=0), weights @ target_values / len(ids)
        sampling[domain] = {'unit': 'authenticated_dataset_provided_ID', 'provided_ID_count': len(ids), 'windows': n_windows, 'spawn_key': list(stream.spawn_key), 'draw_weights_sha256': weights_sha, 'ordered_key_label_sha256': next(iter(hashes)), 'cross_domain_person_pairing': False}
    for cohort in estimates:
        for metric in ESTIMANDS[:4]:
            source_point = np.array([estimates[cohort][model, metric][0] for model in models])
            source_boot = np.column_stack([boots[cohort][model, metric][:, 0] for model in models])
            for domain in TARGETS:
                point = float(rank_correlations(source_point, external_points[domain]))
                low, high, valid = interval(rank_correlations(source_boot, external_boots[domain]))
                rank_rows.append({'cohort': cohort, 'comparison': 'source_to_external', 'source_metric': metric, 'right_metric': 'provided_ID_equal_absolute_mean_BP_error', 'right_domain': domain, 'component': 'SBP', 'n_models': 25, 'Spearman_rho': point, 'CI95_low': low, 'CI95_high': high, 'defined_bootstrap_draws': valid, 'bootstrap_draws': B, 'seed': SEED})
        for left, right in ((ESTIMANDS[0], ESTIMANDS[1]), (ESTIMANDS[2], ESTIMANDS[3])):
            a = np.array([estimates[cohort][m, left][0] for m in models]); b = np.array([estimates[cohort][m, right][0] for m in models])
            aa = np.column_stack([boots[cohort][m, left][:, 0] for m in models]); bb = np.column_stack([boots[cohort][m, right][:, 0] for m in models])
            low, high, valid = interval(rank_correlations(aa, bb))
            rank_rows.append({'cohort': cohort, 'comparison': 'source_endpoint_agreement', 'source_metric': left, 'right_metric': right, 'right_domain': 'VitalDB', 'component': 'SBP', 'n_models': 25, 'Spearman_rho': float(rank_correlations(a, b)), 'CI95_low': low, 'CI95_high': high, 'defined_bootstrap_draws': valid, 'bootstrap_draws': B, 'seed': SEED})
    staging = destination.with_name(destination.name + '.staging_' + uuid.uuid4().hex[:10])
    staging.mkdir(parents=True)
    write_csv(staging / 'source_models_patient_cluster_CIs.csv', summary)
    write_csv(staging / 'source_models_minus_training_constant_paired.csv', differences)
    write_csv(staging / 'source_rank_patient_cluster_CIs.csv', rank_rows)
    # Preserve a complete explicit true-patient mapping without overwriting legacy IDs.
    write_csv(staging / 'case_to_patient_analysis_mapping.csv', [{'case_id': c, 'historical_case_pseudonym': legacy_case_key(c), 'patient_id': patient_map[c], 'strict_unseen_patient': int(c in unseen), 'n_stride4_windows': reference[c]['n']} for c in cases])
    inputs = [Path(args.freeze_json), Path(args.identity_candidate_json), Path(args.test_manifest_csv), Path(args.source_anchor_csv), Path(args.source_anchor_csv).parent / 'download_receipt.json', constant_receipt] + [master / n for n in fixed_inputs] + [Path(__file__), Path(__file__).with_name('patient_cluster_statistics.py')]
    report = {'schema': 'ppgbpbench.historical-source-actual-patient-reanalysis.v1', 'status': 'completed_historical_saved_statistics_identity_sensitivity', 'created_utc': dt.datetime.now(dt.timezone.utc).isoformat(), 'models': models, 'constant_baseline': {'values_SBP_DBP': CONSTANTS.tolist(), 'source': 'certified original historical train manifest only; not A06v3'}, 'cohorts': candidate['test_cohorts'], 'sampling': sampling, 'bootstrap_draws': B, 'seed': SEED, 'canonical_reference_reconstruction': {'test_manifest_stride': 4, 'label_dtype': 'Exact parsed historical CSV labels retained for arithmetic; checked for exact float32 equivalence to original manifest/source-loader labels', 'ordered_saved_key_label_sha256': label_sha, 'matches_historical_anchor_exactly': True}, 'archived_prediction_input_provenance': identity_audit, 'inputs': [{'path': str(p), 'sha256': sha(p)} for p in inputs], 'outputs': {p.name: {'sha256': sha(p), 'bytes': p.stat().st_size} for p in staging.iterdir()}, 'limits': ['Historical models were trained on case-disjoint partitions with actual-patient overlap; neither this sensitivity analysis nor the corrected CI certifies patient-disjoint historical training or checkpoint selection.', 'Identity exclusion was frozen before this recomputation, not before the original historical model scores existed.', 'All CIs condition on the historical fitted implementations; they do not include training-seed variability.', 'External ranks retain authenticated dataset-provided IDs and are independent across datasets; no cross-domain patient pairing or universal case relabelling.', 'Full versus strict-unseen cohorts do not support paired cross-cohort superiority claims.', 'Saved sufficient statistics and archived prediction provenance are reused; this is not new inference or raw-waveform/preprocessing authentication.'], 'result_rows': {'source_CI': len(summary), 'paired_constant': len(differences), 'rank_CI': len(rank_rows)}, 'runtime': {'python': sys.version, 'numpy': np.__version__, 'pandas': pd.__version__}}
    (staging / 'analysis_provenance.json').write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')
    staging.rename(destination)
    print(json.dumps({'status': report['status'], 'output_dir': str(destination), 'rows': report['result_rows'], 'provenance_sha256': sha(destination / 'analysis_provenance.json')}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('freeze-json', 'identity-candidate-json', 'master-dir', 'test-manifest-csv', 'source-anchor-csv', 'training-provenance-json', 'output-dir'):
        parser.add_argument('--' + name, required=True)
    main(parser.parse_args())
