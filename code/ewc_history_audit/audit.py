"""Aggregate-only historical EWC log/summary comparison; see README.md."""
import argparse
import ast
import csv
from collections import Counter
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import re

BUDGETS = (1, 3, 7, 14, 21, 30)
SUBJECT = re.compile(r'=== Subject\s+([^\s]+)\s+\(\d+/\d+\) ===')
UNIT = re.compile(r'k=(\d+)/(\d+)\s+train=(\d+)\s+test=(\d+)\s+mean_mae=([\d.]+)')
SETTING = re.compile(r'EWC: Fisher computed on (\d+) calibration samples, lambda=([\d.]+)')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit_pair(log, summary):
    records, settings = {}, Counter()
    person = active = None
    duplicates = 0
    for line in log.read_text(encoding='utf-8', errors='replace').splitlines():
        match = SUBJECT.search(line)
        if match:
            person = match.group(1)
        match = SETTING.search(line)
        if match:
            active = (int(match.group(1)), str(Decimal(match.group(2))))
            settings[active] += 1
        match = UNIT.search(line)
        if match and person is not None and active is not None:
            key = (person, int(match.group(1)))
            duplicates += int(key in records)
            records[key] = (int(match.group(3)), int(match.group(4)), Decimal(match.group(5)), active)
            active = None
    with summary.open(encoding='utf-8', newline='') as stream:
        rows = list(csv.DictReader(stream))
    table = {(str(r['subject_id']), int(r['calib_days'])): r for r in rows}
    common = set(records) & set(table)
    identical = sum(int(table[k]['n_train']) == records[k][0]
                    and int(table[k]['n_test']) == records[k][1]
                    and Decimal(table[k]['mean_mae']) == records[k][2]
                    for k in common)
    budgets = {}
    for k in BUDGETS:
        values = [Decimal(r['mean_mae']) for r in rows if int(r['calib_days']) == k]
        if not values:
            raise ValueError('Every historical budget must be represented in the summary.')
        budgets[str(k)] = {'participants': len(values),
                           'mean_mae_rounded_2dp': str((sum(values) / len(values)).quantize(Decimal('0.01')))}
    return {'log_sha256': sha(log), 'summary_sha256': sha(summary), 'budget_aggregate': budgets,
            'log_units': len(records), 'duplicate_log_keys': duplicates,
            'summary_rows': len(rows), 'unique_summary_keys': len(table),
            'matched_keys': len(common), 'counts_and_rounded_mae_exact_matches': identical,
            'logged_fisher_samples_and_configured_lambda': [
                {'fisher_samples': k[0], 'logged_lambda': k[1], 'count': v}
                for k, v in sorted(settings.items())]}


def code_report(path):
    source = path.read_text(encoding='utf-8')
    tree = ast.parse(source)
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
             and isinstance(node.func, ast.Attribute) and node.func.attr == 'consolidation_loss']
    return {'sha256': sha(path), 'consolidation_call_count': len(calls),
            'direct_unweighted_addition_present': bool(re.search(
                r'total_loss\s*=\s*total_loss\s*\+\s*ewc_reg\.consolidation_loss\(model\)', source)),
            'lambda_attribute_references': len([x for x in ast.walk(tree)
                                                if isinstance(x, ast.Attribute) and x.attr == 'lambda_ewc'])}


def continual_screen(log, summary):
    with summary.open(encoding='utf-8', newline='') as stream:
        count = sum(1 for _ in csv.DictReader(stream))
    lines = [line for line in log.read_text(encoding='utf-8', errors='replace').splitlines()
             if 'Done.' in line and 'ringconn_ewc_resnet1d' in line]
    counts = [int(m.group(1)) for line in lines if (m := re.search(r'(\d+) day-rows', line))]
    return {'log_sha256': sha(log), 'summary_sha256': sha(summary),
            'logged_completion_day_row_counts': counts, 'current_summary_row_count': count,
            'same_record_count': count in counts,
            'scope': 'Count screen only; not a row-wise identity audit.'}


def audit(vital_log, vital_summary, dann_log, dann_summary, appendix,
          continual_log, continual_summary, source_files, commit_files):
    pairs = {'vitaldb_initialization': audit_pair(vital_log, vital_summary),
             'offline_dann_initialization': audit_pair(dann_log, dann_summary)}
    lines = [line for line in appendix.read_text(encoding='utf-8').splitlines()
             if 'ResNet1D-8 & EWC &' in line]
    if len(lines) != 2:
        raise ValueError('Expected exactly two historical EWC appendix rows.')
    displayed = [re.findall(r'\\AppendixValue\{[^}]+\}\{([0-9.]+)\}', line) for line in lines]
    paper_matches = {name: len(displayed[i]) == 6 and all(
        Decimal(displayed[i][j]) == Decimal(pairs[name]['budget_aggregate'][str(k)]['mean_mae_rounded_2dp'])
        for j, k in enumerate(BUDGETS)) for i, name in enumerate(pairs)}
    pair_pass = all(p['log_units'] == p['summary_rows'] == p['unique_summary_keys'] ==
                    p['matched_keys'] == p['counts_and_rounded_mae_exact_matches'] == 1637
                    and p['duplicate_log_keys'] == 0
                    and p['logged_fisher_samples_and_configured_lambda'] ==
                    [{'fisher_samples': 200, 'logged_lambda': '10.0', 'count': 1637}]
                    for p in pairs.values())
    passed = pair_pass and all(paper_matches.values())
    return {'schema': 'ppgbpbench.historical_ewc_fidelity.parameterized.v1',
            'status': 'calibration_and_appendix_checks_passed' if passed else 'calibration_or_appendix_check_failed',
            'script_sha256': sha(Path(__file__)), 'calibration_pairs': pairs,
            'paper_appendix_sha256': sha(appendix),
            'paper_ewc_six_displayed_budget_means_match_summary': paper_matches,
            'continual_log_summary_screen': continual_screen(continual_log, continual_summary),
            'current_code': {name: code_report(path) for name, path in source_files.items()},
            'named_commit_source_sha256': {name: sha(path) for name, path in commit_files.items()},
            'scope': 'Archived ResNet calibration logs and summaries and caller-supplied inspected files; not historical runtime source binding.',
            'limitations': ['Logged lambda is a configured value, not proof of the applied objective multiplier.',
                            'Historical runtime source hash, runtime overrides and realized penalty scalar are not in the checked log/summary.',
                            'The checked evidence does not establish the effective historical multiplier.',
                            'Continual screen is count-only and does not bind historical continual log rows to the paper summary.',
                            'D18 new method runner is a separate explicitly bound experiment.',
                            'Commit-source files must be independently established as the named git commit bytes.'],
            'participant_ids_exported': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('vital-log', 'vital-summary', 'dann-log', 'dann-summary', 'appendix',
                'continual-log', 'continual-summary', 'calibration-source', 'continual-source',
                'ewc-source', 'calibration-commit-source', 'continual-commit-source',
                'ewc-commit-source', 'output'):
        parser.add_argument('--' + arg, type=Path, required=True)
    args = parser.parse_args()
    inputs = [v for k, v in vars(args).items() if k != 'output']
    if args.output.resolve() in {p.resolve() for p in inputs}:
        parser.error('Output must not overwrite an input.')
    try:
        report = audit(args.vital_log, args.vital_summary, args.dann_log, args.dann_summary,
                       args.appendix, args.continual_log, args.continual_summary,
                       {'calibration': args.calibration_source, 'continual': args.continual_source, 'ewc': args.ewc_source},
                       {'calibration': args.calibration_commit_source, 'continual': args.continual_commit_source,
                        'ewc': args.ewc_commit_source})
    except (OSError, ValueError, KeyError, SyntaxError, ArithmeticError):
        parser.exit(2, 'Input could not be parsed or read; check inputs in an authorized private environment.\n')
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(json.dumps({'status': report['status'], 'scope': 'aggregate audit only'}))
    if report['status'] != 'calibration_and_appendix_checks_passed':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
