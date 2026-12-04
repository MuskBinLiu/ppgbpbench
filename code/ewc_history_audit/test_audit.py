"""Synthetic checks; no archived data are needed or included."""
import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import audit

class HistoricalAuditTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.log = self.root / 'log.txt'
        self.summary = self.root / 'summary.csv'
        rows, lines = [], []
        for n, budget in enumerate(audit.BUDGETS):
            for i in range(272 if n == 5 else 273):
                person = 'SYNTHETIC_ID_' + str(i)
                value = str(budget) + '.00'
                rows.append({'subject_id': person, 'calib_days': budget, 'n_train': 4, 'n_test': 5, 'mean_mae': value})
                lines.extend(['=== Subject {} (1/1) ==='.format(person),
                              'EWC: Fisher computed on 200 calibration samples, lambda=10.0',
                              'k={}/30 train=4 test=5 mean_mae={}'.format(budget, value)])
        self.log.write_text('\n'.join(lines), encoding='utf-8')
        with self.summary.open('w', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        self.appendix = self.root / 'appendix.tex'
        row = 'ResNet1D-8 & EWC & ' + ' & '.join(r'\AppendixValue{x}{' + str(k) + '.00}' for k in audit.BUDGETS)
        self.appendix.write_text(row + '\n' + row + '\n', encoding='utf-8')
        self.contlog = self.root / 'continual.log'
        self.contlog.write_text('Done. ringconn_ewc_resnet1d 1 day-rows\n', encoding='utf-8')
        self.contsummary = self.root / 'continual.csv'
        self.contsummary.write_text('any\nvalue\n', encoding='utf-8')
        self.source = self.root / 'source.py'
        self.source.write_text('def step(model, ewc_reg, total_loss):\n    total_loss = total_loss + ewc_reg.consolidation_loss(model)\n    return total_loss\n', encoding='utf-8')
        self.sources = {name: self.source for name in ('calibration', 'continual', 'ewc')}

    def report(self):
        return audit.audit(self.log, self.summary, self.log, self.summary, self.appendix,
                           self.contlog, self.contsummary, self.sources, self.sources)

    def test_exact_historical_gate_and_aggregate_only_cli(self):
        report = self.report()
        self.assertEqual(report['status'], 'calibration_and_appendix_checks_passed')
        self.assertTrue(report['continual_log_summary_screen']['same_record_count'])
        self.assertTrue(report['current_code']['calibration']['direct_unweighted_addition_present'])
        self.assertEqual(report['calibration_pairs']['vitaldb_initialization']['budget_aggregate']['1'],
                         {'participants': 273, 'mean_mae_rounded_2dp': '1.00'})
        self.assertNotIn('SYNTHETIC_ID_', json.dumps(report))
        output = self.root / 'output.json'
        arguments = {'vital-log': self.log, 'vital-summary': self.summary, 'dann-log': self.log,
                     'dann-summary': self.summary, 'appendix': self.appendix, 'continual-log': self.contlog,
                     'continual-summary': self.contsummary, 'calibration-source': self.source,
                     'continual-source': self.source, 'ewc-source': self.source,
                     'calibration-commit-source': self.source, 'continual-commit-source': self.source,
                     'ewc-commit-source': self.source, 'output': output}
        command = [sys.executable, str(Path(audit.__file__))]
        for key, value in arguments.items():
            command.extend(['--' + key, str(value)])
        process = subprocess.run(command, capture_output=True, text=True, check=True)
        self.assertNotIn('SYNTHETIC_ID_', process.stdout + process.stderr + output.read_text(encoding='utf-8'))
        self.assertEqual(json.loads(output.read_text(encoding='utf-8'))['status'], report['status'])

    def test_duplicate_or_paper_change_fails(self):
        text = self.log.read_text(encoding='utf-8')
        self.log.write_text(text + '\n' + '\n'.join(text.splitlines()[:3]), encoding='utf-8')
        report = self.report()
        self.assertEqual(report['status'], 'calibration_or_appendix_check_failed')
        self.assertEqual(report['calibration_pairs']['vitaldb_initialization']['duplicate_log_keys'], 1)
        self.log.write_text(text, encoding='utf-8')
        text = self.appendix.read_text(encoding='utf-8').replace(r'\AppendixValue{x}{1.00}', r'\AppendixValue{x}{1.01}', 1)
        self.appendix.write_text(text, encoding='utf-8')
        self.assertEqual(self.report()['status'], 'calibration_or_appendix_check_failed')

    def test_equal_counts_do_not_prove_continual_identity(self):
        self.assertIn('not a row-wise identity audit', self.report()['continual_log_summary_screen']['scope'])
        self.contlog.write_text('Done. ringconn_ewc_resnet1d 2 day-rows\n', encoding='utf-8')
        report = self.report()
        self.assertFalse(report['continual_log_summary_screen']['same_record_count'])
        self.assertEqual(report['status'], 'calibration_and_appendix_checks_passed')

if __name__ == '__main__':
    unittest.main()
