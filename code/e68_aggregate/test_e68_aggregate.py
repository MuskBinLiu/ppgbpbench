"""Synthetic tests for paired participant-cluster arithmetic and privacy."""
import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import numpy as np
import e68_aggregate as e
from e68_aggregate import METHODS, KS, FIXED_KS

def small_metric_fixture():
    result = []
    for protocol, budgets in [('remaining_dates', KS), ('fixed22plus', FIXED_KS)]:
        for k in budgets:
            for person, factor in [('synthetic_A', 1.), ('synthetic_B', 5.)]:
                for index, method in enumerate(list(METHODS) + ['frozen_source', 'personal_mean']):
                    value = factor + index + (0 if method == 'frozen_source' else k / 10)
                    result.append(dict(task='calibration', protocol=protocol, subject_id=person, k=k, day_index=0, method=method,
                        phase='post_calibration', n_test=1, test_keys_sha256='synthetic_' + person + protocol,
                        SBP=value, DBP=value * 2, Mean=value * 1.5))
    # The first person contributes one date and the second contributes three. The fixed phase offsets
    # give known pre/post differences while preserving the unequal date counts.
    for phase, shift in [('pre_update', 0), ('post_update', 10), ('retention_final', 20)]:
        for person, errors in [('synthetic_A', [1.]), ('synthetic_B', [3., 5., 7.])]:
            for day, error in enumerate(errors, 1):
                for index, method in enumerate(METHODS):
                    value = error + index + shift
                    result.append(dict(task='continual', protocol='rq4_prepost', subject_id=person, k=0, day_index=day, method=method,
                        phase=phase, n_test=1, test_keys_sha256=f'synthetic_{person}_{day}', SBP=value, DBP=value * 2, Mean=value * 1.5))
    return result

class SyntheticTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = e.calculate(small_metric_fixture())

    def test_weighting_paired_and_shared_draws(self):
        summary, paired, budgets, phases, draws, omitted = self.result
        def find(rows, **criteria):
            return next(r for r in rows if all(r.get(k) == v for k, v in criteria.items()))
        # One person has error 1, the other has errors 3, 5 and 7. The four dates average to 4.
        # Averaging within each person first gives means of 1 and 5, hence a cohort mean of 3.
        common = dict(task='continual', phase='pre_update', method='finetune', target='SBP')
        self.assertEqual(find(summary, **common, aggregation='participant_date_equal')['estimate'], 4.)
        self.assertEqual(find(summary, **common, aggregation='participant_equal')['estimate'], 3.)
        # The fixture makes EWC one unit higher for each individual. Every paired
        # bootstrap draw must therefore give the same fine-tuning-minus-EWC difference.
        r = find(paired, task='calibration', protocol='fixed22plus', k=1, contrast='finetune_minus_ewc', target='SBP')
        np.testing.assert_allclose([r['estimate'], r['ci_lower'], r['ci_upper']], [-1., -1., -1.])
        r = find(phases, method='finetune', aggregation='participant_date_equal', contrast='post_update_minus_pre_update', target='SBP')
        np.testing.assert_allclose([r['estimate'], r['ci_lower'], r['ci_upper']], [10., 10., 10.])
        # The frozen source ignores k. On the same test windows its paired budget change is zero.
        self.assertTrue(all(r['estimate'] == r['ci_lower'] == r['ci_upper'] == 0 for r in budgets if r['method'] == 'frozen_source'))
        self.assertEqual(set(draws), {'fixed22plus', 'continual_all_phases'} | {'remaining_k'+str(k) for k in KS})
        self.assertFalse(omitted)

    def test_ratio_quantiles_and_undefined(self):
        base = dict(task='calibration', method='ewc', fit_stage='calibration_k1')
        rows = [dict(base, weighted_to_task_ratio=x) for x in (0.2, 0.6, None)]
        out, = e.aggregate_penalties(rows)
        # An undefined ratio counts as a fit but contributes no numerical value to the quartiles.
        self.assertEqual((out['fit_units'], out['nonmissing_fit_units'], out['undefined_ratios']), (3, 2, 1))
        self.assertAlmostEqual(out['ratio_q1'], .3)
        self.assertAlmostEqual(out['ratio_median'], .4)
        self.assertAlmostEqual(out['ratio_q3'], .5)
        self.assertIsNone(e.aggregate_penalties([dict(base, weighted_to_task_ratio=None)])[0]['ratio_median'])

    def test_incomplete_matrix_and_cli_private_rows(self):
        rows = small_metric_fixture()
        incomplete = [r for r in rows if not (r['task']=='continual' and r['method']=='ewc' and r['subject_id']=='synthetic_B' and r['day_index']==2 and r['phase']=='pre_update')]
        with self.assertRaisesRegex(ValueError, 'Missing primary'):
            e.calculate(incomplete)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'metrics.csv'
            with path.open('w', encoding='utf8', newline='') as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
            proc = subprocess.run([sys.executable, '-B', str(Path(e.__file__)), '--metrics', str(path)], capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            result = json.loads(proc.stdout)
            # Pairing needs individual rows. The CLI prints only the group summaries.
            self.assertNotIn('synthetic_A', proc.stdout)
            self.assertNotIn('synthetic_B', proc.stdout)
            self.assertNotIn('subject_id', proc.stdout)
            self.assertEqual(result['paired_method_differences'], self.result[1])

if __name__ == '__main__':
    unittest.main()
