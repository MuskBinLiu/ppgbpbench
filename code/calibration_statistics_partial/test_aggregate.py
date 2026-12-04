"""Synthetic checks for shared participant bootstrap draws and data validation."""
import unittest
from unittest.mock import patch
import numpy as np
import aggregate


class BootstrapTests(unittest.TestCase):
    def test_reproduces_registered_multinomial_stream_and_paired_contrasts(self):
        matrix = np.arange(63, dtype=np.float64).reshape(7, 3, 3) / 7
        for code in (100001, 220045):
            rng = np.random.default_rng(np.random.SeedSequence([20261127, code]))
            weights = rng.multinomial(7, np.full(7, 1 / 7), size=2000).astype(np.int32)
            expected = (weights @ matrix.reshape(7, -1) / 7).reshape(2000, 3, 3)
            point, samples = aggregate.paired_bootstrap(matrix, code)
            np.testing.assert_array_equal(point, matrix.mean(axis=0))
            np.testing.assert_array_equal(samples, expected)
            np.testing.assert_array_equal(samples[:, 0] - samples[:, 1], expected[:, 0] - expected[:, 1])

    def test_rejects_nonfinite_and_wrong_shape(self):
        with self.assertRaises(ValueError):
            aggregate.paired_bootstrap(np.ones((5, 2, 3)), 100001)
        value = np.ones((5, 3, 3)); value[2, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            aggregate.paired_bootstrap(value, 100001)

    def test_summary_uses_equal_participant_weights_and_paired_differences(self):
        class Windows:
            def __init__(self, count): self.count = count
            def __len__(self): return self.count

        groups, values = {}, {}
        for protocol, k, count in (('remaining_dates', 1, 3), ('remaining_dates', 3, 2), ('fixed22plus', 1, 45)):
            for i in range(count):
                subject = f'synthetic-{i:02d}'
                window_count = (582 + (i < 34)) if protocol == 'fixed22plus' else 2
                groups[(protocol, subject, k)] = {'test': Windows(window_count)}
                baseline = np.array([i + 1.0, i + 2.0, i + 1.5])
                for method, offset in (('personal_mean', 0), ('finetune', 1), ('frozen_source', 4)):
                    values[(protocol, subject, k, method)] = baseline + offset
        with patch.object(aggregate, 'KS', [1, 3]), patch.object(aggregate, 'COUNTS', {1: (3, 6), 3: (2, 4)}):
            rows = aggregate.stats('synthetic', values, groups)
        self.assertEqual(len(rows), 54)
        for row in rows:
            if row.get('contrast') == 'finetune minus personal_mean':
                self.assertAlmostEqual(row['estimate'], 1.0)
                self.assertAlmostEqual(row['ci_lower'], 1.0)
                self.assertAlmostEqual(row['ci_upper'], 1.0)
        remaining = next(row for row in rows if row['protocol'] == 'remaining_dates' and row['k'] == 1
                         and row.get('method') == 'personal_mean' and row['target'] == 'Mean')
        self.assertAlmostEqual(remaining['estimate'], 2.5)


if __name__ == '__main__':
    unittest.main()
