"""Synthetic checks for shared participant bootstrap draws and data validation."""
import unittest
from unittest.mock import patch
import numpy as np
import aggregate


class BootstrapTests(unittest.TestCase):
    def test_reproduces_registered_multinomial_stream_and_paired_contrasts(self):
        # Give each of 7 synthetic participants a 3 × 3 table. Rows are
        # methods, columns occupy the SBP, DBP and Mean slots. Distinct test
        # values make an axis swap visible in the expected arrays.
        matrix = np.arange(63, dtype=np.float64).reshape(7, 3, 3) / 7
        # Recreate the registered draws for remaining dates at k=1 and for the
        # fixed test set. A draw is a vector of seven participant counts.
        for code in (100001, 220045):
            rng = np.random.default_rng(np.random.SeedSequence([20261127, code]))
            weights = rng.multinomial(7, np.full(7, 1 / 7), size=2000).astype(np.int32)
            expected = (weights @ matrix.reshape(7, -1) / 7).reshape(2000, 3, 3)
            point, samples = aggregate.paired_bootstrap(matrix, code)
            np.testing.assert_array_equal(point, matrix.mean(axis=0))
            np.testing.assert_array_equal(samples, expected)
            # Subtract fine-tuning and personal-mean errors on the exact same
            # resample of participants, for all three endpoints at once.
            np.testing.assert_array_equal(
                samples[:, 0] - samples[:, 1],
                expected[:, 0] - expected[:, 1],
            )

    def test_rejects_nonfinite_and_wrong_shape(self):
        # Missing a method or passing a NaN would leave an incomplete matched
        # comparison. Both inputs should fail before computing an interval.
        with self.assertRaises(ValueError):
            aggregate.paired_bootstrap(np.ones((5, 2, 3)), 100001)
        value = np.ones((5, 3, 3))
        value[2, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            aggregate.paired_bootstrap(value, 100001)

    def test_summary_uses_equal_participant_weights_and_paired_differences(self):
        # Coverage checks use only the number of test windows. This fixture
        # can supply that count without allocating thousands of window records.
        class Windows:
            def __init__(self, count):
                self.count = count

            def __len__(self):
                return self.count

        groups, values = {}, {}
        for protocol, k, count in (
            ('remaining_dates', 1, 3),
            ('remaining_dates', 3, 2),
            ('fixed22plus', 1, 45),
        ):
            for i in range(count):
                subject = f'synthetic-{i:02d}'
                # The fixed protocol requires 26,224 windows for 45 people.
                # Give 34 people 583 windows and the other 11 people 582.
                window_count = (582 + (i < 34)) if protocol == 'fixed22plus' else 2
                groups[(protocol, subject, k)] = {'test': Windows(window_count)}
                baseline = np.array([i + 1.0, i + 2.0, i + 1.5])
                # Every person's fine-tuning error is exactly 1 mmHg above
                # their personal-mean error, however the people are resampled.
                for method, offset in (('personal_mean', 0), ('finetune', 1), ('frozen_source', 4)):
                    values[(protocol, subject, k, method)] = baseline + offset
        # Shrink the two remaining-date cohorts for this test. The fixed
        # protocol still uses the registered 45 people and 26,224 windows.
        with patch.object(aggregate, 'KS', [1, 3]), patch.object(
            aggregate, 'COUNTS', {1: (3, 6), 3: (2, 4)}
        ):
            rows = aggregate.stats('synthetic', values, groups)
        # Three protocol/budget pairs × three endpoints × six rows per endpoint
        # (three individual methods plus their three pairwise differences).
        self.assertEqual(len(rows), 54)
        for row in rows:
            if row.get('contrast') == 'finetune minus personal_mean':
                self.assertAlmostEqual(row['estimate'], 1.0)
                self.assertAlmostEqual(row['ci_lower'], 1.0)
                self.assertAlmostEqual(row['ci_upper'], 1.0)
        remaining = next(
            row for row in rows
            if row['protocol'] == 'remaining_dates'
            and row['k'] == 1
            and row.get('method') == 'personal_mean'
            and row['target'] == 'Mean'
        )
        # For k=1 the personal-mean endpoint values are 1.5, 2.5 and 3.5.
        self.assertAlmostEqual(remaining['estimate'], 2.5)


if __name__ == '__main__':
    unittest.main()
