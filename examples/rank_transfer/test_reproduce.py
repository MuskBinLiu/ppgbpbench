"""Check ranking behavior on small examples and compare with the archived paper results."""

import unittest

import numpy as np

from reproduce import SCORES, compare_domains, rank_correlations, read_scores


class RankTransferTests(unittest.TestCase):
    def test_average_ranks_and_constant_draw(self):
        # The first source row has ranks (1.5, 1.5, 3). The target has ranks
        # (1, 2, 3), giving sqrt(3)/2. A constant second row has no ranking.
        source = np.array([[7, 7, 9], [4, 4, 4]])
        target = np.array([[1, 2, 3], [1, 2, 3]])
        rho = rank_correlations(source, target)
        self.assertAlmostEqual(rho[0], np.sqrt(3) / 2)
        self.assertTrue(np.isnan(rho[1]))

    def test_four_archived_estimates_and_intervals(self):
        expected = {
            "MIMIC-III": (0.6023076923076923, 0.32425354814683854, 0.7854658452475369),
            "CAS-BP": (0.30076923076923073, -0.14774531689813658, 0.6571273735190218),
            "Aurora-BP": (-0.07846153846153846, -0.5110603534752142, 0.3843200170770884),
            "Ring-BP-Dynamic": (0.41615384615384615, 0.017289256359315965, 0.7022938565966793),
        }
        results = compare_domains(read_scores(SCORES))
        self.assertEqual([row[0] for row in results], list(expected))
        for dataset, rho, low, high in results:
            with self.subTest(dataset=dataset):
                np.testing.assert_allclose((rho, low, high), expected[dataset], rtol=0, atol=1e-14)


if __name__ == "__main__":
    unittest.main()
