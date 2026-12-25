import unittest

from fairness.mitigation import apply_group_thresholds, group_thresholds
from fairness.simulation import simulate_biased_scores


class TestMitigation(unittest.TestCase):
    def test_group_thresholds_can_be_applied(self):
        data = simulate_biased_scores(n=400, seed=1)
        thresholds = group_thresholds(data['qualified'], data['score'], data['group'], target_tpr=0.8)
        predictions = apply_group_thresholds(data['score'], data['group'], thresholds)
        self.assertEqual(len(predictions), len(data['score']))
        self.assertEqual(set(thresholds.keys()), {0, 1})


if __name__ == '__main__':
    unittest.main()
