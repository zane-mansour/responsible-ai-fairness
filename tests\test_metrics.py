import unittest

from fairness.metrics import accuracy, calibration_gap, equal_opportunity_difference, selection_rate


class TestMetrics(unittest.TestCase):
    def test_selection_rates_on_simple_groups(self):
        group = [0, 0, 1, 1]
        predictions = [1, 0, 1, 1]
        rates = selection_rate(group, predictions)
        self.assertEqual(rates, (0.5, 1.0))

    def test_accuracy(self):
        self.assertEqual(accuracy([0, 1, 1], [0, 1, 0]), 2 / 3)

    def test_calibration_gap_uses_group_means(self):
        group = [0, 0, 1, 1]
        y_true = [0, 1, 0, 1]
        score = [0.2, 0.8, 0.5, 0.7]
        self.assertAlmostEqual(calibration_gap(group, y_true, score), 0.1)


if __name__ == '__main__':
    unittest.main()
