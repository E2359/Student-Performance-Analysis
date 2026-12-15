"""Regression checks for the CSV and safeguards against test-fold leakage."""

import unittest

import numpy as np

import evaluate as ev


class EvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x, cls.y = ev.load_data()
        cls.mean, cls.ridge = ev.out_of_fold(cls.x, cls.y)

    def test_features_and_original_split(self):
        self.assertEqual(ev.FEATURES, ("studytime", "traveltime", "failures"))
        self.assertEqual(self.x.shape, (649, 3))
        n, failures, missed, accuracy = ev.pass_baseline(self.y)
        self.assertEqual((n, failures, missed), (130, 15, 15))
        self.assertAlmostEqual(accuracy, 115 / 130)

    def test_each_row_is_held_out_once(self):
        seen = np.zeros(len(self.y), dtype=int)
        for train, test in ev.folds(len(self.y), 5, 2026):
            self.assertEqual(np.intersect1d(train, test).size, 0)
            self.assertEqual(len(train) + len(test), len(self.y))
            seen[test] += 1
        np.testing.assert_array_equal(seen, np.ones_like(seen))

    def test_held_out_labels_cannot_change_their_predictions(self):
        _, test = next(ev.folds(len(self.y), 5, 2026))
        changed = self.y.copy()
        changed[test] = 0
        mean, ridge = ev.out_of_fold(self.x, changed)
        np.testing.assert_allclose(mean[test], self.mean[test])
        np.testing.assert_allclose(ridge[test], self.ridge[test])

    def test_predictions_do_not_use_other_test_rows_for_scaling(self):
        x = np.array([[1, 1], [2, 1], [3, 1]], dtype=float)
        y = np.array([1, 2, 3], dtype=float)
        # A constant training column carries no signal. The second test row
        # should not affect the prediction at the training mean.
        batch = np.array([[2, 8], [999, 1]], dtype=float)
        pred = ev.ridge_predict(x, y, batch, 1.0)
        self.assertAlmostEqual(pred[0], 2.0)

    def test_documented_pooled_errors(self):
        for pred, expected in [(self.mean, (3.229, 2.407)), (self.ridge, (2.908, 2.147))]:
            np.testing.assert_allclose(ev.errors(self.y, pred), expected, atol=0.0005)


if __name__ == "__main__":
    unittest.main()
