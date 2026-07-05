import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from algorithms import KNearestNeighbors, LinearRegressionGD, LogisticRegressionGD


class AlgorithmTests(unittest.TestCase):
    def test_linear_regression(self):
        x = np.arange(20, dtype=float).reshape(-1, 1)
        prediction = LinearRegressionGD().fit(x, 2 * x[:, 0] + 1).predict(x)
        self.assertLess(np.mean((prediction - (2 * x[:, 0] + 1)) ** 2), 1e-6)

    def test_logistic_regression(self):
        x = np.arange(20, dtype=float).reshape(-1, 1)
        y = (x[:, 0] >= 10).astype(int)
        self.assertGreaterEqual(np.mean(LogisticRegressionGD().fit(x, y).predict(x) == y), 0.95)

    def test_knn(self):
        x = np.array([[0], [1], [9], [10]])
        y = np.array([0, 0, 1, 1])
        result = KNearestNeighbors(k=1).fit(x, y).predict([[0.2], [9.8]])
        self.assertTrue(np.array_equal(result, [0, 1]))


if __name__ == "__main__":
    unittest.main()
