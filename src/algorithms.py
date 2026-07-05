"""Educational machine-learning algorithms implemented only with NumPy."""

from __future__ import annotations

import numpy as np


class LinearRegressionGD:
    def __init__(self, learning_rate=0.05, epochs=2000):
        self.learning_rate, self.epochs = learning_rate, epochs

    def fit(self, x, y):
        x, y = np.asarray(x, float), np.asarray(y, float)
        self.mean, self.scale = x.mean(0), x.std(0)
        self.scale[self.scale == 0] = 1
        z = (x - self.mean) / self.scale
        augmented = np.column_stack([np.ones(len(z)), z])
        self.weights = np.zeros(augmented.shape[1])
        for _ in range(self.epochs):
            self.weights -= self.learning_rate * (2 / len(z)) * augmented.T @ (augmented @ self.weights - y)
        return self

    def predict(self, x):
        z = (np.asarray(x, float) - self.mean) / self.scale
        return np.column_stack([np.ones(len(z)), z]) @ self.weights


class LogisticRegressionGD:
    def __init__(self, learning_rate=0.1, epochs=2000):
        self.learning_rate, self.epochs = learning_rate, epochs

    def fit(self, x, y):
        x, y = np.asarray(x, float), np.asarray(y, float)
        self.mean, self.scale = x.mean(0), x.std(0)
        self.scale[self.scale == 0] = 1
        z = np.column_stack([np.ones(len(x)), (x - self.mean) / self.scale])
        self.weights = np.zeros(z.shape[1])
        for _ in range(self.epochs):
            probability = 1 / (1 + np.exp(-np.clip(z @ self.weights, -30, 30)))
            self.weights -= self.learning_rate * z.T @ (probability - y) / len(y)
        return self

    def predict_proba(self, x):
        z = np.column_stack([np.ones(len(x)), (np.asarray(x, float) - self.mean) / self.scale])
        return 1 / (1 + np.exp(-np.clip(z @ self.weights, -30, 30)))

    def predict(self, x):
        return (self.predict_proba(x) >= 0.5).astype(int)


class KNearestNeighbors:
    def __init__(self, k=3):
        if k < 1:
            raise ValueError("k must be positive")
        self.k = k

    def fit(self, x, y):
        self.x, self.y = np.asarray(x, float), np.asarray(y)
        if self.k > len(self.x):
            raise ValueError("k cannot exceed the training-set size")
        return self

    def predict(self, x):
        predictions = []
        for row in np.asarray(x, float):
            nearest = np.argsort(np.sum((self.x - row) ** 2, axis=1))[: self.k]
            labels, counts = np.unique(self.y[nearest], return_counts=True)
            predictions.append(labels[np.argmax(counts)])
        return np.asarray(predictions)
