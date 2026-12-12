"""Classical baselines on the same inputs and labels: gradient-boosted trees and logistic regression.
Probabilistic labels are used through their argmax with the label probability as sample weight."""
from __future__ import annotations

import pickle

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression


class SklearnModel:
    def __init__(self, kind, n_classes, seed=0, max_iter=200):
        self.kind, self.C, self.seed, self.max_iter, self.T = kind, n_classes, seed, max_iter, 1.0

    def fit(self, X, Y, w, *_, **__):
        y = Y.argmax(1)
        sw = w * Y.max(1)
        cls = np.unique(y)
        if self.kind == "hgb":
            self.m = HistGradientBoostingClassifier(max_iter=self.max_iter, learning_rate=0.1, max_leaf_nodes=31,
                                                    early_stopping=True, validation_fraction=0.1,
                                                    random_state=self.seed)
        else:
            self.m = LogisticRegression(max_iter=300, C=1.0)
        self.m.fit(X, y, sample_weight=sw)
        self.cls = self.m.classes_
        return []

    def fit_temperature(self, *_):
        return 1.0

    def predict_proba(self, X):
        P = np.zeros((len(X), self.C), np.float32)
        P[:, self.cls] = self.m.predict_proba(X)
        return P, np.zeros(len(X), np.float32)

    def save(self, path):
        with open(path, "wb") as fh:
            pickle.dump(self, fh)

    @staticmethod
    def load(path):
        with open(path, "rb") as fh:
            return pickle.load(fh)
