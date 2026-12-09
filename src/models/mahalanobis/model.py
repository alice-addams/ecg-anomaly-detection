import numpy as np
from sklearn.base import BaseEstimator
from sklearn.preprocessing import StandardScaler
from src.models.training import control_rows

NAME = "mahalanobis"
SEARCH = {"reg": [1e-8, 1e-6, 1e-4, 1e-2]}      # почти нет гиперпараметров: только регуляризация ковариации


class Model(BaseEstimator):
    def __init__(self, reg=1e-6, random_state=42):
        self.reg = reg
        self.random_state = random_state

    def fit(self, X, y=None):
        X = control_rows(X, y)
        self.scaler_ = StandardScaler().fit(X)
        Z = self.scaler_.transform(X)
        self.mean_ = Z.mean(axis=0)
        self.icov_ = np.linalg.pinv(np.cov(Z, rowvar=False) + self.reg * np.eye(Z.shape[1]))
        return self

    def anomaly_score(self, X):
        d = self.scaler_.transform(np.asarray(X, dtype=float)) - self.mean_
        return np.sqrt(np.clip(np.einsum("ij,jk,ik->i", d, self.icov_, d), 0, None))
