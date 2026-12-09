import numpy as np
from scipy.stats import randint, uniform
from sklearn.base import BaseEstimator
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import RobustScaler
from src.models.training import control_rows

NAME = "isolation_forest"
SEARCH = {"n_estimators": randint(50, 301),            # 50-300
          "max_samples": uniform(0.5, 0.5),            # 0.5-1.0
          "contamination": ["auto", 0.01, 0.02, 0.05, 0.1]}


class Model(BaseEstimator):
    def __init__(self, n_estimators=100, max_samples=1.0, contamination="auto", random_state=42):
        self.n_estimators = n_estimators
        self.max_samples = max_samples
        self.contamination = contamination
        self.random_state = random_state

    def fit(self, X, y=None):
        X = control_rows(X, y)
        self.scaler_ = RobustScaler().fit(X)
        self.model_ = IsolationForest(n_estimators=self.n_estimators, max_samples=self.max_samples,
                                      contamination=self.contamination, random_state=self.random_state,
                                      n_jobs=1).fit(self.scaler_.transform(X))
        return self

    def anomaly_score(self, X):
        return -self.model_.score_samples(self.scaler_.transform(np.asarray(X, dtype=float)))
