import numpy as np
from scipy.stats import loguniform, randint
from sklearn.base import BaseEstimator
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from src.models.training import control_rows

NAME = "gmm"
SEARCH = {"n_components": randint(1, 11),                                  # 1-10
          "covariance_type": ["full", "tied", "diag", "spherical"],
          "reg_covar": loguniform(1e-6, 1e-3)}


class Model(BaseEstimator):
    def __init__(self, n_components=1, covariance_type="full", reg_covar=1e-6, random_state=42):
        self.n_components = n_components
        self.covariance_type = covariance_type
        self.reg_covar = reg_covar
        self.random_state = random_state

    def fit(self, X, y=None):
        X = control_rows(X, y)
        self.scaler_ = StandardScaler().fit(X)
        self.model_ = GaussianMixture(n_components=self.n_components, covariance_type=self.covariance_type,
                                      reg_covar=self.reg_covar, random_state=self.random_state
                                      ).fit(self.scaler_.transform(X))
        return self

    def anomaly_score(self, X):
        return -self.model_.score_samples(self.scaler_.transform(np.asarray(X, dtype=float)))
