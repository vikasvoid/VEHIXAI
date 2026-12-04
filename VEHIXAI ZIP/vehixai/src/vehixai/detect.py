"""L4: early anomaly detection (Isolation Forest, trained on healthy data only)."""
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


class AnomalyDetector:
    def __init__(self, percentile=97, seed=0):
        self.percentile, self.seed = percentile, seed

    def fit(self, F_healthy):
        self.scaler = StandardScaler().fit(F_healthy)
        self.pca = PCA(n_components=0.95, random_state=self.seed).fit(self.scaler.transform(F_healthy))
        U = self.pca.transform(self.scaler.transform(F_healthy))
        self.iforest = IsolationForest(n_estimators=200, random_state=self.seed).fit(U)
        self.tau = np.percentile(self.score(F_healthy), self.percentile)
        return self

    def score(self, F):
        U = self.pca.transform(self.scaler.transform(np.atleast_2d(F)))
        return -self.iforest.score_samples(U)   # higher = more anomalous

    def alarm(self, F):
        return self.score(F) > self.tau
