"""End-to-end VEHIXAI pipeline: train, evaluate, and infer."""
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from .data import make_dataset, CLASSES
from .features import extract_all, extract
from .detect import AnomalyDetector
from .diagnose import Diagnoser
from .health import HealthIndex, band


class Vehixai:
    def train(self, seed=42):
        X, y = make_dataset(seed=seed)
        F = extract_all(X)
        Ftr, Fte, ytr, yte = train_test_split(F, y, test_size=0.3, stratify=y, random_state=seed)
        self.det = AnomalyDetector().fit(Ftr[ytr == 0])
        self.diag = Diagnoser().fit(Ftr, ytr)
        self.hi = HealthIndex().fit(Ftr[ytr == 0], self.diag.importances)
        self.Fte, self.yte = Fte, yte
        return self

    def evaluate(self):
        Fte, yte = self.Fte, self.yte
        alarm = self.det.alarm(Fte)
        pred = self.diag.predict(Fte)
        return {
            "false_alarm_rate": float(alarm[yte == 0].mean()),
            "anomaly_recall": float(alarm[yte != 0].mean()),
            "diag_accuracy": float(accuracy_score(yte, pred)),
            "diag_macro_f1": float(f1_score(yte, pred, average="macro")),
            "confusion": confusion_matrix(yte, pred),
        }

    def infer(self, window):
        f = extract(window)
        a = float(self.det.score(f)[0]); alarm = bool(a > self.det.tau)
        proba = self.diag.predict_proba(f)[0]
        cls = CLASSES[int(np.argmax(proba))] if alarm else "healthy"
        vhi = float(self.hi.score(f)[0])
        return {"anomaly_score": a, "threshold": float(self.det.tau), "alarm": alarm,
                "fault": cls, "confidence": float(proba.max()), "vhi": vhi, "band": band(vhi),
                "explanation": self.diag.explain(f)}
