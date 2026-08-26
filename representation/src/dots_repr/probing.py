"""Split-aware behavioral probes.

Linear logistic and kNN probes with standardization fitted on the TRAIN split
only. They report class support and confusion counts, and tolerate insufficient
classes with an explicit status. These wrap the metric implementations in
``metrics.py`` while persisting the train-only fitted state (StandardScaler),
which is the piece that must never see val/test.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np
from sklearn.preprocessing import StandardScaler

from . import metrics


class _BaseProbe:
    def __init__(self, standardize: bool = True):
        self.standardize = standardize
        self.scaler: Optional[StandardScaler] = None
        self.classes_: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "_BaseProbe":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        self._n_train = X.shape[0]
        self.classes_ = np.unique(y)
        if self.standardize and X.shape[0] > 0:
            self.scaler = StandardScaler().fit(X)
        else:
            self.scaler = None
        # subclasses implement _fit_model
        self._fit_model(X, y)
        return self

    def _transform(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        if self.scaler is not None:
            return self.scaler.transform(X)
        return X

    def _fit_model(self, X, y):
        raise NotImplementedError

    def evaluate(self, X: np.ndarray, y: np.ndarray) -> Dict[str, Any]:
        raise NotImplementedError


class LinearProbe(_BaseProbe):
    """Logistic-regression probe with train-only standardization."""

    def __init__(self, standardize: bool = True, max_iter: int = 1000):
        super().__init__(standardize=standardize)
        self.max_iter = max_iter
        self._clf = None

    def _fit_model(self, X, y):
        from sklearn.linear_model import LogisticRegression

        if self.scaler is not None:
            Xs = self.scaler.transform(X)
        else:
            Xs = X
        self._clf = LogisticRegression(max_iter=self.max_iter)
        if self.classes_.size >= 2:
            self._clf.fit(Xs, y)

    def evaluate(self, X: np.ndarray, y: np.ndarray) -> Dict[str, Any]:
        if self._clf is None:
            raise RuntimeError("LinearProbe.evaluate called before fit")
        if self.classes_.size < 2:
            return {
                "method": "linear_logistic",
                "status": "insufficient_classes",
                "accuracy": float("nan"),
                "macro_f1": float("nan"),
                "n_train": int(getattr(self, "_n_train", 0)),
                "n_test": int(np.asarray(X).shape[0]),
                "n_classes_train": 0,
                "class_support": {},
                "confusion_counts": None,
                "reason": "train had <2 classes",
                "trained_classes": 0,
            }
        Xs = self._transform(X)
        y = np.asarray(y)
        pred = self._clf.predict(Xs)
        from sklearn.metrics import accuracy_score, f1_score
        from collections import Counter

        labels = np.array(sorted(set(self.classes_.tolist()) | set(np.unique(y).tolist())))
        acc = float(accuracy_score(y, pred))
        f1 = float(f1_score(y, pred, labels=labels, average="macro", zero_division=0))
        conf = Counter()
        for t, p in zip(y, pred):
            conf[(str(t), str(p))] += 1
        return {
            "method": "linear_logistic",
            "status": "ok" if self.classes_.size >= 2 else "insufficient_classes",
            "accuracy": acc,
            "macro_f1": f1,
            "n_train": int(getattr(self, "_n_train", 0)),
            "n_test": int(X.shape[0]),
            "n_classes_train": int(self.classes_.size),
            "class_support": {str(c): int((y == c).sum()) for c in labels},
            "confusion_counts": dict(conf),
            "reason": "" if self.classes_.size >= 2 else "train had <2 classes",
            "trained_classes": int(self.classes_.size),
        }


class KNNProbe(_BaseProbe):
    """kNN probe with train-only standardization."""

    def __init__(self, k: int = 5, standardize: bool = True):
        super().__init__(standardize=standardize)
        self.k = k
        self._clf = None

    def _fit_model(self, X, y):
        from sklearn.neighbors import KNeighborsClassifier

        if self.scaler is not None:
            Xs = self.scaler.transform(X)
        else:
            Xs = X
        self._clf = KNeighborsClassifier(n_neighbors=max(1, min(self.k, X.shape[0])))
        if self.classes_.size >= 2:
            self._clf.fit(Xs, y)

    def evaluate(self, X: np.ndarray, y: np.ndarray) -> Dict[str, Any]:
        if self._clf is None:
            raise RuntimeError("KNNProbe.evaluate called before fit")
        if self.classes_.size < 2:
            return {
                "method": f"knn_k{self.k}",
                "status": "insufficient_classes",
                "accuracy": float("nan"),
                "macro_f1": float("nan"),
                "n_train": int(getattr(self, "_n_train", 0)),
                "n_test": int(np.asarray(X).shape[0]),
                "n_classes_train": 0,
                "class_support": {},
                "confusion_counts": None,
                "reason": "train had <2 classes",
                "trained_classes": 0,
            }
        Xs = self._transform(X)
        y = np.asarray(y)
        pred = self._clf.predict(Xs)
        from sklearn.metrics import accuracy_score, f1_score
        from collections import Counter

        labels = np.array(sorted(set(self.classes_.tolist()) | set(np.unique(y).tolist())))
        acc = float(accuracy_score(y, pred))
        f1 = float(f1_score(y, pred, labels=labels, average="macro", zero_division=0))
        conf = Counter()
        for t, p in zip(y, pred):
            conf[(str(t), str(p))] += 1
        return {
            "method": f"knn_k{self.k}",
            "status": "ok",
            "accuracy": acc,
            "macro_f1": f1,
            "n_train": int(getattr(self, "_n_train", 0)),
            "n_test": int(X.shape[0]),
            "n_classes_train": int(self.classes_.size),
            "class_support": {str(c): int((y == c).sum()) for c in labels},
            "confusion_counts": dict(conf),
            "reason": "",
            "trained_classes": int(self.classes_.size),
        }

    def fit(self, X, y):
        self._n_train = X.shape[0]
        return super().fit(X, y)


def run_probe(
    kind: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    k: int = 5,
    standardize: bool = True,
) -> Dict[str, Any]:
    """Convenience: fit a probe on train, evaluate on test, return the report."""
    if kind == "linear":
        probe = LinearProbe(standardize=standardize)
    elif kind == "knn":
        probe = KNNProbe(k=k, standardize=standardize)
    else:
        raise ValueError(f"unknown probe kind {kind!r}")
    probe.fit(X_train, y_train)
    return probe.evaluate(X_test, y_test)
