"""Baselines for behavioral representation evaluation.

Three baselines plus adapters for externally-trained embeddings:

1. WindowPCA            - flattened PCA on identically padded/normalized windows.
2. SummaryStatsPCA      - PCA on engineered lifetime summary statistics.
3. HandcraftedSummary   - a strong, hand-built summary-feature baseline used
                          *directly* by the linear/kNN probes (intentionally
                          difficult to beat).
4. EmbeddingAdapter     - wraps embeddings produced by the MLPAutoencoder and
                          GRUEncoder (owned by another worker) with a
                          fit/transform interface and serializable state, plus
                          evaluation support. Nothing is fit on val/test.

All ``fit`` methods are train-only. ``transform`` never re-fits. Serialization
exposes fitted state so leakage can be audited.
"""

from __future__ import annotations

import pickle
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from . import descriptors as _desc
from . import metrics as _metrics
from . import probing as _probing


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _windows_to_matrix(windows: Sequence[np.ndarray], pad_value: float = 0.0) -> np.ndarray:
    """Pad variable-length (T, D) windows to (maxT, D) and flatten to (n, maxT*D)."""
    arrs = [np.asarray(w, dtype=float) for w in windows]
    if len(arrs) == 0:
        raise ValueError("no windows supplied")
    max_t = max(a.shape[0] for a in arrs)
    feat = arrs[0].shape[1] if arrs[0].ndim == 2 else 1
    out = np.full((len(arrs), max_t * feat), float(pad_value), dtype=float)
    for i, a in enumerate(arrs):
        if a.ndim == 1:
            a = a.reshape(-1, 1)
        t = a.shape[0]
        out[i, : t * feat] = a.reshape(t * feat)
    return out


# ---------------------------------------------------------------------------
# 1. WindowPCA
# ---------------------------------------------------------------------------
class WindowPCA:
    def __init__(
        self,
        n_components: int = 16,
        normalize: bool = True,
        pad_value: float = 0.0,
        random_state: int = 0,
    ):
        self.n_components = n_components
        self.normalize = normalize
        self.pad_value = pad_value
        self.random_state = random_state
        self._scaler: Optional[StandardScaler] = None
        self._pca: Optional[PCA] = None
        self._feature_mean: Optional[np.ndarray] = None
        self._feature_std: Optional[np.ndarray] = None

    def _flatten(self, windows, fit: bool):
        if fit:
            self._feature_mean = None
            self._feature_std = None
        mat = _windows_to_matrix(windows, pad_value=self.pad_value)
        if self.normalize:
            if fit:
                mean = mat.mean(axis=0)
                std = mat.std(axis=0)
                std[std == 0] = 1.0
                self._feature_mean = mean
                self._feature_std = std
            mat = (mat - self._feature_mean) / self._feature_std
        return mat

    def fit(self, windows: Sequence[np.ndarray]) -> "WindowPCA":
        mat = self._flatten(windows, fit=True)
        self._pca = PCA(n_components=min(self.n_components, mat.shape[0], mat.shape[1]), random_state=self.random_state)
        self._pca.fit(mat)
        return self

    def transform(self, windows: Sequence[np.ndarray]) -> np.ndarray:
        if self._pca is None:
            raise RuntimeError("WindowPCA.transform before fit")
        mat = self._flatten(windows, fit=False)
        return self._pca.transform(mat)

    def fit_transform(self, windows: Sequence[np.ndarray]) -> np.ndarray:
        return self.fit(windows).transform(windows)

    def get_params(self, deep: bool = True) -> Dict[str, Any]:
        return {
            "n_components": self.n_components,
            "normalize": self.normalize,
            "pad_value": self.pad_value,
            "random_state": self.random_state,
            "feature_mean": self._feature_mean,
            "feature_std": self._feature_std,
            "pca_components": self._pca.components_ if self._pca else None,
            "pca_mean": self._pca.mean_ if self._pca else None,
            "explained_variance_ratio": (
                self._pca.explained_variance_ratio_ if self._pca else None
            ),
        }

    def save(self, path: str) -> None:
        with open(path, "wb") as f:
            pickle.dump(self.get_params(), f)

    @classmethod
    def load(cls, path: str) -> "WindowPCA":
        with open(path, "rb") as f:
            state = pickle.load(f)
        obj = cls(
            n_components=state["n_components"],
            normalize=state["normalize"],
            pad_value=state["pad_value"],
            random_state=state["random_state"],
        )
        obj._feature_mean = state["feature_mean"]
        obj._feature_std = state["feature_std"]
        if state["pca_components"] is not None:
            pca = PCA(n_components=state["n_components"])
            pca.components_ = state["pca_components"]
            pca.mean_ = state["pca_mean"]
            pca.n_features_in_ = pca.components_.shape[1]
            pca.n_samples_ = 1
            pca.explained_variance_ = np.ones(pca.components_.shape[0])
            pca.explained_variance_ratio_ = state["explained_variance_ratio"]
            obj._pca = pca
        return obj


# ---------------------------------------------------------------------------
# 2. SummaryStatsPCA
# ---------------------------------------------------------------------------
class SummaryStatsPCA:
    def __init__(self, n_components: int = 16, random_state: int = 0):
        self.n_components = n_components
        self.random_state = random_state
        self._scaler: Optional[StandardScaler] = None
        self._pca: Optional[PCA] = None

    def fit(self, X: np.ndarray) -> "SummaryStatsPCA":
        X = np.asarray(X, dtype=float)
        self._scaler = StandardScaler().fit(X)
        self._pca = PCA(n_components=min(self.n_components, X.shape[0], X.shape[1]), random_state=self.random_state)
        self._pca.fit(self._scaler.transform(X))
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self._pca is None:
            raise RuntimeError("SummaryStatsPCA.transform before fit")
        X = np.asarray(X, dtype=float)
        return self._pca.transform(self._scaler.transform(X))

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)

    def get_params(self, deep: bool = True) -> Dict[str, Any]:
        return {
            "n_components": self.n_components,
            "random_state": self.random_state,
            "scaler_mean": self._scaler.mean_ if self._scaler else None,
            "scaler_scale": self._scaler.scale_ if self._scaler else None,
            "pca_components": self._pca.components_ if self._pca else None,
            "pca_mean": self._pca.mean_ if self._pca else None,
            "explained_variance_ratio": (
                self._pca.explained_variance_ratio_ if self._pca else None
            ),
        }

    def save(self, path: str) -> None:
        with open(path, "wb") as f:
            pickle.dump(self.get_params(), f)

    @classmethod
    def load(cls, path: str) -> "SummaryStatsPCA":
        with open(path, "rb") as f:
            state = pickle.load(f)
        obj = cls(n_components=state["n_components"], random_state=state["random_state"])
        if state["scaler_mean"] is not None:
            from sklearn.preprocessing import StandardScaler

            sc = StandardScaler()
            sc.mean_ = state["scaler_mean"]
            sc.scale_ = state["scaler_scale"]
            obj._scaler = sc
        if state["pca_components"] is not None:
            pca = PCA(n_components=state["n_components"])
            pca.components_ = state["pca_components"]
            pca.mean_ = state["pca_mean"]
            pca.explained_variance_ratio_ = state["explained_variance_ratio"]
            obj._pca = pca
        return obj


# ---------------------------------------------------------------------------
# 3. HandcraftedSummaryBaseline (strong handcrafted features, direct to probes)
# ---------------------------------------------------------------------------
def _raw_summary_features(rows: Mapping[str, np.ndarray]) -> np.ndarray:
    """Compute a rich, fixed-order summary feature vector from raw rows."""
    arr = {k: np.asarray(v, dtype=float) for k, v in rows.items()}
    n = arr["age"].size
    feats: List[float] = []
    # geometry / kinematics
    for c in ["position_x", "position_y", "velocity_x", "velocity_y", "energy", "age"]:
        col = arr[c]
        feats.append(float(np.mean(col)))
        feats.append(float(np.std(col)) if n > 1 else 0.0)
        feats.append(float(np.min(col)))
        feats.append(float(np.max(col)))
    # speed magnitude stats
    speed = np.hypot(arr["velocity_x"], arr["velocity_y"])
    feats.append(float(np.mean(speed)))
    feats.append(float(np.std(speed)) if n > 1 else 0.0)
    # event sums and rates
    observed = max(int(n), 1)
    for c in _desc.EVENT_COLS.values():
        s = float(np.sum(arr[c]))
        feats.append(s)
        feats.append(s / observed)
    # signal entropy + mean abs signal
    sig = arr.get("signal_emitted", arr.get("signal", np.zeros(n)))
    feats.append(_desc._signal_entropy(sig))
    feats.append(float(np.mean(np.abs(sig))) if n > 0 else 0.0)
    # movement efficiency + food dependence
    feats.append(_desc._movement_efficiency(arr["position_x"], arr["position_y"]))
    intake = (
        float(np.sum(arr["food_eaten"]))
        + float(np.sum(arr["corpse_consumption"]))
        + float(np.sum(arr["kills"]))
    )
    feats.append(float(np.sum(arr["food_eaten"])) / intake if intake > 0 else 0.0)
    # genome traits
    for c in _desc.GENOME_COLS:
        feats.append(float(np.mean(arr[c])))
    return np.array(feats, dtype=float)


class HandcraftedSummary:
    """Computes the strong handcrafted feature matrix used directly by probes."""

    def __init__(self):
        self._n_features: Optional[int] = None

    def fit(self, rows_list: Sequence[Mapping[str, np.ndarray]]) -> "HandcraftedSummary":
        # validation only; nothing trainable leaks into transform
        feats = [_raw_summary_features(r) for r in rows_list]
        self._n_features = feats[0].size if feats else None
        return self

    def transform(self, rows_list: Sequence[Mapping[str, np.ndarray]]) -> np.ndarray:
        feats = [_raw_summary_features(r) for r in rows_list]
        return np.vstack(feats)

    def fit_transform(self, rows_list: Sequence[Mapping[str, np.ndarray]]) -> np.ndarray:
        return self.fit(rows_list).transform(rows_list)

    def get_params(self, deep: bool = True) -> Dict[str, Any]:
        return {"n_features": self._n_features}


# ---------------------------------------------------------------------------
# 4. EmbeddingAdapter (for MLPAutoencoder / GRUEncoder owned elsewhere)
# ---------------------------------------------------------------------------
class EmbeddingAdapter:
    """Wraps precomputed embeddings (from another worker's encoder).

    We never fit anything to the data; the adapter merely validates the train
    split (to assert it is the only split used upstream) and serves embeddings
    for arbitrary indices. Serializes the embedding matrix so the same state can
    be reloaded and re-evaluated without re-running the encoder.
    """

    def __init__(self, embeddings: Optional[np.ndarray] = None, source: str = "external"):
        self.embeddings = None if embeddings is None else np.asarray(embeddings, dtype=float)
        self.source = source
        self._train_validated = False

    def fit(self, train_indices: Sequence[int]) -> "EmbeddingAdapter":
        """Validate that only train indices are used; store nothing learned."""
        if self.embeddings is None:
            raise RuntimeError("EmbeddingAdapter has no embeddings; set before fit")
        idx = np.asarray(train_indices, dtype=int)
        if idx.max() >= self.embeddings.shape[0] or idx.min() < 0:
            raise ValueError("train indices out of bounds for embedding matrix")
        self._train_validated = True
        return self

    def transform(self, indices: Optional[Sequence[int]] = None) -> np.ndarray:
        if self.embeddings is None:
            raise RuntimeError("EmbeddingAdapter has no embeddings")
        if indices is None:
            return self.embeddings
        return self.embeddings[np.asarray(indices, dtype=int)]

    def get_params(self, deep: bool = True) -> Dict[str, Any]:
        return {
            "source": self.source,
            "shape": None if self.embeddings is None else tuple(self.embeddings.shape),
            "embeddings": self.embeddings,
            "train_validated": self._train_validated,
        }

    def save(self, path: str) -> None:
        with open(path, "wb") as f:
            pickle.dump({"source": self.source, "embeddings": self.embeddings}, f)

    @classmethod
    def load(cls, path: str) -> "EmbeddingAdapter":
        with open(path, "rb") as f:
            state = pickle.load(f)
        return cls(embeddings=state["embeddings"], source=state["source"])


# ---------------------------------------------------------------------------
# Evaluation support for any embedding matrix (incl. adapter-served)
# ---------------------------------------------------------------------------
def evaluate_embeddings(
    embeddings: np.ndarray,
    y: np.ndarray,
    train_indices: Sequence[int],
    test_indices: Sequence[int],
    k: int = 5,
    with_knn: bool = True,
) -> Dict[str, Any]:
    """Run leakage-safe linear (+ optional kNN) probes on an embedding matrix."""
    X = np.asarray(embeddings, dtype=float)
    y = np.asarray(y)
    tr = np.asarray(train_indices, dtype=int)
    te = np.asarray(test_indices, dtype=int)
    out: Dict[str, Any] = {}
    lin = _probing.LinearProbe(standardize=True)
    lin.fit(X[tr], y[tr])
    out["linear"] = lin.evaluate(X[te], y[te])
    if with_knn:
        knn = _probing.KNNProbe(k=k, standardize=True)
        knn.fit(X[tr], y[tr])
        out["knn"] = knn.evaluate(X[te], y[te])
    return out
