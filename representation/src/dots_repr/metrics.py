"""Behavioral metrics in the original embedding space only.

All functions return explicit (value, reason) tuples where undefinedness is
possible, so callers never receive a bogus zero. NaN is used to signal
"undefined / unavailable", never a silently wrong finite number.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import (
    accuracy_score,
    adjusted_rand_score,
    f1_score,
    silhouette_score as _sk_silhouette,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

Undefined = Tuple[float, str]


def _to_float(x: Any) -> float:
    return float(x)


def silhouette(X: np.ndarray, labels: np.ndarray) -> Undefined:
    """Silhouette score with explicit undefined guards."""
    X = np.asarray(X, dtype=float)
    labels = np.asarray(labels)
    n = X.shape[0]
    uniq = np.unique(labels)
    if n < 2:
        return (float("nan"), "silhouette undefined: fewer than 2 samples")
    if len(uniq) < 2:
        return (float("nan"), "silhouette undefined: only one cluster")
    if len(uniq) == n:
        return (float("nan"), "silhouette undefined: every point its own cluster")
    try:
        s = _sk_silhouette(X, labels, metric="euclidean")
    except Exception as e:  # pragma: no cover - defensive
        return (float("nan"), f"silhouette failed: {e}")
    return (float(s), "")


def adjusted_rand(labels_true: np.ndarray, labels_pred: np.ndarray) -> Undefined:
    """Adjusted Rand index; guarded when variation is absent."""
    lt = np.asarray(labels_true)
    lp = np.asarray(labels_pred)
    if lt.size == 0 or lt.size != lp.size:
        return (float("nan"), "ARI undefined: empty or mismatched label arrays")
    if len(np.unique(lt)) < 2 and len(np.unique(lp)) < 2:
        return (
            float("nan"),
            "ARI undefined: need variation in at least one label set",
        )
    try:
        a = adjusted_rand_score(lt, lp)
    except Exception as e:  # pragma: no cover - defensive
        return (float("nan"), f"ARI failed: {e}")
    return (float(a), "")


def _standardize_train_only(X_train, X_test, standardize: bool):
    if not standardize:
        return X_train, X_test
    scaler = StandardScaler().fit(X_train)
    return scaler.transform(X_train), scaler.transform(X_test), scaler


def linear_probe(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    standardize: bool = True,
    max_iter: int = 1000,
) -> Dict[str, Any]:
    """Split-aware linear logistic probe. Standardization fitted on train only."""
    X_train = np.asarray(X_train, dtype=float)
    X_test = np.asarray(X_test, dtype=float)
    y_train = np.asarray(y_train)
    y_test = np.asarray(y_test)
    classes = np.unique(y_train)
    result: Dict[str, Any] = {
        "method": "linear_logistic",
        "status": "ok",
        "accuracy": float("nan"),
        "macro_f1": float("nan"),
        "n_train": int(X_train.shape[0]),
        "n_test": int(X_test.shape[0]),
        "n_classes_train": int(classes.size),
        "class_support": {},
        "confusion_counts": None,
        "reason": "",
    }
    if classes.size < 2:
        result["status"] = "insufficient_classes"
        result["reason"] = "linear probe needs >=2 classes in train"
        result["class_support"] = {str(c): int((y_train == c).sum()) for c in classes}
        return result

    if standardize:
        Xtr, Xte, _ = _standardize_train_only(X_train, X_test, True)
    else:
        Xtr, Xte = X_train, X_test

    clf = LogisticRegression(max_iter=max_iter)
    clf.fit(Xtr, y_train)
    pred = clf.predict(Xte)

    present_test = np.unique(y_test)
    labels = np.array(sorted(set(classes.tolist()) | set(present_test.tolist())))
    result["accuracy"] = float(accuracy_score(y_test, pred))
    result["macro_f1"] = float(
        f1_score(y_test, pred, labels=labels, average="macro", zero_division=0)
    )
    result["class_support"] = {
        str(c): int((y_test == c).sum()) for c in labels
    }
    # confusion counts as (true, pred) -> count
    from collections import Counter

    conf = Counter()
    for t, p in zip(y_test, pred):
        conf[(str(t), str(p))] += 1
    result["confusion_counts"] = dict(conf)
    return result


def knn_probe(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    k: int = 5,
    standardize: bool = True,
) -> Dict[str, Any]:
    """Split-aware kNN probe. Standardization fitted on train only."""
    X_train = np.asarray(X_train, dtype=float)
    X_test = np.asarray(X_test, dtype=float)
    y_train = np.asarray(y_train)
    y_test = np.asarray(y_test)
    classes = np.unique(y_train)
    result: Dict[str, Any] = {
        "method": f"knn_k{k}",
        "status": "ok",
        "accuracy": float("nan"),
        "macro_f1": float("nan"),
        "n_train": int(X_train.shape[0]),
        "n_test": int(X_test.shape[0]),
        "n_classes_train": int(classes.size),
        "class_support": {},
        "confusion_counts": None,
        "reason": "",
    }
    if classes.size < 2:
        result["status"] = "insufficient_classes"
        result["reason"] = "kNN probe needs >=2 classes in train"
        result["class_support"] = {str(c): int((y_train == c).sum()) for c in classes}
        return result

    kk = int(min(k, X_train.shape[0]))
    if standardize:
        Xtr, Xte, _ = _standardize_train_only(X_train, X_test, True)
    else:
        Xtr, Xte = X_train, X_test

    clf = KNeighborsClassifier(n_neighbors=max(kk, 1))
    clf.fit(Xtr, y_train)
    pred = clf.predict(Xte)

    present_test = np.unique(y_test)
    labels = np.array(sorted(set(classes.tolist()) | set(present_test.tolist())))
    result["accuracy"] = float(accuracy_score(y_test, pred))
    result["macro_f1"] = float(
        f1_score(y_test, pred, labels=labels, average="macro", zero_division=0)
    )
    result["class_support"] = {str(c): int((y_test == c).sum()) for c in labels}
    from collections import Counter

    conf = Counter()
    for t, p in zip(y_test, pred):
        conf[(str(t), str(p))] += 1
    result["confusion_counts"] = dict(conf)
    return result


def recall_at_k(
    embeddings: np.ndarray,
    categories: np.ndarray,
    trajectory_ids: Optional[np.ndarray] = None,
    query_indices: Optional[Sequence[int]] = None,
    k: int = 5,
    exclude_self: bool = True,
    exclude_same_trajectory: bool = True,
    genome_traits: Optional[np.ndarray] = None,
    exclude_genome_duplicates: bool = False,
) -> Dict[str, Any]:
    """Recall@K behavioral retrieval.

    Relevant = sharing the query's behavior category. We exclude the query,
    optionally its whole trajectory, and optionally exact genome duplicates.
    Recall@k = (#relevant retrieved in top-k) / (#relevant in corpus).
    """
    X = np.asarray(embeddings, dtype=float)
    cats = np.asarray(categories)
    n = X.shape[0]
    if query_indices is None:
        query_indices = list(range(n))
    if trajectory_ids is None:
        trajectory_ids = np.arange(n)
    traj = np.asarray(trajectory_ids)

    per_query: List[float] = []
    per_query_counts: List[int] = []
    for q in query_indices:
        qcat = cats[q]
        qtraj = traj[q]
        if exclude_genome_duplicates and genome_traits is not None:
            qgeno = genome_traits[q]
        # candidate set
        cand = []
        for j in range(n):
            if j == q:
                continue
            if exclude_same_trajectory and traj[j] == qtraj:
                continue
            if exclude_genome_duplicates and genome_traits is not None:
                if np.array_equal(genome_traits[j], qgeno):
                    continue
            cand.append(j)
        if len(cand) == 0:
            per_query.append(float("nan"))
            per_query_counts.append(0)
            continue
        dists = np.linalg.norm(X[cand] - X[q], axis=1)
        order = np.argsort(dists, kind="stable")
        topk = order[:k]
        relevant_total = sum(1 for j in cand if cats[j] == qcat)
        relevant_retrieved = sum(1 for j in topk if cats[cand[j]] == qcat)
        if relevant_total == 0:
            per_query.append(float("nan"))
        else:
            per_query.append(relevant_retrieved / relevant_total)
        per_query_counts.append(relevant_total)

    vals = np.array([v for v in per_query if not np.isnan(v)])
    return {
        "k": int(k),
        "mean_recall_at_k": float(vals.mean()) if vals.size > 0 else float("nan"),
        "n_queries": len(query_indices),
        "n_queries_with_relevant": int(vals.size),
        "exclude_self": exclude_self,
        "exclude_same_trajectory": exclude_same_trajectory,
        "exclude_genome_duplicates": exclude_genome_duplicates,
        "per_query": per_query,
    }


def spearman_descriptor_vs_embedding(
    embeddings: np.ndarray,
    descriptor_matrix: np.ndarray,
    max_pairs: Optional[int] = None,
    seed: int = 0,
) -> Dict[str, Any]:
    """Spearman between pairwise embedding distance and descriptor distance.

    Deterministic pair subsampling and finite-value filtering. Returns
    (rho, p, n_used) plus undefined guards.
    """
    X = np.asarray(embeddings, dtype=float)
    D = np.asarray(descriptor_matrix, dtype=float)
    n = X.shape[0]
    if n < 2:
        return {
            "rho": float("nan"),
            "p": float("nan"),
            "n_pairs": 0,
            "reason": "need >=2 samples for pairwise distances",
        }
    import itertools

    all_pairs = list(itertools.combinations(range(n), 2))
    if max_pairs is not None and len(all_pairs) > max_pairs:
        rng = np.random.default_rng(seed)
        sel = rng.choice(len(all_pairs), max_pairs, replace=False)
        all_pairs = [all_pairs[int(i)] for i in sel]

    emb_d, desc_d = [], []
    for i, j in all_pairs:
        ed = float(np.linalg.norm(X[i] - X[j]))
        dd = float(np.linalg.norm(D[i] - D[j]))
        if not (np.isfinite(ed) and np.isfinite(dd)):
            continue
        emb_d.append(ed)
        desc_d.append(dd)

    if len(emb_d) < 3:
        return {
            "rho": float("nan"),
            "p": float("nan"),
            "n_pairs": len(emb_d),
            "reason": "fewer than 3 finite pairs",
        }
    rho, p = spearmanr(emb_d, desc_d)
    return {
        "rho": float(rho),
        "p": float(p),
        "n_pairs": len(emb_d),
        "reason": "",
    }
