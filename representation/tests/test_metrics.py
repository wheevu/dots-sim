import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np

from dots_repr import metrics, retrieval


# ---------------------------------------------------------------------------
# silhouette
# ---------------------------------------------------------------------------
def test_silhouette_clear_clusters():
    X = np.array([[0.0], [1.0], [10.0], [11.0]])
    labels = np.array([0, 0, 1, 1])
    val, reason = metrics.silhouette(X, labels)
    assert np.isfinite(val)
    assert -1.0 <= val <= 1.0
    assert reason == ""


def test_silhouette_undefined_single_cluster():
    X = np.array([[0.0], [1.0], [2.0]])
    labels = np.array([0, 0, 0])
    val, reason = metrics.silhouette(X, labels)
    assert np.isnan(val)
    assert "undefined" in reason.lower()


def test_silhouette_undefined_all_singletons():
    X = np.array([[0.0], [1.0], [2.0]])
    labels = np.array([0, 1, 2])
    val, reason = metrics.silhouette(X, labels)
    assert np.isnan(val)


# ---------------------------------------------------------------------------
# adjusted rand
# ---------------------------------------------------------------------------
def test_adjusted_rand_identical():
    lt = np.array([0, 0, 1, 1, 2])
    lp = np.array([0, 0, 1, 1, 2])
    val, reason = metrics.adjusted_rand(lt, lp)
    assert abs(val - 1.0) < 1e-9


def test_adjusted_rand_undefined_no_variation():
    lt = np.array([0, 0, 0])
    lp = np.array([1, 1, 1])
    val, reason = metrics.adjusted_rand(lt, lp)
    assert np.isnan(val)
    assert "undefined" in reason.lower()


# ---------------------------------------------------------------------------
# linear probe
# ---------------------------------------------------------------------------
def test_linear_probe_separable():
    X = np.array([[0.0], [0.0], [1.0], [1.0]])
    y = np.array([0, 0, 1, 1])
    tr, te = np.array([0, 2]), np.array([1, 3])
    res = metrics.linear_probe(X[tr], y[tr], X[te], y[te])
    assert res["status"] == "ok"
    assert res["accuracy"] == 1.0
    assert res["macro_f1"] == 1.0
    assert res["confusion_counts"] is not None


def test_linear_probe_insufficient_classes():
    X = np.array([[0.0], [0.0]])
    y = np.array([0, 0])
    res = metrics.linear_probe(X, y, X, y)
    assert res["status"] == "insufficient_classes"
    assert np.isnan(res["accuracy"])


# ---------------------------------------------------------------------------
# knn probe
# ---------------------------------------------------------------------------
def test_knn_probe():
    X = np.array([[0.0], [0.1], [10.0], [10.1]])
    y = np.array([0, 0, 1, 1])
    tr, te = np.array([0, 2]), np.array([1, 3])
    res = metrics.knn_probe(X[tr], y[tr], X[te], y[te], k=1)
    assert res["status"] == "ok"
    assert res["accuracy"] == 1.0


# ---------------------------------------------------------------------------
# recall at k
# ---------------------------------------------------------------------------
def test_recall_at_k_value():
    X = np.array([[0.0], [0.05], [5.0], [5.05], [100.0], [100.05]])
    cats = np.array(["X", "X", "X", "X", "Y", "Y"])
    traj = np.array([0, 0, 1, 1, 2, 2])
    res = metrics.recall_at_k(X, cats, trajectory_ids=traj, k=2, exclude_same_trajectory=True)
    # query idx0 (X, traj0): exclude idx1. relevant = idx2, idx3 (both X,
    # distance ~5). top-2 nearest are idx2, idx3 -> both relevant -> recall 1.0
    assert abs(res["mean_recall_at_k"] - 1.0) < 1e-9


# ---------------------------------------------------------------------------
# spearman descriptor vs embedding
# ---------------------------------------------------------------------------
def test_spearman_perfect():
    X = np.array([[0.0], [1.0], [2.0], [3.0]])
    D = np.array([[0.0], [1.0], [2.0], [3.0]])
    r = metrics.spearman_descriptor_vs_embedding(X, D)
    assert abs(r["rho"] - 1.0) < 1e-9
    assert r["n_pairs"] == 6  # C(4,2)


# ---------------------------------------------------------------------------
# retrieval exclusions
# ---------------------------------------------------------------------------
def test_retrieval_excludes_same_trajectory():
    X = np.array([[0.0], [0.5], [5.0], [100.0]])
    traj = np.array([0, 0, 1, 2])
    seeds = np.array([0, 0, 0, 0])
    lins = np.array([0, 0, 0, 0])
    cats = np.array(["X", "X", "X", "Y"])
    neigh = retrieval.retrieve_neighbors(
        X, 0, traj, seeds, lins, cats, k=5, exclude_same_trajectory=True
    )
    assert all(n["trajectory_id"] != 0 for n in neigh)


def test_retrieval_excludes_genome_duplicates():
    X = np.array([[0.0], [0.5], [5.0]])
    traj = np.array([0, 1, 2])
    seeds = np.array([0, 0, 0])
    lins = np.array([0, 0, 0])
    cats = np.array(["X", "X", "X"])
    genome = np.array([[1.0, 1.0], [1.0, 1.0], [2.0, 2.0]])  # idx0,1 identical
    neigh = retrieval.retrieve_neighbors(
        X, 0, traj, seeds, lins, cats, k=5,
        exclude_same_trajectory=False, genome_traits=genome,
        exclude_genome_duplicates=True,
    )
    assert all(not n.get("genome_identical", False) for n in neigh)
    # idx1 excluded due to identical genome
    assert all(n["index"] != 1 for n in neigh)
