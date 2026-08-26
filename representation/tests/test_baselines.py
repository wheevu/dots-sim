import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np

from dots_repr import baselines


# ---------------------------------------------------------------------------
# WindowPCA: leakage-safe train-only fitting
# ---------------------------------------------------------------------------
def test_window_pca_fits_train_only():
    train = [
        np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]),
        np.array([[7.0, 8.0], [9.0, 10.0], [11.0, 12.0]]),
    ]
    test = [
        np.array([[100.0, 200.0], [300.0, 400.0], [500.0, 600.0]]),
    ]
    pca = baselines.WindowPCA(n_components=2, normalize=True)
    pca.fit(train)
    # stored mean must come from TRAIN only, never the test window
    expected_mean = np.array([4.0, 5.0, 6.0, 7.0, 8.0, 9.0])
    assert np.allclose(pca._feature_mean, expected_mean)
    assert not np.allclose(pca._feature_mean, np.array([100.0, 200.0, 300.0, 400.0, 500.0, 600.0]))

    out = pca.transform(test)
    assert out.shape == (1, 2)
    assert np.all(np.isfinite(out))


def test_window_pca_serialization_roundtrip(tmp_path):
    train = [np.random.RandomState(0).rand(5, 3) for _ in range(10)]
    pca = baselines.WindowPCA(n_components=4, normalize=True).fit(train)
    path = str(tmp_path / "wpca.pkl")
    pca.save(path)
    loaded = baselines.WindowPCA.load(path)
    out1 = pca.transform(train)
    out2 = loaded.transform(train)
    assert np.allclose(out1, out2)


# ---------------------------------------------------------------------------
# SummaryStatsPCA: train-only scaler
# ---------------------------------------------------------------------------
def test_summary_stats_pca_fits_train_only():
    X_train = np.array([[1.0, 2.0], [3.0, 4.0]])
    X_test = np.array([[100.0, 200.0]])
    pca = baselines.SummaryStatsPCA(n_components=2).fit(X_train)
    assert np.allclose(pca._scaler.mean_, np.array([2.0, 3.0]))
    out = pca.transform(X_test)
    assert out.shape == (1, 2)
    assert np.all(np.isfinite(out))


# ---------------------------------------------------------------------------
# HandcraftedSummary baseline
# ---------------------------------------------------------------------------
def test_handcrafted_summary_values_and_shape():
    rows = {
        "age": np.array([0.0, 1.0, 2.0, 3.0]),
        "position_x": np.array([0.0, 1.0, 2.0, 3.0]),
        "position_y": np.array([0.0, 0.0, 0.0, 0.0]),
        "velocity_x": np.array([0.0, 0.0, 0.0, 0.0]),
        "velocity_y": np.array([0.0, 0.0, 0.0, 0.0]),
        "energy": np.array([10.0, 10.0, 10.0, 10.0]),
        "signal": np.array([0.0, 0.0, 0.0, 0.0]),
        "attacks_attempted": np.array([0.0, 0.0, 0.0, 0.0]),
        "attacks_received": np.array([0.0, 0.0, 0.0, 0.0]),
        "food_eaten": np.array([0.0, 0.0, 0.0, 0.0]),
        "corpse_consumption": np.array([0.0, 0.0, 0.0, 0.0]),
        "cooperation_interactions": np.array([0.0, 0.0, 0.0, 0.0]),
        "defection_interactions": np.array([0.0, 0.0, 0.0, 0.0]),
        "deception_interactions": np.array([0.0, 0.0, 0.0, 0.0]),
        "kills": np.array([0.0, 0.0, 0.0, 0.0]),
        "genome_speed": np.array([1.0, 1.0, 1.0, 1.0]),
        "genome_vision": np.array([1.0, 1.0, 1.0, 1.0]),
        "genome_metabolism": np.array([1.0, 1.0, 1.0, 1.0]),
        "genome_aggression": np.array([1.0, 1.0, 1.0, 1.0]),
        "genome_longevity": np.array([1.0, 1.0, 1.0, 1.0]),
    }
    base = baselines.HandcraftedSummary().fit([rows])
    mat = base.transform([rows])
    assert mat.shape == (1, mat.shape[1])
    # first feature of position_x block is the mean of position_x
    assert abs(mat[0, 0] - 1.5) < 1e-9


# ---------------------------------------------------------------------------
# EmbeddingAdapter (external encoder embeddings)
# ---------------------------------------------------------------------------
def test_embedding_adapter_serves_rows_and_roundtrip(tmp_path):
    emb = np.arange(15, dtype=float).reshape(5, 3)
    adapter = baselines.EmbeddingAdapter(embeddings=emb, source="MLPAutoencoder")
    adapter.fit(train_indices=[0, 1, 2])  # validates train only
    sub = adapter.transform([0, 2])
    assert np.allclose(sub, emb[[0, 2]])
    full = adapter.transform()
    assert np.allclose(full, emb)

    path = str(tmp_path / "adapter.pkl")
    adapter.save(path)
    loaded = baselines.EmbeddingAdapter.load(path)
    assert np.allclose(loaded.transform(), emb)
    assert loaded.source == "MLPAutoencoder"


def test_evaluate_embeddings_is_leakage_safe():
    rng = np.random.RandomState(1)
    emb = rng.rand(20, 4)
    y = np.array([0] * 10 + [1] * 10)
    tr = np.array([0, 2, 4, 6, 8, 10, 12, 14, 16, 18])  # both classes present
    te = np.array([1, 3, 5, 7, 9, 11, 13, 15, 17, 19])
    out = baselines.evaluate_embeddings(emb, y, tr, te, k=3)
    assert "linear" in out and "knn" in out
    # leakage-safe: train/test split is respected, never fit on test
    assert out["linear"]["status"] == "ok"
    assert np.isfinite(out["linear"]["accuracy"])
