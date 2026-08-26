"""Tests for figure generation.

Covers: missing-data produces a skip manifest with no fabricated plots, a
tiny real projection actually writes a valid PNG under Agg, 2D reduction
shape, and that quantitative helpers accept raw arrays (no 2D coords).
"""

import os
import sys
import json

import numpy as np
import pytest

_SRC = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "representation", "src",
)
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from dots_repr import figures  # noqa: E402


def test_missing_data_yields_skip_manifest_and_no_png(tmp_path):
    manifest = figures.generate_figures(str(tmp_path))
    assert all(f["status"] == "skipped" for f in manifest["figures"])
    # No fabricated plot files on disk.
    written = [f for f in os.listdir(tmp_path) if f.endswith(".png")]
    assert written == []


def test_tiny_real_projection_writes_png(tmp_path):
    rng = np.random.default_rng(0)
    emb = rng.standard_normal((50, 16))
    out = tmp_path / "embedding_projection.png"
    figures.make_embedding_projection(emb, str(out))
    assert out.exists()
    assert out.stat().st_size > 0
    # PNG magic bytes.
    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_reduce_2d_shape_and_methods():
    rng = np.random.default_rng(1)
    emb = rng.standard_normal((40, 32))
    coords = figures.reduce_2d(emb, method="pca")
    assert coords.shape == (40, 2)
    # auto should at least not crash and return 2D
    coords2 = figures.reduce_2d(emb, method="auto")
    assert coords2.shape == (40, 2)


def test_quantitative_helpers_accept_raw_arrays(tmp_path):
    rng = np.random.default_rng(2)
    emb = rng.standard_normal((30, 8))
    desc = rng.standard_normal((30, 3))
    out = tmp_path / "behavior_gradients.png"
    figures.make_behavior_gradients(desc, emb, str(out))
    assert out.exists() and out.stat().st_size > 0

    early = rng.standard_normal((25, 1))
    late = rng.standard_normal((25, 3))
    out2 = tmp_path / "partial_life_predictability.png"
    figures.make_partial_life_predictability(early, late, str(out2))
    assert out2.exists() and out2.stat().st_size > 0


def test_objective_ablation_writes_png_and_csv(tmp_path):
    results = {
        "masked": {"metric": 0.81},
        "next_step": {"metric": 0.55},
        "temporal_order": {"metric": 0.49},
        "combined": {"metric": 0.84},
    }
    png, csvp = figures.make_objective_ablation(results, str(tmp_path))
    assert os.path.exists(png) and os.path.exists(csvp)
    with open(csvp) as fh:
        lines = fh.read().strip().splitlines()
    assert lines[0] == "config,metric"
    assert len(lines) == 5


def test_cross_seed_writes_png_and_csv(tmp_path):
    results = {"seed1": {"recall_at_k": 0.6}, "seed2": {"recall_at_k": 0.62}}
    png, csvp = figures.make_cross_seed_generalization(results, str(tmp_path))
    assert os.path.exists(png) and os.path.exists(csvp)
