"""Figure generation for behavioral representation learning.

Design rules (see docs/representation-learning.md):

- Matplotlib is the only hard dependency, and it runs headless (Agg).
- UMAP is used for 2D *visualization* when installed; otherwise PCA.
  UMAP/t-SNE are visualization-only. No quantitative function consumes 2D
  coordinates: behavior gradients, partial-life predictability, objective
  ablation, and cross-seed generalization all operate on raw embeddings or
  raw descriptors.
- `generate_figures` only writes a file when its required inputs exist.
  Missing inputs yield explicit `skipped` manifest entries, never fake plots.
- Figures refuse to overwrite existing files unless `force` is set; they
  never touch run/dataset directories.
"""

from __future__ import annotations

import csv
import json
import os

import numpy as np

# Headless backend must be configured before pyplot is imported.
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


# --------------------------------------------------------------------------- #
# Array loading
# --------------------------------------------------------------------------- #
def _load_array(path: str) -> "np.ndarray | None":
    """Load a numeric array from .npy, .npz, or torch .pt. None if missing."""
    if not path or not os.path.exists(path):
        return None
    ext = os.path.splitext(path)[1].lower()
    if ext == ".npy":
        return np.load(path)
    if ext == ".npz":
        data = np.load(path)
        # Return the first stored array for simplicity.
        return data[list(data.files)[0]]
    if ext in (".pt", ".pth"):
        try:
            import torch

            obj = torch.load(path, map_location="cpu")
            if isinstance(obj, dict):
                # Common layout: {"embeddings": Tensor, ...}
                for key in ("embeddings", "emb", "X", "data"):
                    if key in obj:
                        return obj[key].numpy()
                return next(iter(obj.values())).numpy()
            return obj.numpy()
        except Exception:  # pragma: no cover - torch optional
            return None
    return None


def _read_json(path: str) -> "dict | None":
    if not path or not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:
        return None


# --------------------------------------------------------------------------- #
# 2D reduction (visualization only)
# --------------------------------------------------------------------------- #
def reduce_2d(embeddings: np.ndarray, method: str = "auto", random_state: int = 0) -> np.ndarray:
    """Project embeddings to 2D for plotting. Never feed the result to a metric.

    method="auto" uses UMAP if available, else PCA. UMAP is nondeterministic
    across library versions; the random_state pins a single run but is not a
    reproducibility guarantee. See protocol limitations.
    """
    emb = np.asarray(embeddings, dtype=np.float64)
    if method in ("auto", "umap"):
        try:
            import umap  # type: ignore

            reducer = umap.UMAP(
                n_neighbors=15,
                min_dist=0.1,
                n_components=2,
                random_state=random_state,
                metric="euclidean",
            )
            return np.asarray(reducer.fit_transform(emb), dtype=np.float64)
        except ImportError:
            if method == "umap":
                raise RuntimeError(
                    "umap requested but not installed; pip install umap-learn"
                )
            # fall through to PCA for "auto"
    from sklearn.decomposition import PCA

    pca = PCA(n_components=2, random_state=random_state)
    return np.asarray(pca.fit_transform(emb), dtype=np.float64)


# --------------------------------------------------------------------------- #
# Plotting primitives
# --------------------------------------------------------------------------- #
def _save(fig, path: str) -> None:
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def make_embedding_projection(embeddings: np.ndarray, path: str,
                              labels=None, title: str = "Embedding projection") -> str:
    coords = reduce_2d(embeddings, method="auto")
    fig, ax = plt.subplots(figsize=(6, 5))
    if labels is None:
        ax.scatter(coords[:, 0], coords[:, 1], s=6, alpha=0.5)
    else:
        labels = np.asarray(labels)
        for val in np.unique(labels):
            m = labels == val
            ax.scatter(coords[m, 0], coords[m, 1], s=6, alpha=0.5, label=str(val))
        ax.legend(fontsize=7, markerscale=2)
    ax.set_title(title)
    ax.set_xlabel("dim 1 (viz only)")
    ax.set_ylabel("dim 2 (viz only)")
    _save(fig, path)
    return path


def make_strategy_projection(embeddings: np.ndarray, strategy_labels: np.ndarray,
                             path: str) -> str:
    # Labels are added only post-training; callers must supply them.
    return make_embedding_projection(
        embeddings, path, labels=strategy_labels, title="Strategy projection"
    )


def make_lineage_projection(embeddings: np.ndarray, lineage_labels: np.ndarray,
                            path: str) -> str:
    return make_embedding_projection(
        embeddings, path, labels=lineage_labels, title="Lineage projection"
    )


def make_behavior_gradients(descriptors: np.ndarray, embeddings: np.ndarray,
                            path: str, descriptor_names=None) -> str:
    """Continuous behavior gradient: |correlation| of each embedding dim vs
    each descriptor. Operates on raw arrays, never on 2D coordinates."""
    desc = np.asarray(descriptors, dtype=np.float64)
    emb = np.asarray(embeddings, dtype=np.float64)
    if desc.ndim == 1:
        desc = desc[:, None]
    n_desc = desc.shape[1]
    names = descriptor_names or [f"d{i}" for i in range(n_desc)]
    # Mean absolute Pearson correlation per descriptor across embedding dims.
    grad = np.zeros(n_desc)
    for j in range(n_desc):
        corrs = []
        for k in range(emb.shape[1]):
            if np.std(desc[:, j]) > 0 and np.std(emb[:, k]) > 0:
                corrs.append(abs(np.corrcoef(desc[:, j], emb[:, k])[0, 1]))
        grad[j] = float(np.mean(corrs)) if corrs else 0.0
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(range(n_desc), grad)
    ax.set_xticks(range(n_desc))
    ax.set_xticklabels(names, rotation=45, ha="right", fontsize=7)
    ax.set_ylabel("mean |corr| with embeddings")
    ax.set_title("Behavior gradients (quantitative, raw embeddings)")
    _save(fig, path)
    return path


def make_nearest_neighbor_trajectories(query_traj: np.ndarray,
                                       neighbor_traj: np.ndarray, path: str,
                                       query_id: str = "query",
                                       neighbor_id: str = "neighbor") -> str:
    """Plot raw world-space trajectories (positions) of a query and its nearest
    neighbor in embedding space. World coordinates, not 2D projection."""
    q = np.asarray(query_traj, dtype=np.float64)
    n = np.asarray(neighbor_traj, dtype=np.float64)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(q[:, 0], q[:, 1], lw=1.2, label=query_id)
    ax.plot(n[:, 0], n[:, 1], lw=1.2, alpha=0.7, label=neighbor_id)
    ax.set_xlabel("x (world)")
    ax.set_ylabel("y (world)")
    ax.set_title("Nearest-neighbor trajectories")
    ax.legend(fontsize=7)
    _save(fig, path)
    return path


def make_partial_life_predictability(early: np.ndarray, late: np.ndarray,
                                     path: str, descriptor_names=None) -> str:
    """Predict later-life descriptors from early-life summary. Quantitative:
    Spearman-style monotonic association per descriptor, raw arrays only."""
    early_v = np.asarray(early, dtype=np.float64)
    late_v = np.asarray(late, dtype=np.float64)
    if early_v.ndim == 1:
        early_v = early_v[:, None]
    if late_v.ndim == 1:
        late_v = late_v[:, None]
    n_desc = late_v.shape[1]
    names = descriptor_names or [f"d{i}" for i in range(n_desc)]
    from scipy.stats import spearmanr  # optional; falls back to pearson

    rho = np.zeros(n_desc)
    for j in range(n_desc):
        if np.std(late_v[:, j]) == 0:
            rho[j] = 0.0
            continue
        try:
            r = spearmanr(early_v[:, 0], late_v[:, j]).correlation
        except Exception:  # pragma: no cover
            r = np.corrcoef(early_v[:, 0], late_v[:, j])[0, 1]
        rho[j] = 0.0 if np.isnan(r) else float(r)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(range(n_desc), rho)
    ax.set_xticks(range(n_desc))
    ax.set_xticklabels(names, rotation=45, ha="right", fontsize=7)
    ax.set_ylabel("predictability (early->late), Spearman")
    ax.set_title("Partial-life predictability")
    _save(fig, path)
    return path


def make_objective_ablation(results: dict, output_dir: str) -> "tuple[str, str]":
    """results: {config_name: {"metric": float}}. Writes PNG + CSV.

    Quantitative. Uses raw metric values only."""
    os.makedirs(output_dir, exist_ok=True)
    names = list(results.keys())
    metrics = [float(results[n].get("metric", 0.0)) for n in names]
    png = os.path.join(output_dir, "objective_ablation.png")
    csv_path = os.path.join(output_dir, "objective_ablation.csv")
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(range(len(names)), metrics)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=45, ha="right", fontsize=7)
    ax.set_ylabel("held-out metric")
    ax.set_title("Objective ablation")
    _save(fig, png)
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["config", "metric"])
        for n, m in zip(names, metrics):
            w.writerow([n, m])
    return png, csv_path


def make_cross_seed_generalization(results: dict, output_dir: str) -> "tuple[str, str]":
    """results: {seed: {"recall_at_k": float}}. Writes PNG + CSV. Quantitative."""
    os.makedirs(output_dir, exist_ok=True)
    seeds = list(results.keys())
    vals = [float(results[s].get("recall_at_k", 0.0)) for s in seeds]
    png = os.path.join(output_dir, "cross_seed_generalization.png")
    csv_path = os.path.join(output_dir, "cross_seed_generalization.csv")
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(range(len(seeds)), vals)
    ax.set_xticks(range(len(seeds)))
    ax.set_xticklabels([str(s) for s in seeds], rotation=45, ha="right", fontsize=7)
    ax.set_ylabel("Recall@K")
    ax.set_title("Cross-seed generalization")
    _save(fig, png)
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["seed", "recall_at_k"])
        for s, v in zip(seeds, vals):
            w.writerow([s, v])
    return png, csv_path


# --------------------------------------------------------------------------- #
# Orchestrator
# --------------------------------------------------------------------------- #
def generate_figures(run_dir: str, output_dir: str = None, force: bool = False) -> dict:
    """Scan `run_dir` for expected inputs and emit the figure suite.

    Returns a manifest:
        {"run_dir": ..., "figures": [{"name", "status", "path", "reason"}]}

    status is "generated" or "skipped". Skipped entries record why (missing
    input) and NO file is written. Existing files are skipped unless `force`.
    """
    out = output_dir or run_dir
    os.makedirs(out, exist_ok=True)

    figures = []

    def expect(name, path):
        if not os.path.exists(path):
            figures.append({
                "name": name, "status": "skipped", "path": path,
                "reason": "input not found: " + path,
            })
            return False
        return True

    def place(filename):
        path = os.path.join(out, filename)
        if os.path.exists(path) and not force:
            figures.append({
                "name": filename, "status": "skipped", "path": path,
                "reason": "output exists (use --force to replace)",
            })
            return None
        return path

    # 1. embedding_projection.png
    emb = None
    emb_path = os.path.join(run_dir, "embeddings_test.npy")
    if not os.path.exists(emb_path):
        emb_path = os.path.join(run_dir, "embeddings.npy")
    if os.path.exists(emb_path):
        emb = _load_array(emb_path)
        path = place("embedding_projection.png")
        if path:
            make_embedding_projection(emb, path)
            figures.append({"name": "embedding_projection.png", "status": "generated",
                            "path": path, "reason": ""})
    else:
        figures.append({
            "name": "embedding_projection.png", "status": "skipped",
            "path": os.path.join(out, "embedding_projection.png"),
            "reason": "embeddings (embeddings_test.npy / embeddings.npy) not present",
        })

    # 2. strategy_projection.png (labels added post-training only)
    strat = _load_array(os.path.join(run_dir, "labels_strategy.npy"))
    if emb is not None and strat is not None:
        path = place("strategy_projection.png")
        if path:
            make_strategy_projection(emb, strat, path)
            figures.append({"name": "strategy_projection.png", "status": "generated",
                            "path": path, "reason": ""})
    else:
        figures.append({
            "name": "strategy_projection.png", "status": "skipped",
            "path": os.path.join(out, "strategy_projection.png"),
            "reason": "strategy labels not present (added post-training only)",
        })

    # 3. lineage_projection.png
    lin = _load_array(os.path.join(run_dir, "labels_lineage.npy"))
    if emb is not None and lin is not None:
        path = place("lineage_projection.png")
        if path:
            make_lineage_projection(emb, lin, path)
            figures.append({"name": "lineage_projection.png", "status": "generated",
                            "path": path, "reason": ""})
    else:
        figures.append({
            "name": "lineage_projection.png", "status": "skipped",
            "path": os.path.join(out, "lineage_projection.png"),
            "reason": "lineage labels not present",
        })

    # 4. behavior_gradients.png (quantitative, raw embeddings vs descriptors)
    desc = _load_array(os.path.join(run_dir, "descriptors.npy"))
    if emb is not None and desc is not None:
        path = place("behavior_gradients.png")
        if path:
            make_behavior_gradients(desc, emb, path)
            figures.append({"name": "behavior_gradients.png", "status": "generated",
                            "path": path, "reason": ""})
    else:
        figures.append({
            "name": "behavior_gradients.png", "status": "skipped",
            "path": os.path.join(out, "behavior_gradients.png"),
            "reason": "descriptors or embeddings not present",
        })

    # 5. nearest_neighbor_trajectories.png
    q = _load_array(os.path.join(run_dir, "query_traj.npy"))
    nb = _load_array(os.path.join(run_dir, "neighbor_traj.npy"))
    if q is not None and nb is not None:
        path = place("nearest_neighbor_trajectories.png")
        if path:
            make_nearest_neighbor_trajectories(q, nb, path)
            figures.append({"name": "nearest_neighbor_trajectories.png",
                            "status": "generated", "path": path, "reason": ""})
    else:
        figures.append({
            "name": "nearest_neighbor_trajectories.png", "status": "skipped",
            "path": os.path.join(out, "nearest_neighbor_trajectories.png"),
            "reason": "query/neighbor trajectory arrays not present",
        })

    # 6. partial_life_predictability.png (quantitative)
    early = _load_array(os.path.join(run_dir, "partial_early.npy"))
    late = _load_array(os.path.join(run_dir, "partial_late.npy"))
    if early is not None and late is not None:
        path = place("partial_life_predictability.png")
        if path:
            make_partial_life_predictability(early, late, path)
            figures.append({"name": "partial_life_predictability.png",
                            "status": "generated", "path": path, "reason": ""})
    else:
        figures.append({
            "name": "partial_life_predictability.png", "status": "skipped",
            "path": os.path.join(out, "partial_life_predictability.png"),
            "reason": "partial-life (early/late) arrays not present",
        })

    # 7/8. objective_ablation.png + csv
    ablation = _read_json(os.path.join(run_dir, "objective_ablation_results.json"))
    if ablation is not None:
        png, csvp = make_objective_ablation(ablation, out)
        figures.append({"name": "objective_ablation.png", "status": "generated",
                        "path": png, "reason": ""})
        figures.append({"name": "objective_ablation.csv", "status": "generated",
                        "path": csvp, "reason": ""})
    else:
        figures.append({
            "name": "objective_ablation.png", "status": "skipped",
            "path": os.path.join(out, "objective_ablation.png"),
            "reason": "objective_ablation_results.json not present",
        })
        figures.append({
            "name": "objective_ablation.csv", "status": "skipped",
            "path": os.path.join(out, "objective_ablation.csv"),
            "reason": "objective_ablation_results.json not present",
        })

    # 9/10. cross_seed_generalization.png + csv
    cross = _read_json(os.path.join(run_dir, "cross_seed_results.json"))
    if cross is not None:
        png, csvp = make_cross_seed_generalization(cross, out)
        figures.append({"name": "cross_seed_generalization.png", "status": "generated",
                        "path": png, "reason": ""})
        figures.append({"name": "cross_seed_generalization.csv", "status": "generated",
                        "path": csvp, "reason": ""})
    else:
        figures.append({
            "name": "cross_seed_generalization.png", "status": "skipped",
            "path": os.path.join(out, "cross_seed_generalization.png"),
            "reason": "cross_seed_results.json not present",
        })
        figures.append({
            "name": "cross_seed_generalization.csv", "status": "skipped",
            "path": os.path.join(out, "cross_seed_generalization.csv"),
            "reason": "cross_seed_results.json not present",
        })

    return {"run_dir": run_dir, "output_dir": out, "figures": figures}
