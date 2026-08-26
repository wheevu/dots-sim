"""Posthoc behavioral analyses on embeddings and descriptors.

Every function is deterministic and returns structured dicts. Where a quantity
is undefined we return NaN / an explicit status rather than a bogus number.

Naming note: we say *lineages* (same seed+lineage across generations), never
"species" or implying definite parent-descendant relationships.
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from . import metrics as _metrics
from . import probing as _probing


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _probe_report(
    embeddings: np.ndarray,
    y: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    kind: str = "linear",
    k: int = 5,
) -> Dict[str, Any]:
    X = np.asarray(embeddings, dtype=float)
    y = np.asarray(y)
    tr, te = np.asarray(train_idx, dtype=int), np.asarray(test_idx, dtype=int)
    if kind == "linear":
        probe = _probing.LinearProbe(standardize=True)
    else:
        probe = _probing.KNNProbe(k=k, standardize=True)
    probe.fit(X[tr], y[tr])
    return probe.evaluate(X[te], y[te])


# ---------------------------------------------------------------------------
# 1. Partial-life predictability
# ---------------------------------------------------------------------------
def partial_life_predictability(
    partial_embeddings: Mapping[float, np.ndarray],
    targets: np.ndarray,
    train_indices: Sequence[int],
    test_indices: Sequence[int],
    fractions: Sequence[float] = (0.1, 0.25, 0.5, 1.0),
    kind: str = "linear",
    k: int = 5,
) -> Dict[str, Any]:
    """Predict held-out later-life strategy from first-fraction embeddings.

    `partial_embeddings` maps a fraction f -> embedding matrix (n, d) computed
    from the first f of each trajectory's life. `targets` is the later-life
    strategy label (one per trajectory). We train on `train_indices` and
    evaluate on `test_indices` for each fraction, producing a predictability
    curve.
    """
    y = np.asarray(targets)
    tr = np.asarray(train_indices, dtype=int)
    te = np.asarray(test_indices, dtype=int)
    curve: Dict[str, Any] = {}
    for f in fractions:
        if f not in partial_embeddings:
            curve[str(f)] = {
                "status": "missing_fraction",
                "accuracy": float("nan"),
                "macro_f1": float("nan"),
            }
            continue
        Xf = np.asarray(partial_embeddings[f], dtype=float)
        report = _probe_report(Xf, y, tr, te, kind=kind, k=k)
        curve[str(f)] = {
            "status": report["status"],
            "accuracy": report["accuracy"],
            "macro_f1": report["macro_f1"],
            "n_classes_train": report["n_classes_train"],
        }
    return {"fractions": [str(f) for f in fractions], "curve": curve}


# ---------------------------------------------------------------------------
# 2. Cross-generation stability + non-IID lineage overlap audit
# ---------------------------------------------------------------------------
def cross_generation_stability(
    embeddings: np.ndarray,
    generations: np.ndarray,
    lineages: np.ndarray,
    seeds: np.ndarray,
    targets: np.ndarray,
    train_gen_max: int,
    test_gen_min: int,
    train_indices: Optional[Sequence[int]] = None,
    test_indices: Optional[Sequence[int]] = None,
    kind: str = "linear",
    k: int = 5,
) -> Dict[str, Any]:
    """Early/middle train -> later test, with an explicit lineage-overlap audit.

    If splits are not provided, train = generations <= train_gen_max,
    test = generations >= test_gen_min. We then audit how many test
    trajectories share a (seed, lineage) with the train set (non-IID leakage).
    """
    gens = np.asarray(generations)
    lins = np.asarray(lineages)
    sds = np.asarray(seeds)
    if train_indices is None:
        train_indices = np.where(gens <= train_gen_max)[0]
    if test_indices is None:
        test_indices = np.where(gens >= test_gen_min)[0]
    tr = np.asarray(train_indices, dtype=int)
    te = np.asarray(test_indices, dtype=int)

    train_keys = set(zip(sds[tr].tolist(), lins[tr].tolist()))
    test_keys = set(zip(sds[te].tolist(), lins[te].tolist()))
    shared = train_keys & test_keys
    overlap_fraction = len(shared) / len(test_keys) if len(test_keys) else float("nan")

    X = np.asarray(embeddings, dtype=float)
    y = np.asarray(targets)
    report = _probe_report(X, y, tr, te, kind=kind, k=k)
    return {
        "train_gen_max": train_gen_max,
        "test_gen_min": test_gen_min,
        "n_train": int(tr.size),
        "n_test": int(te.size),
        "lineage_overlap_fraction": overlap_fraction,
        "n_lineages_shared": len(shared),
        "accuracy": report["accuracy"],
        "macro_f1": report["macro_f1"],
        "status": report["status"],
    }


# ---------------------------------------------------------------------------
# 3. Cross-seed generalization table
# ---------------------------------------------------------------------------
def cross_seed_generalization(
    embeddings: np.ndarray,
    seeds: np.ndarray,
    targets: np.ndarray,
    kind: str = "linear",
    k: int = 5,
) -> Dict[str, Any]:
    """Train on all other seeds, test on each seed. Returns per-seed table."""
    X = np.asarray(embeddings, dtype=float)
    sds = np.asarray(seeds)
    y = np.asarray(targets)
    table: Dict[str, Any] = {}
    for s in np.unique(sds):
        tr = np.where(sds != s)[0]
        te = np.where(sds == s)[0]
        if tr.size == 0 or te.size == 0:
            table[str(s)] = {"status": "empty_split", "accuracy": float("nan"), "macro_f1": float("nan")}
            continue
        rep = _probe_report(X, y, tr, te, kind=kind, k=k)
        table[str(s)] = {
            "status": rep["status"],
            "accuracy": rep["accuracy"],
            "macro_f1": rep["macro_f1"],
            "n_train": int(tr.size),
            "n_test": int(te.size),
        }
    return {"by_seed": table}


# ---------------------------------------------------------------------------
# 4. Cross-environment transfer + shortcut audit
# ---------------------------------------------------------------------------
def cross_environment_transfer(
    embeddings: np.ndarray,
    experiment_labels: np.ndarray,
    targets: np.ndarray,
    kind: str = "linear",
    k: int = 5,
) -> Dict[str, Any]:
    """Train on all other experiments, test on each experiment."""
    X = np.asarray(embeddings, dtype=float)
    exp = np.asarray(experiment_labels)
    y = np.asarray(targets)
    table: Dict[str, Any] = {}
    for e in np.unique(exp):
        tr = np.where(exp != e)[0]
        te = np.where(exp == e)[0]
        if tr.size == 0 or te.size == 0:
            table[str(e)] = {"status": "empty_split", "accuracy": float("nan"), "macro_f1": float("nan")}
            continue
        rep = _probe_report(X, y, tr, te, kind=kind, k=k)
        table[str(e)] = {
            "status": rep["status"],
            "accuracy": rep["accuracy"],
            "macro_f1": rep["macro_f1"],
            "n_train": int(tr.size),
            "n_test": int(te.size),
        }
    return {"by_experiment": table}


def _onehot(labels: np.ndarray) -> np.ndarray:
    uniq = np.unique(labels)
    idx = {u: i for i, u in enumerate(uniq)}
    out = np.zeros((len(labels), len(uniq)), dtype=float)
    for i, l in enumerate(labels):
        out[i, idx[l]] = 1.0
    return out


def shortcut_audit(
    embeddings: np.ndarray,
    static_fields: np.ndarray,
    targets: np.ndarray,
    train_indices: Sequence[int],
    test_indices: Sequence[int],
    kind: str = "linear",
    k: int = 5,
) -> Dict[str, Any]:
    """Compare embedding probe to a classifier fed only static fields.

    The encoder is NEVER given the experiment/static field as input; this audit
    measures whether a trivially-shortcut classifier (trained on static fields
    such as genome traits + experiment) already predicts the behavior. If the
    static classifier is near the embedding classifier, the embedding may be
    exploiting an environment shortcut rather than learned behavior.
    """
    X = np.asarray(embeddings, dtype=float)
    S = np.asarray(static_fields, dtype=float)
    y = np.asarray(targets)
    tr = np.asarray(train_indices, dtype=int)
    te = np.asarray(test_indices, dtype=int)

    emb_rep = _probe_report(X, y, tr, te, kind=kind, k=k)
    # static classifier (logistic) on static fields only
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    sc = StandardScaler().fit(S[tr])
    clf = LogisticRegression(max_iter=1000)
    try:
        clf.fit(sc.transform(S[tr]), y[tr])
        pred = clf.predict(sc.transform(S[te]))
        from sklearn.metrics import accuracy_score, f1_score

        labels = np.array(sorted(set(np.unique(y[tr]).tolist()) | set(np.unique(y[te]).tolist())))
        static_acc = float(accuracy_score(y[te], pred))
        static_f1 = float(f1_score(y[te], pred, labels=labels, average="macro", zero_division=0))
        static_status = "ok"
    except Exception as e:  # pragma: no cover - defensive
        static_acc, static_f1, static_status = float("nan"), float("nan"), f"failed: {e}"

    return {
        "embedding_accuracy": emb_rep["accuracy"],
        "embedding_macro_f1": emb_rep["macro_f1"],
        "static_field_accuracy": static_acc,
        "static_field_macro_f1": static_f1,
        "shortcut_risk": (
            "high"
            if (static_acc - emb_rep["accuracy"]) > -0.05 and static_acc > 0.7
            else "low"
        ),
        "note": (
            "embedding classifier was NOT fed the experiment/static field; "
            "this compares against a classifier that was"
        ),
    }


# ---------------------------------------------------------------------------
# 5. Continuous-vs-category comparison
# ---------------------------------------------------------------------------
def continuous_vs_category(
    descriptor_matrix: np.ndarray,
    category_labels: np.ndarray,
) -> Dict[str, Any]:
    """Per-category means and an honest ANOVA effect size (eta-squared)."""
    D = np.asarray(descriptor_matrix, dtype=float)
    cats = np.asarray(category_labels)
    n, d = D.shape
    grand_mean = D.mean(axis=0)
    overall_ss = np.sum((D - grand_mean) ** 2, axis=0)
    per_cat: Dict[str, Any] = {}
    eta_sq = np.zeros(d)
    for c in np.unique(cats):
        mask = cats == c
        per_cat[str(c)] = {
            "n": int(mask.sum()),
            "mean": D[mask].mean(axis=0).tolist() if mask.sum() > 0 else [float("nan")] * d,
        }
        if mask.sum() > 0:
            ss_between = mask.sum() * ((D[mask].mean(axis=0) - grand_mean) ** 2)
            eta_sq += ss_between
    eta_sq = np.divide(eta_sq, overall_ss, out=np.zeros(d), where=overall_ss > 0)
    return {
        "per_category": per_cat,
        "eta_squared_per_descriptor": eta_sq.tolist(),
        "n_descriptors": int(d),
        "n_samples": int(n),
    }


# ---------------------------------------------------------------------------
# 6. Lineage drift
# ---------------------------------------------------------------------------
def lineage_drift(
    embeddings: np.ndarray,
    seeds: np.ndarray,
    lineages: np.ndarray,
    time_order: np.ndarray,
    genome_traits: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Within-lineage chronological embedding drift vs between-lineage distance.

    We say "lineages" (same seed+lineage), never species. Computes:
      - within-lineage mean consecutive embedding distance (chronological)
      - between-lineage mean pairwise distance (different seed+lineage)
      - if genome_traits given: Spearman between genome-trait distance and
        embedding distance
    """
    X = np.asarray(embeddings, dtype=float)
    sds = np.asarray(seeds)
    lins = np.asarray(lineages)
    order = np.asarray(time_order)
    n = X.shape[0]

    keys = list(zip(sds.tolist(), lins.tolist()))
    from collections import defaultdict

    groups = defaultdict(list)
    for i, key in enumerate(keys):
        groups[key].append(i)
    within = []
    for key, idxs in groups.items():
        if len(idxs) < 2:
            continue
        sorted_idx = sorted(idxs, key=lambda i: order[i])
        for a, b in zip(sorted_idx[:-1], sorted_idx[1:]):
            within.append(float(np.linalg.norm(X[a] - X[b])))
    within_mean = float(np.mean(within)) if within else float("nan")

    # between-lineage: sample pairs with different keys
    rng = np.random.default_rng(0)
    between = []
    all_idx = list(range(n))
    attempts = 0
    while len(between) < min(2000, max(1, n * n // 4)) and attempts < 20000:
        attempts += 1
        i, j = rng.integers(0, n, 2)
        if i == j or keys[i] == keys[j]:
            continue
        between.append(float(np.linalg.norm(X[i] - X[j])))
    between_mean = float(np.mean(between)) if between else float("nan")

    geno_corr = None
    if genome_traits is not None:
        G = np.asarray(genome_traits, dtype=float)
        gd, ed = [], []
        rng2 = np.random.default_rng(1)
        attempts = 0
        while len(gd) < min(2000, max(1, n * n // 4)) and attempts < 20000:
            attempts += 1
            i, j = rng2.integers(0, n, 2)
            if i == j or keys[i] == keys[j]:
                continue
            gd.append(float(np.linalg.norm(G[i] - G[j])))
            ed.append(float(np.linalg.norm(X[i] - X[j])))
        if len(gd) >= 3:
            from scipy.stats import spearmanr

            rho, p = spearmanr(gd, ed)
            geno_corr = {"rho": float(rho), "p": float(p), "n_pairs": len(gd)}
        else:
            geno_corr = {"rho": float("nan"), "p": float("nan"), "n_pairs": len(gd)}

    return {
        "within_lineage_drift_mean": within_mean,
        "between_lineage_distance_mean": between_mean,
        "n_within_pairs": len(within),
        "n_between_pairs": len(between),
        "genome_trait_distance_correlation": geno_corr,
    }


# ---------------------------------------------------------------------------
# 7. Genotype/phenotype neighbor disagreement
# ---------------------------------------------------------------------------
def genotype_phenotype_disagreement(
    embeddings: np.ndarray,
    genome_traits: np.ndarray,
    k: int = 5,
) -> Dict[str, Any]:
    """Nearest neighbors by embedding (phenotype) vs by genome (genotype).

    Returns mean Jaccard disagreement between the two k-neighbor sets.
    """
    X = np.asarray(embeddings, dtype=float)
    G = np.asarray(genome_traits, dtype=float)
    n = X.shape[0]
    kk = min(k, n - 1)
    disagreements = []
    for i in range(n):
        emb_d = np.linalg.norm(X - X[i], axis=1)
        emb_d[i] = np.inf
        emb_nbr = set(np.argsort(emb_d, kind="stable")[:kk].tolist())
        gen_d = np.linalg.norm(G - G[i], axis=1)
        gen_d[i] = np.inf
        gen_nbr = set(np.argsort(gen_d, kind="stable")[:kk].tolist())
        union = emb_nbr | gen_nbr
        inter = emb_nbr & gen_nbr
        if union:
            disagreements.append(1.0 - len(inter) / len(union))
    return {
        "k": int(kk),
        "mean_disagreement": float(np.mean(disagreements)) if disagreements else float("nan"),
        "n": int(n),
    }


# ---------------------------------------------------------------------------
# 8. Society pre/post first-betrayal windows
# ---------------------------------------------------------------------------
def prepost_betrayal_windows(
    rows_per_traj: Sequence[Mapping[str, np.ndarray]],
    window: int = 20,
) -> List[Dict[str, Any]]:
    """For each society trajectory, compare behavior before/after first deception.

    Returns per-trajectory pre/post means of cooperation, attack, energy and the
    betrayal tick. Trajectories with no deception return {"betrayal": False}.
    """
    out: List[Dict[str, Any]] = []
    for rows in rows_per_traj:
        arr = {k: np.asarray(v, dtype=float) for k, v in rows.items()}
        n = arr["age"].size
        dec = arr.get("deception_interactions", np.zeros(n))
        betray_tick = int(np.argmax(dec > 0)) if np.any(dec > 0) else -1
        if betray_tick < 0:
            out.append({"betrayal": False, "reason": "no deception event observed"})
            continue
        lo = max(0, betray_tick - window)
        hi = min(n, betray_tick + window)
        pre = slice(lo, betray_tick)
        post = slice(betray_tick, hi)

        def _mean(slc, col):
            c = arr.get(col, np.zeros(n))[slc]
            return float(np.mean(c)) if c.size > 0 else float("nan")

        out.append(
            {
                "betrayal": True,
                "betrayal_tick": betray_tick,
                "pre_cooperation": _mean(pre, "cooperation_interactions"),
                "post_cooperation": _mean(post, "cooperation_interactions"),
                "pre_attack": _mean(pre, "attacks_attempted"),
                "post_attack": _mean(post, "attacks_attempted"),
                "pre_energy": _mean(pre, "energy"),
                "post_energy": _mean(post, "energy"),
            }
        )
    return out


# ---------------------------------------------------------------------------
# 9. Within-trajectory change-point detector
# ---------------------------------------------------------------------------
def change_point_detector(
    window_embeddings: np.ndarray,
    event_ticks: Optional[Mapping[str, Optional[int]]] = None,
    threshold_k: float = 3.0,
) -> Dict[str, Any]:
    """Robust change points from successive window-embedding distances.

    distance_t = ||e_t - e_{t-1}|| ; threshold = median + k*MAD.
    Event alignment maps each requested event (first kill, first betrayal,
    first corpse eaten, severe energy collapse) to its nearest change point.
    Returns {"changed": False, ...} honestly when no change exceeds threshold.
    """
    E = np.asarray(window_embeddings, dtype=float)
    T = E.shape[0]
    if T < 2:
        return {"changed": False, "reason": "fewer than 2 windows", "change_points": []}
    dists = np.linalg.norm(E[1:] - E[:-1], axis=1)
    med = np.median(dists)
    mad = np.median(np.abs(dists - med))
    if mad == 0:
        # degenerate: use a small floor so threshold is finite but meaningful
        mad = 1e-9
    threshold = med + threshold_k * mad * 1.4826
    change_points = [int(t + 1) for t in range(len(dists)) if dists[t] > threshold]

    alignment: Dict[str, Any] = {}
    if event_ticks and change_points:
        cps = np.array(change_points, dtype=int)
        for name, tick in event_ticks.items():
            if tick is None:
                alignment[name] = {"event_tick": None, "nearest_change_point": None}
                continue
            nearest = int(cps[np.argmin(np.abs(cps - int(tick)))])
            alignment[name] = {
                "event_tick": int(tick),
                "nearest_change_point": nearest,
                "gap": int(nearest - int(tick)),
            }
    return {
        "changed": len(change_points) > 0,
        "change_points": change_points,
        "n_change_points": len(change_points),
        "median_step_distance": float(med),
        "mad_step_distance": float(mad),
        "threshold": float(threshold),
        "event_alignment": alignment,
    }


# ---------------------------------------------------------------------------
# 10. False-negative diagnostic for a contrastive batch
# ---------------------------------------------------------------------------
def false_negative_diagnostic(
    batch_embeddings: np.ndarray,
    trajectory_ids: np.ndarray,
    seed_lineage: np.ndarray,
    categories: np.ndarray,
    distance_threshold: float,
) -> Dict[str, Any]:
    """Fraction of candidate negatives that are actually false negatives.

    In a contrastive batch, every non-anchor pair (i, j) with i != j is a
    candidate negative. We measure what fraction are:
      - same trajectory as the anchor (trivially a false negative)
      - same (seed, lineage) as the anchor (lineage false negative)
      - behaviorally near the anchor (small embedding distance OR same category)
    We do NOT implement contrastive training; this only diagnoses batch quality.
    """
    X = np.asarray(batch_embeddings, dtype=float)
    traj = np.asarray(trajectory_ids)
    sl = np.asarray(seed_lineage)
    cats = np.asarray(categories)
    n = X.shape[0]

    n_pairs = 0
    f_same_traj = 0
    f_same_lineage = 0
    f_behavior_near = 0
    f_same_category = 0
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            n_pairs += 1
            if traj[i] == traj[j]:
                f_same_traj += 1
            if sl[i] == sl[j]:
                f_same_lineage += 1
            d = float(np.linalg.norm(X[i] - X[j]))
            if d < distance_threshold:
                f_behavior_near += 1
            if cats[i] == cats[j]:
                f_same_category += 1
    denom = max(n_pairs, 1)
    return {
        "n_candidate_negatives": n_pairs,
        "fraction_same_trajectory": f_same_traj / denom,
        "fraction_same_seed_lineage": f_same_lineage / denom,
        "fraction_behaviorally_near": f_behavior_near / denom,
        "fraction_same_category": f_same_category / denom,
        "distance_threshold": float(distance_threshold),
        "note": "diagnostic only; no contrastive training performed",
    }
