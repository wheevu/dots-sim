"""Nearest-neighbor behavioral retrieval across seeds and (seed, lineage).

The retrieval directly tests whether behaviorally similar dots are embedded
near each other *across* seeds and lineages, not just within a run. The query
trajectory is always excluded; exact genome duplicates can optionally be
excluded so we measure behavioral (not merely genomic) neighbors.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np


@dataclass
class RetrievalCorpus:
    """Holds embeddings plus per-trajectory metadata for neighbor queries.

    All arrays are aligned by trajectory index (row order).
    """

    embeddings: np.ndarray
    trajectory_ids: np.ndarray
    seeds: np.ndarray
    lineages: np.ndarray
    categories: np.ndarray
    descriptors: Optional[np.ndarray] = None  # (n, d) continuous descriptor matrix
    genome_traits: Optional[np.ndarray] = None  # (n, g) genome trait matrix
    metadata: Optional[List[Dict[str, Any]]] = field(default_factory=list)

    def __post_init__(self):
        self.embeddings = np.asarray(self.embeddings, dtype=float)
        self.trajectory_ids = np.asarray(self.trajectory_ids)
        self.seeds = np.asarray(self.seeds)
        self.lineages = np.asarray(self.lineages)
        self.categories = np.asarray(self.categories)
        if self.descriptors is not None:
            self.descriptors = np.asarray(self.descriptors, dtype=float)
        if self.genome_traits is not None:
            self.genome_traits = np.asarray(self.genome_traits, dtype=float)

    def query(
        self,
        query_idx: int,
        k: int = 5,
        exclude_same_trajectory: bool = True,
        exclude_genome_duplicates: bool = False,
    ) -> List[Dict[str, Any]]:
        """Return the k nearest neighbors (excluding the query) as dicts."""
        n = self.embeddings.shape[0]
        q = self.embeddings[query_idx]
        qtraj = self.trajectory_ids[query_idx]
        qgeno = (
            self.genome_traits[query_idx]
            if self.genome_traits is not None
            else None
        )
        cand_idx, cand_dist = [], []
        for j in range(n):
            if j == query_idx:
                continue
            if exclude_same_trajectory and self.trajectory_ids[j] == qtraj:
                continue
            if exclude_genome_duplicates and qgeno is not None:
                if np.array_equal(self.genome_traits[j], qgeno):
                    continue
            cand_idx.append(j)
            cand_dist.append(float(np.linalg.norm(self.embeddings[j] - q)))

        order = np.argsort(cand_dist, kind="stable")[:k]
        neighbors: List[Dict[str, Any]] = []
        for rank, o in enumerate(order):
            j = cand_idx[o]
            entry: Dict[str, Any] = {
                "rank": int(rank),
                "index": int(j),
                "trajectory_id": self.trajectory_ids[j],
                "seed": self.seeds[j],
                "lineage": self.lineages[j],
                "category": self.categories[j],
                "distance": cand_dist[o],
                "same_seed_as_query": bool(self.seeds[j] == self.seeds[query_idx]),
                "same_lineage_as_query": bool(
                    self.seeds[j] == self.seeds[query_idx]
                    and self.lineages[j] == self.lineages[query_idx]
                ),
            }
            if self.descriptors is not None:
                entry["descriptor_difference"] = np.abs(
                    self.descriptors[j] - self.descriptors[query_idx]
                ).tolist()
            if self.genome_traits is not None and qgeno is not None:
                entry["genome_identical"] = bool(
                    np.array_equal(self.genome_traits[j], qgeno)
                )
            if self.metadata and len(self.metadata) > j:
                entry["metadata"] = self.metadata[j]
            neighbors.append(entry)
        return neighbors


def retrieve_neighbors(
    embeddings: np.ndarray,
    query_idx: int,
    trajectory_ids: np.ndarray,
    seeds: np.ndarray,
    lineages: np.ndarray,
    categories: np.ndarray,
    k: int = 5,
    exclude_same_trajectory: bool = True,
    descriptors: Optional[np.ndarray] = None,
    genome_traits: Optional[np.ndarray] = None,
    exclude_genome_duplicates: bool = False,
    metadata: Optional[Sequence[Mapping[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """Functional wrapper around :class:`RetrievalCorpus`."""
    corpus = RetrievalCorpus(
        embeddings=embeddings,
        trajectory_ids=trajectory_ids,
        seeds=seeds,
        lineages=lineages,
        categories=categories,
        descriptors=descriptors,
        genome_traits=genome_traits,
        metadata=list(metadata) if metadata is not None else None,
    )
    return corpus.query(
        query_idx,
        k=k,
        exclude_same_trajectory=exclude_same_trajectory,
        exclude_genome_duplicates=exclude_genome_duplicates,
    )
