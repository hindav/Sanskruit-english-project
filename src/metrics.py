"""Standalone retrieval metrics and embedding space diagnostics."""

import math
from typing import Dict, Iterable, List, Sequence, Set, Tuple

import numpy as np


def compute_retrieval_metrics(
    ranked_doc_ids_per_query: Dict[str, List[str]],
    relevant_docs: Dict[str, Set[str]],
    k_values: Sequence[int] = (1, 5, 10),
) -> Dict[str, float]:
    """Compute Recall@K, MRR@max_k, and nDCG@max_k over ranked retrieval outputs."""
    if not ranked_doc_ids_per_query:
        raise ValueError("ranked_doc_ids_per_query must not be empty.")

    max_k = max(k_values)
    recalls: Dict[int, List[float]] = {k: [] for k in k_values}
    mrr_scores: List[float] = []
    ndcg_scores: List[float] = []

    for qid, ranked_ids in ranked_doc_ids_per_query.items():
        rel_set = relevant_docs.get(qid, set())
        if not rel_set:
            continue

        top_max = ranked_ids[:max_k]

        # Recall@K: fraction of relevant docs retrieved in top-K (binary hit for single-rel)
        for k in k_values:
            hits = sum(1 for doc_id in ranked_ids[:k] if doc_id in rel_set)
            recalls[k].append(hits / len(rel_set))

        # MRR@max_k
        rr = 0.0
        for rank_idx, doc_id in enumerate(top_max, start=1):
            if doc_id in rel_set:
                rr = 1.0 / rank_idx
                break
        mrr_scores.append(rr)

        # nDCG@max_k (binary relevance)
        dcg = sum(
            1.0 / math.log2(rank_idx + 1)
            for rank_idx, doc_id in enumerate(top_max, start=1)
            if doc_id in rel_set
        )
        ideal_hits = min(len(rel_set), max_k)
        idcg = sum(1.0 / math.log2(rank_idx + 1) for rank_idx in range(1, ideal_hits + 1))
        ndcg_scores.append(dcg / idcg if idcg > 0 else 0.0)

    metrics: Dict[str, float] = {}
    for k in k_values:
        metrics[f"recall@{k}"] = float(np.mean(recalls[k])) if recalls[k] else 0.0
    metrics[f"mrr@{max_k}"] = float(np.mean(mrr_scores)) if mrr_scores else 0.0
    metrics[f"ndcg@{max_k}"] = float(np.mean(ndcg_scores)) if ndcg_scores else 0.0
    return metrics


def rank_corpus_by_cosine(
    query_embeddings: np.ndarray,
    corpus_embeddings: np.ndarray,
    query_ids: Sequence[str],
    corpus_ids: Sequence[str],
    top_k: int = 10,
) -> Tuple[Dict[str, List[str]], np.ndarray]:
    """Rank corpus documents for each query using cosine similarity."""
    q_norm = l2_normalize(query_embeddings)
    c_norm = l2_normalize(corpus_embeddings)
    sim_matrix = q_norm @ c_norm.T

    ranked: Dict[str, List[str]] = {}
    actual_k = min(top_k, len(corpus_ids))
    for i, qid in enumerate(query_ids):
        top_indices = np.argsort(-sim_matrix[i])[:actual_k]
        ranked[qid] = [corpus_ids[idx] for idx in top_indices]
    return ranked, sim_matrix


def l2_normalize(embeddings: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """L2-normalize embedding vectors row-wise."""
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    return embeddings / np.maximum(norms, eps)


def compute_embedding_diagnostics(
    query_embeddings: np.ndarray,
    pos_embeddings: np.ndarray,
) -> Dict[str, float]:
    """Measure L2 norm consistency, positive alignment, and off-diagonal anisotropy.

    - positive_cosine_mean: average similarity of aligned (query, positive) pairs.
    - negative_cosine_mean: average similarity across all non-matching pairs in batch.
    - alignment_gap: positive_cosine_mean - negative_cosine_mean (higher = better separation).
    """
    raw_norms = np.linalg.norm(query_embeddings, axis=1)
    q_norm = l2_normalize(query_embeddings)
    p_norm = l2_normalize(pos_embeddings)

    sim_matrix = q_norm @ p_norm.T
    pos_sims = np.diag(sim_matrix)

    n = sim_matrix.shape[0]
    if n > 1:
        off_diag_mask = ~np.eye(n, dtype=bool)
        neg_sims = sim_matrix[off_diag_mask]
        neg_mean = float(np.mean(neg_sims))
        neg_std = float(np.std(neg_sims))
    else:
        neg_mean = 0.0
        neg_std = 0.0

    pos_mean = float(np.mean(pos_sims))
    return {
        "raw_norm_mean": float(np.mean(raw_norms)),
        "raw_norm_std": float(np.std(raw_norms)),
        "positive_cosine_mean": pos_mean,
        "positive_cosine_std": float(np.std(pos_sims)),
        "negative_cosine_mean": neg_mean,
        "negative_cosine_std": neg_std,
        "alignment_gap": pos_mean - neg_mean,
    }


def reciprocal_rank_fusion(
    dense_ranked: Sequence[str],
    sparse_ranked: Sequence[str],
    k_rrf: int = 60,
    top_n: int = 5,
) -> List[Tuple[str, float]]:
    """Fuse dense and sparse rankings using Reciprocal Rank Fusion (RRF)."""
    scores: Dict[str, float] = {}
    for rank, doc_id in enumerate(dense_ranked, start=1):
        scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k_rrf + rank)
    for rank, doc_id in enumerate(sparse_ranked, start=1):
        scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k_rrf + rank)
    sorted_items = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return sorted_items[:top_n]
