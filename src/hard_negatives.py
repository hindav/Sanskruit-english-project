"""Hard negative mining (BM25 lexical + base-model semantic with false-negative filtering)."""

import argparse
import json
import re
from typing import Dict, List, Optional

import numpy as np
from rank_bm25 import BM25Okapi

from src.config import ProjectConfig
from src.data_prep import read_jsonl, write_jsonl
from src.metrics import l2_normalize
from src.text_utils import format_for_model


def _tokenize_for_bm25(text: str) -> List[str]:
    """Tokenize multilingual text into lowercase words plus character 4-grams for Sanskrit."""
    clean = re.sub(r"[^\w\s]", " ", text.lower())
    words = clean.split()
    char_ngrams: List[str] = []
    for w in words:
        if len(w) >= 4:
            char_ngrams.extend(w[i : i + 4] for i in range(len(w) - 3))
    return words + char_ngrams


def _pick_target_text(verse_record: Dict, task: str) -> str:
    """Select the appropriate passage field matching the pair task."""
    if task.endswith("_to_sa"):
        return verse_record["sanskrit"]
    if task.endswith("_to_en"):
        return verse_record["english"]
    return verse_record["bilingual_passage"]


def mine_bm25_hard_negatives(
    train_pairs: List[Dict[str, str]],
    train_verses: List[Dict],
    top_k: int = 1,
) -> List[Dict[str, str]]:
    """Mine lexical BM25 hard negatives strictly within the training split."""
    # Build separate BM25 indices per target text view for fair lexical matching
    views = ["sanskrit", "english", "bilingual_passage"]
    bm25_indices: Dict[str, BM25Okapi] = {}
    corpus_by_view: Dict[str, List[Dict]] = {}

    for view in views:
        docs = [_tokenize_for_bm25(v[view]) for v in train_verses]
        bm25_indices[view] = BM25Okapi(docs)
        corpus_by_view[view] = train_verses

    triplets: List[Dict[str, str]] = []
    for pair in train_pairs:
        task = pair["task"]
        view = (
            "sanskrit"
            if task.endswith("_to_sa")
            else ("english" if task.endswith("_to_en") else "bilingual_passage")
        )
        bm25 = bm25_indices[view]
        candidates = corpus_by_view[view]

        q_tokens = _tokenize_for_bm25(pair["anchor"])
        scores = bm25.get_scores(q_tokens)
        ranked_idx = np.argsort(-scores)

        added = 0
        for idx in ranked_idx:
            cand = candidates[int(idx)]
            if cand["verse_id"] == pair["verse_id"]:
                continue
            neg_text = _pick_target_text(cand, task)
            if neg_text == pair["positive"]:
                continue
            triplets.append(
                {
                    "verse_id": pair["verse_id"],
                    "task": task,
                    "anchor": pair["anchor"],
                    "positive": pair["positive"],
                    "negative": neg_text,
                    "neg_source": "bm25_lexical",
                }
            )
            added += 1
            if added >= top_k:
                break
    return triplets


def mine_semantic_hard_negatives(
    train_pairs: List[Dict[str, str]],
    train_verses: List[Dict],
    model_name: str,
    sim_margin: float = 0.05,
    top_k: int = 1,
    batch_size: int = 64,
) -> List[Dict[str, str]]:
    """Mine semantic hard negatives using the base encoder with false-negative filtering.

    Candidates whose cosine similarity exceeds (positive_sim - sim_margin) are
    skipped to reduce false negatives (e.g. near-duplicate verses across chapters).
    """
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name)
    verse_id_to_idx = {v["verse_id"]: i for i, v in enumerate(train_verses)}

    # Pre-encode all three passage views once
    view_embeddings: Dict[str, np.ndarray] = {}
    for view in ["sanskrit", "english", "bilingual_passage"]:
        passages = [format_for_model(v[view], "passage", model_name) for v in train_verses]
        emb = model.encode(
            passages,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        view_embeddings[view] = l2_normalize(np.asarray(emb))

    anchors = [format_for_model(p["anchor"], "query", model_name) for p in train_pairs]
    anchor_embs = l2_normalize(
        np.asarray(
            model.encode(
                anchors,
                batch_size=batch_size,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
        )
    )

    triplets: List[Dict[str, str]] = []
    skipped_false_neg = 0

    for i, pair in enumerate(train_pairs):
        task = pair["task"]
        view = (
            "sanskrit"
            if task.endswith("_to_sa")
            else ("english" if task.endswith("_to_en") else "bilingual_passage")
        )
        cand_embs = view_embeddings[view]
        sims = anchor_embs[i] @ cand_embs.T

        true_idx = verse_id_to_idx.get(pair["verse_id"])
        pos_sim = float(sims[true_idx]) if true_idx is not None else 1.0
        upper_bound = pos_sim - sim_margin

        ranked_idx = np.argsort(-sims)
        added = 0
        fallback_cand: Optional[Dict] = None

        for idx in ranked_idx:
            cand = train_verses[int(idx)]
            if cand["verse_id"] == pair["verse_id"]:
                continue
            cand_sim = float(sims[int(idx)])
            if cand_sim >= upper_bound:
                skipped_false_neg += 1
                if fallback_cand is None:
                    fallback_cand = cand
                continue

            triplets.append(
                {
                    "verse_id": pair["verse_id"],
                    "task": task,
                    "anchor": pair["anchor"],
                    "positive": pair["positive"],
                    "negative": _pick_target_text(cand, task),
                    "neg_source": "semantic_hard",
                }
            )
            added += 1
            if added >= top_k:
                break

        # Fallback if all top candidates exceeded threshold (rare)
        if added == 0 and fallback_cand is not None:
            triplets.append(
                {
                    "verse_id": pair["verse_id"],
                    "task": task,
                    "anchor": pair["anchor"],
                    "positive": pair["positive"],
                    "negative": _pick_target_text(fallback_cand, task),
                    "neg_source": "semantic_fallback",
                }
            )

    print(
        f"[HardNegatives] Mined {len(triplets)} semantic triplets "
        f"(filtered {skipped_false_neg} potential false negatives with margin={sim_margin})."
    )
    return triplets


def run_hard_negative_mining(
    config: ProjectConfig,
    include_semantic: bool = True,
) -> Dict[str, int]:
    """Build combined BM25 + semantic hard-negative triplets for training."""
    config.ensure_dirs()
    corpus = read_jsonl(config.data_dir / "corpus.jsonl")
    train_verses = [r for r in corpus if r.get("split") == "train"]
    train_pairs = read_jsonl(config.data_dir / "train_pairs.jsonl")

    bm25_triplets = mine_bm25_hard_negatives(train_pairs, train_verses, top_k=1)
    all_triplets = list(bm25_triplets)

    sem_count = 0
    if include_semantic:
        sem_triplets = mine_semantic_hard_negatives(
            train_pairs,
            train_verses,
            model_name=config.multilingual_base_model,
            sim_margin=config.false_negative_sim_margin,
            top_k=1,
            batch_size=config.eval_batch_size,
        )
        sem_count = len(sem_triplets)
        all_triplets.extend(sem_triplets)

    rng = np.random.default_rng(config.seed)
    indices = rng.permutation(len(all_triplets))
    shuffled = [all_triplets[int(i)] for i in indices]

    out_path = config.data_dir / "train_triplets.jsonl"
    write_jsonl(shuffled, out_path)

    stats = {
        "bm25_triplets": len(bm25_triplets),
        "semantic_triplets": sem_count,
        "total_triplets": len(shuffled),
    }
    print("Hard negative mining complete:", json.dumps(stats, indent=2))
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Mine hard negatives for triplet/MNRL training.")
    parser.add_argument("--no-semantic", action="store_true", help="Skip semantic mining (CPU-only quick test).")
    args = parser.parse_args()
    cfg = ProjectConfig()
    run_hard_negative_mining(cfg, include_semantic=not args.no_semantic)
