"""Mini RAG & Hybrid Semantic Search demo using FAISS + BM25 Reciprocal Rank Fusion."""

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from src.config import ProjectConfig
from src.data_prep import read_jsonl
from src.metrics import l2_normalize, reciprocal_rank_fusion
from src.text_utils import format_for_model


class SanskritEnglishRetriever:
    """FAISS + optional BM25 hybrid retriever over bilingual Bhagavad Gita verses."""

    def __init__(
        self,
        model_path_or_name: str,
        corpus_records: List[Dict[str, Any]],
        model_family_hint: str = "intfloat/multilingual-e5-small",
        batch_size: int = 64,
    ) -> None:
        self.model = SentenceTransformer(model_path_or_name)
        self.model_family_hint = model_family_hint
        self.corpus_records = corpus_records
        self.verse_ids = [r["verse_id"] for r in corpus_records]
        self.id_to_record = {r["verse_id"]: r for r in corpus_records}

        passages = [
            format_for_model(r["bilingual_passage"], "passage", self.model_family_hint)
            for r in corpus_records
        ]
        embeddings = self.model.encode(
            passages,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        self.doc_embeddings = l2_normalize(np.asarray(embeddings, dtype=np.float32))

        dim = self.doc_embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(self.doc_embeddings)

        # Lexical BM25 index over bilingual text for optional hybrid fusion
        tokenized_docs = [self._tokenize(r["bilingual_passage"]) for r in corpus_records]
        self.bm25 = BM25Okapi(tokenized_docs)

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        return re.sub(r"[^\w\s]", " ", text.lower()).split()

    def search(
        self,
        query: str,
        top_k: int = 3,
        hybrid: bool = False,
    ) -> List[Dict[str, Any]]:
        """Retrieve top-k verses using pure dense FAISS search or Dense+BM25 RRF."""
        formatted_q = format_for_model(query, "query", self.model_family_hint)
        q_emb = self.model.encode([formatted_q], normalize_embeddings=True, show_progress_bar=False)
        q_vec = l2_normalize(np.asarray(q_emb, dtype=np.float32))

        search_k = min(len(self.corpus_records), max(top_k * 4, 20)) if hybrid else top_k
        scores, indices = self.index.search(q_vec, search_k)

        dense_hits = [
            (self.verse_ids[int(idx)], float(score))
            for score, idx in zip(scores[0], indices[0])
            if idx >= 0
        ]

        if not hybrid:
            results = []
            for vid, score in dense_hits[:top_k]:
                rec = dict(self.id_to_record[vid])
                rec["score"] = score
                rec["retrieval_mode"] = "dense_cosine"
                results.append(rec)
            return results

        bm25_scores = self.bm25.get_scores(self._tokenize(query))
        bm25_top_idx = np.argsort(-bm25_scores)[:search_k]
        sparse_ids = [self.verse_ids[int(idx)] for idx in bm25_top_idx]
        dense_ids = [vid for vid, _ in dense_hits]
        dense_score_map = dict(dense_hits)

        fused = reciprocal_rank_fusion(dense_ids, sparse_ids, k_rrf=60, top_n=top_k)
        results = []
        for vid, rrf_score in fused:
            rec = dict(self.id_to_record[vid])
            rec["score"] = dense_score_map.get(vid, 0.0)
            rec["rrf_score"] = rrf_score
            rec["retrieval_mode"] = "hybrid_rrf"
            results.append(rec)
        return results


def synthesize_grounded_answer(
    query: str,
    retrieved: List[Dict[str, Any]],
    generator_pipeline: Optional[Any] = None,
) -> str:
    """Produce a grounded answer with verse citations from retrieved Sanskrit-English chunks."""
    if not retrieved:
        return "No relevant verses were found in the index."

    context_blocks = [
        f"Verse {r['verse_id']} | Sanskrit: {r['sanskrit']} | Meaning: {r['english']}"
        for r in retrieved
    ]
    if generator_pipeline is not None:
        prompt = (
            "Answer the question concisely using ONLY the retrieved Bhagavad Gita verses below. "
            "Cite chapter.verse numbers explicitly.\n\n"
            + "\n".join(context_blocks)
            + f"\n\nQuestion: {query}\nAnswer:"
        )
        out = generator_pipeline(prompt, max_new_tokens=160, do_sample=False)
        return out[0]["generated_text"].strip()

    # Extractive/template synthesis when running lightweight retrieval-only mode
    lead = retrieved[0]
    supporting = ", ".join(r["verse_id"] for r in retrieved[1:])
    answer = (
        f"Based on Bhagavad Gita {lead['verse_id']} (cosine={lead['score']:.3f}): "
        f"{lead['english']}\n"
        f"Original Sanskrit: {lead['sanskrit']}\n"
        f"IAST: {lead['iast']}"
    )
    if supporting:
        answer += f"\nRelated supporting verses: {supporting}"
    return answer


def run_demo_queries(
    config: ProjectConfig,
    model_path: str,
    queries: Optional[List[str]] = None,
    hybrid: bool = False,
) -> List[Dict[str, Any]]:
    """Run sample multilingual queries (English, Devanagari, ASCII Roman) and save outputs."""
    config.ensure_dirs()
    corpus = read_jsonl(config.data_dir / "corpus.jsonl")
    retriever = SanskritEnglishRetriever(
        model_path_or_name=model_path,
        corpus_records=corpus,
        model_family_hint=config.multilingual_base_model,
    )

    sample_queries = queries or [
        "What does this verse say about performing duty without attachment to karma or results?",
        "कर्मण्येवाधिकारस्ते मा फलेषु कदाचन",
        "karmanye vadhikaraste ma phaleshu kadachana",
        "How can a restless mind be controlled through practice and detachment?",
        "Whenever dharma declines and adharma rises, what happens?",
    ]

    outputs = []
    for q in sample_queries:
        hits = retriever.search(q, top_k=3, hybrid=hybrid)
        ans = synthesize_grounded_answer(q, hits)
        outputs.append(
            {
                "query": q,
                "top_hits": [
                    {
                        "verse_id": h["verse_id"],
                        "score": round(h["score"], 4),
                        "sanskrit": h["sanskrit"],
                        "english": h["english"],
                    }
                    for h in hits
                ],
                "grounded_answer": ans,
            }
        )

    out_path = config.output_dir / "rag_demo_outputs.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(outputs, f, ensure_ascii=False, indent=2)
    print(f"RAG demo outputs saved to {out_path}")
    return outputs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run mini RAG semantic search demo.")
    parser.add_argument(
        "--model_path",
        type=str,
        default="outputs/models/m_e5_small_mnrl_triplets",
    )
    parser.add_argument("--hybrid", action="store_true")
    args = parser.parse_args()

    cfg = ProjectConfig()
    target_model = (
        args.model_path
        if Path(args.model_path).exists()
        else cfg.multilingual_base_model
    )
    run_demo_queries(cfg, target_model, hybrid=args.hybrid)
