"""Unit tests for text normalization, stratified splitting, metrics, and hard negatives."""

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

# Ensure project root is importable when running unittest directly
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data_prep import (  # noqa: E402
    build_eval_suite,
    build_training_pairs,
    normalize_verse_dataframe,
    stratified_verse_split,
)
try:
    from src.hard_negatives import mine_bm25_hard_negatives  # noqa: E402
    HAS_RANK_BM25 = True
except ImportError:
    mine_bm25_hard_negatives = None
    HAS_RANK_BM25 = False
from src.metrics import (  # noqa: E402
    compute_embedding_diagnostics,
    compute_retrieval_metrics,
    l2_normalize,
    rank_corpus_by_cosine,
    reciprocal_rank_fusion,
)
from src.text_utils import (  # noqa: E402
    clean_sanskrit_verse,
    devanagari_to_iast,
    format_for_model,
    iast_to_ascii,
    normalize_unicode,
)


class TestTextUtils(unittest.TestCase):
    def test_unicode_nfc_and_clean_verse(self):
        raw = "कर्मण्येवाधिकारस्ते मा फलेषु कदाचन || 2.47 ||"
        cleaned = clean_sanskrit_verse(raw)
        self.assertEqual(cleaned, "कर्मण्येवाधिकारस्ते मा फलेषु कदाचन")
        self.assertEqual(normalize_unicode(cleaned), cleaned)

    def test_devanagari_to_iast_and_ascii(self):
        sa = "धर्मक्षेत्रे कुरुक्षेत्रे"
        iast = devanagari_to_iast(sa)
        self.assertIn("dharmak", iast)
        ascii_form = iast_to_ascii(iast)
        self.assertTrue(ascii_form.isascii())
        self.assertIn("dharmakshetre", ascii_form)

    def test_e5_prefix_formatting(self):
        q = format_for_model("what is karma?", "query", "intfloat/multilingual-e5-small")
        p = format_for_model("कर्म", "passage", "intfloat/multilingual-e5-small")
        bge = format_for_model("what is karma?", "query", "BAAI/bge-small-en-v1.5")
        self.assertEqual(q, "query: what is karma?")
        self.assertEqual(p, "passage: कर्म")
        self.assertEqual(bge, "what is karma?")


class TestDataPrepAndLeakage(unittest.TestCase):
    def _sample_raw_df(self) -> pd.DataFrame:
        rows = []
        for ch in [1, 2]:
            for vs in range(1, 11):
                rows.append(
                    {
                        "chapter": ch,
                        "verse": vs,
                        "sanskrit": f"धर्म क्षेत्रे श्लोक {ch} {vs} || {ch}.{vs} ||",
                        "english": f"Translation text for chapter {ch} verse {vs} about duty and yoga.",
                    }
                )
        return pd.DataFrame(rows)

    def test_stratified_split_zero_overlap(self):
        df = normalize_verse_dataframe(self._sample_raw_df())
        train_ids, val_ids, test_ids = stratified_verse_split(df, seed=42)
        self.assertEqual(len(train_ids & val_ids), 0)
        self.assertEqual(len(train_ids & test_ids), 0)
        self.assertEqual(len(val_ids & test_ids), 0)
        self.assertEqual(len(train_ids | val_ids | test_ids), len(df))

        qa_df = pd.DataFrame(
            [
                {"verse_id": "1.1", "question": "What does 1.1 teach?", "answer": "Duty"},
                {"verse_id": "2.10", "question": "What does 2.10 teach?", "answer": "Yoga"},
            ]
        )
        pairs = build_training_pairs(df, qa_df, train_ids)
        pair_vids = {p["verse_id"] for p in pairs}
        self.assertTrue(pair_vids.issubset(train_ids))
        self.assertEqual(len(pair_vids & test_ids), 0)

        suite = build_eval_suite(df, qa_df, test_ids)
        self.assertEqual(len(suite["en_to_sa"]["corpus"]), len(df))
        self.assertEqual(len(suite["sa_to_en"]["queries"]), len(test_ids))


class TestMetricsAndHardNegatives(unittest.TestCase):
    def test_retrieval_metrics_exact(self):
        ranked = {
            "q1": ["d1", "d2", "d3"],  # rank 1
            "q2": ["d3", "d1", "d2"],  # rank 2
        }
        relevant = {"q1": {"d1"}, "q2": {"d1"}}
        m = compute_retrieval_metrics(ranked, relevant, k_values=(1, 5, 10))
        self.assertAlmostEqual(m["recall@1"], 0.5)
        self.assertAlmostEqual(m["recall@5"], 1.0)
        self.assertAlmostEqual(m["mrr@10"], (1.0 + 0.5) / 2.0)
        expected_ndcg = (1.0 + 1.0 / np.log2(3)) / 2.0
        self.assertAlmostEqual(m["ndcg@10"], expected_ndcg, places=5)

    def test_rank_and_diagnostics(self):
        q = np.array([[1.0, 0.0], [0.0, 1.0]])
        c = np.array([[2.0, 0.0], [0.0, 3.0]])
        ranked, _ = rank_corpus_by_cosine(q, c, ["q1", "q2"], ["c1", "c2"], top_k=2)
        self.assertEqual(ranked["q1"][0], "c1")
        self.assertEqual(ranked["q2"][0], "c2")
        diag = compute_embedding_diagnostics(l2_normalize(q), l2_normalize(c))
        self.assertAlmostEqual(diag["positive_cosine_mean"], 1.0)
        self.assertAlmostEqual(diag["negative_cosine_mean"], 0.0)
        self.assertAlmostEqual(diag["alignment_gap"], 1.0)

    def test_rrf_fusion(self):
        fused = reciprocal_rank_fusion(["d1", "d2", "d3"], ["d2", "d3", "d1"], top_n=2)
        self.assertEqual(fused[0][0], "d2")

    @unittest.skipUnless(HAS_RANK_BM25, "rank_bm25 is installed in Colab environment")
    def test_bm25_mining(self):
        train_verses = [
            {
                "verse_id": "2.47",
                "sanskrit": "कर्मण्येवाधिकारस्ते",
                "english": "You have a right to action alone",
                "bilingual_passage": "2.47 action duty karma",
            },
            {
                "verse_id": "2.48",
                "sanskrit": "योगस्थः कुरु कर्माणि",
                "english": "Perform action steadfast in yoga",
                "bilingual_passage": "2.48 yoga action karma",
            },
            {
                "verse_id": "1.1",
                "sanskrit": "धर्मक्षेत्रे कुरुक्षेत्रे",
                "english": "On the sacred field of Kurukshetra",
                "bilingual_passage": "1.1 kurukshetra battlefield",
            },
        ]
        pairs = [
            {
                "verse_id": "2.47",
                "task": "en_to_sa",
                "anchor": "right to action alone",
                "positive": "कर्मण्येवाधिकारस्ते",
            }
        ]
        triplets = mine_bm25_hard_negatives(pairs, train_verses, top_k=1)
        self.assertEqual(len(triplets), 1)
        self.assertNotEqual(triplets[0]["negative"], triplets[0]["positive"])


if __name__ == "__main__":
    unittest.main()
