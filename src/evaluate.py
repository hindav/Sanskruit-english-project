"""Comprehensive evaluation: Recall@K, MRR, nDCG, embedding diagnostics, and failure analysis."""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.decomposition import PCA

from src.config import ProjectConfig
from src.data_prep import read_jsonl
from src.metrics import (
    compute_embedding_diagnostics,
    compute_retrieval_metrics,
    l2_normalize,
    rank_corpus_by_cosine,
)
from src.text_utils import format_for_model


def evaluate_model_on_suite(
    model: SentenceTransformer,
    model_label: str,
    model_family_hint: str,
    eval_suite: Dict[str, Dict[str, Any]],
    k_values: List[int],
    batch_size: int = 64,
) -> Tuple[Dict[str, Dict[str, float]], Dict[str, List[Dict[str, Any]]]]:
    """Evaluate one model across all retrieval tasks and collect per-query rankings."""
    task_metrics: Dict[str, Dict[str, float]] = {}
    per_query_details: Dict[str, List[Dict[str, Any]]] = {}

    for task_name, task_data in eval_suite.items():
        query_ids = list(task_data["queries"].keys())
        corpus_ids = list(task_data["corpus"].keys())
        relevant_docs = {qid: set(v) for qid, v in task_data["relevant_docs"].items()}

        q_texts = [
            format_for_model(task_data["queries"][qid], "query", model_family_hint)
            for qid in query_ids
        ]
        c_texts = [
            format_for_model(task_data["corpus"][cid], "passage", model_family_hint)
            for cid in corpus_ids
        ]

        q_embs = np.asarray(
            model.encode(q_texts, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=False)
        )
        c_embs = np.asarray(
            model.encode(c_texts, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=False)
        )

        ranked, sim_matrix = rank_corpus_by_cosine(
            q_embs, c_embs, query_ids, corpus_ids, top_k=max(k_values)
        )
        metrics = compute_retrieval_metrics(ranked, relevant_docs, k_values=k_values)

        # Compute embedding alignment & anisotropy using first relevant passage per query
        corpus_idx_map = {cid: idx for idx, cid in enumerate(corpus_ids)}
        aligned_c_embs = np.stack(
            [c_embs[corpus_idx_map[next(iter(relevant_docs[qid]))]] for qid in query_ids]
        )
        diag = compute_embedding_diagnostics(q_embs, aligned_c_embs)
        metrics.update(diag)
        task_metrics[task_name] = metrics

        # Record exact rank of gold document for before-vs-after & failure analysis
        details: List[Dict[str, Any]] = []
        for q_idx, qid in enumerate(query_ids):
            full_order = np.argsort(-sim_matrix[q_idx])
            gold_ids = relevant_docs[qid]
            gold_rank = None
            gold_sim = 0.0
            for rank_pos, c_idx in enumerate(full_order, start=1):
                cid = corpus_ids[int(c_idx)]
                if cid in gold_ids:
                    gold_rank = rank_pos
                    gold_sim = float(sim_matrix[q_idx, int(c_idx)])
                    break

            top1_cid = corpus_ids[int(full_order[0])]
            top1_sim = float(sim_matrix[q_idx, int(full_order[0])])
            details.append(
                {
                    "query_id": qid,
                    "query_text": task_data["queries"][qid],
                    "gold_verse_id": next(iter(gold_ids)),
                    "gold_rank": gold_rank,
                    "gold_sim": gold_sim,
                    "top1_verse_id": top1_cid,
                    "top1_sim": top1_sim,
                    "top1_text": task_data["corpus"][top1_cid],
                    "gold_text": task_data["corpus"][next(iter(gold_ids))],
                    "hit@1": gold_rank == 1,
                    "hit@5": gold_rank is not None and gold_rank <= 5,
                }
            )
        per_query_details[task_name] = details
        print(
            f"[{model_label} | {task_name}] "
            f"R@1={metrics['recall@1']:.3f} R@5={metrics['recall@5']:.3f} "
            f"MRR@10={metrics['mrr@10']:.3f} nDCG@10={metrics['ndcg@10']:.3f} "
            f"AlignGap={metrics['alignment_gap']:.3f}"
        )

    return task_metrics, per_query_details


def plot_model_comparison(all_metrics: Dict[str, Dict[str, Dict[str, float]]], out_path: Path) -> None:
    """Plot grouped bar chart comparing Recall@1, Recall@5, MRR@10, nDCG@10 across models."""
    tasks = ["en_to_sa", "sa_to_en", "mixed_to_bilingual"]
    models = list(all_metrics.keys())
    metric_keys = ["recall@1", "recall@5", "mrr@10", "ndcg@10"]

    fig, axes = plt.subplots(1, len(tasks), figsize=(15, 4.8), sharey=True)
    for ax, task in zip(axes, tasks):
        x = np.arange(len(metric_keys))
        width = 0.8 / max(1, len(models))
        for i, m_name in enumerate(models):
            vals = [all_metrics[m_name][task][mk] for mk in metric_keys]
            offset = (i - (len(models) - 1) / 2) * width
            ax.bar(x + offset, vals, width, label=m_name)
        ax.set_title(task)
        ax.set_xticks(x)
        ax.set_xticklabels(["R@1", "R@5", "MRR@10", "nDCG@10"])
        ax.set_ylim(0, 1.05)
        ax.grid(axis="y", linestyle="--", alpha=0.35)

    axes[0].set_ylabel("Score")
    axes[-1].legend(loc="upper right", fontsize=8)
    fig.suptitle("Cross-Lingual Sanskrit-English Retrieval Comparison (Held-Out Test Set)")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_cross_lingual_pca(
    base_model: SentenceTransformer,
    finetuned_model: SentenceTransformer,
    corpus_records: List[Dict[str, Any]],
    model_hint: str,
    out_path: Path,
    sample_n: int = 30,
) -> None:
    """Visualize 2D PCA alignment of Sanskrit vs English verse pairs before & after fine-tuning."""
    test_records = [r for r in corpus_records if r.get("split") == "test"][:sample_n]
    if len(test_records) < 5:
        test_records = corpus_records[:sample_n]

    en_texts = [format_for_model(r["english"], "query", model_hint) for r in test_records]
    sa_texts = [format_for_model(r["sanskrit"], "passage", model_hint) for r in test_records]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    panels = [
        ("Before Fine-Tuning (Zero-Shot)", base_model, axes[0]),
        ("After Fine-Tuning (Contrastive)", finetuned_model, axes[1]),
    ]

    for title, mdl, ax in panels:
        en_emb = l2_normalize(np.asarray(mdl.encode(en_texts, normalize_embeddings=True, show_progress_bar=False)))
        sa_emb = l2_normalize(np.asarray(mdl.encode(sa_texts, normalize_embeddings=True, show_progress_bar=False)))
        combined = np.vstack([en_emb, sa_emb])
        coords = PCA(n_components=2, random_state=42).fit_transform(combined)
        n = len(test_records)
        en_2d, sa_2d = coords[:n], coords[n:]

        for i in range(n):
            ax.plot(
                [en_2d[i, 0], sa_2d[i, 0]],
                [en_2d[i, 1], sa_2d[i, 1]],
                color="gray",
                alpha=0.35,
                linewidth=0.9,
            )
        ax.scatter(en_2d[:, 0], en_2d[:, 1], label="English Query", c="#1d3557", s=38)
        ax.scatter(sa_2d[:, 0], sa_2d[:, 1], label="Sanskrit Verse", c="#e76f51", marker="^", s=42)
        ax.set_title(title)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)

    fig.suptitle("Cross-Lingual Embedding Alignment (Lines Connect Gold English-Sanskrit Pairs)")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def categorize_failure(query_text: str, gold_text: str, top1_text: str) -> str:
    """Heuristically classify retrieval errors for structured failure analysis."""
    q_words = set(query_text.lower().split())
    if len(q_words) <= 6 and query_text.isascii():
        return "Short ASCII/Transliteration Ambiguity"
    overlap_top1 = len(q_words & set(top1_text.lower().split()))
    overlap_gold = len(q_words & set(gold_text.lower().split()))
    if overlap_top1 > overlap_gold:
        return "Lexical Distractor / Shared Philosophical Terms"
    if len(query_text) > 180:
        return "Long Multi-Clause Verse Compression"
    return "Cross-Lingual Semantic / Compound Sandhi Gap"


def generate_before_after_failure_report(
    base_details: Dict[str, List[Dict[str, Any]]],
    ft_details: Dict[str, List[Dict[str, Any]]],
    out_path: Path,
) -> Dict[str, Any]:
    """Compare per-query rank shifts and export top improved & failed examples."""
    report: Dict[str, Any] = {"tasks": {}}

    for task_name in ft_details:
        base_by_q = {d["query_id"]: d for d in base_details[task_name]}
        improved, regressions, persistent_failures = [], [], []

        for ft_item in ft_details[task_name]:
            qid = ft_item["query_id"]
            b_item = base_by_q[qid]
            b_rank = b_item["gold_rank"] or 999
            f_rank = ft_item["gold_rank"] or 999
            delta = b_rank - f_rank

            entry = {
                "query_id": qid,
                "query_text": ft_item["query_text"][:160],
                "gold_verse_id": ft_item["gold_verse_id"],
                "baseline_rank": b_rank,
                "finetuned_rank": f_rank,
                "rank_improvement": delta,
                "predicted_top1_verse_id": ft_item["top1_verse_id"],
                "failure_category": (
                    "Resolved"
                    if f_rank == 1
                    else categorize_failure(
                        ft_item["query_text"], ft_item["gold_text"], ft_item["top1_text"]
                    )
                ),
            }
            if delta > 0 and f_rank <= 5:
                improved.append(entry)
            elif delta < 0:
                regressions.append(entry)
            if f_rank > 1:
                persistent_failures.append(entry)

        improved.sort(key=lambda x: x["rank_improvement"], reverse=True)
        persistent_failures.sort(key=lambda x: x["finetuned_rank"], reverse=True)
        report["tasks"][task_name] = {
            "num_queries": len(ft_details[task_name]),
            "num_improved_rank": sum(
                1
                for ft_item in ft_details[task_name]
                if (base_by_q[ft_item["query_id"]]["gold_rank"] or 999)
                > (ft_item["gold_rank"] or 999)
            ),
            "top_improved_examples": improved[:5],
            "worst_failure_cases": persistent_failures[:5],
            "regressions_count": len(regressions),
        }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    return report


def run_full_evaluation(
    config: ProjectConfig,
    finetuned_checkpoints: Dict[str, Path],
) -> Dict[str, Any]:
    """Benchmark baselines and fine-tuned models on held-out test set."""
    config.ensure_dirs()
    with (config.data_dir / "eval_test.json").open("r", encoding="utf-8") as f:
        eval_test = json.load(f)
    corpus_records = read_jsonl(config.data_dir / "corpus.jsonl")

    all_metrics: Dict[str, Dict[str, Dict[str, float]]] = {}
    all_details: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}

    # 1. English-only baseline
    bge_model = SentenceTransformer(config.english_baseline_model)
    all_metrics["bge-small-en (Zero-Shot)"], all_details["bge-small-en (Zero-Shot)"] = (
        evaluate_model_on_suite(
            bge_model,
            "bge-small-en",
            config.english_baseline_model,
            eval_test,
            config.eval_k_values,
            config.eval_batch_size,
        )
    )

    # 2. Multilingual zero-shot baseline
    e5_base = SentenceTransformer(config.multilingual_base_model)
    e5_base.max_seq_length = config.max_seq_length
    all_metrics["mE5-small (Zero-Shot)"], all_details["mE5-small (Zero-Shot)"] = (
        evaluate_model_on_suite(
            e5_base,
            "mE5-small-zeroshot",
            config.multilingual_base_model,
            eval_test,
            config.eval_k_values,
            config.eval_batch_size,
        )
    )

    # 3. Fine-tuned checkpoints
    last_ft_model = None
    last_ft_label = None
    for label, ckpt_path in finetuned_checkpoints.items():
        ft_model = SentenceTransformer(str(ckpt_path))
        ft_model.max_seq_length = config.max_seq_length
        all_metrics[label], all_details[label] = evaluate_model_on_suite(
            ft_model,
            label,
            config.multilingual_base_model,
            eval_test,
            config.eval_k_values,
            config.eval_batch_size,
        )
        last_ft_model = ft_model
        last_ft_label = label

    with (config.metrics_dir / "test_evaluation_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(all_metrics, f, indent=2)

    # Flat CSV summary table for quick inspection
    rows = []
    for model_label, tasks in all_metrics.items():
        for task_name, m in tasks.items():
            rows.append({"model": model_label, "task": task_name, **m})
    pd.DataFrame(rows).to_csv(config.metrics_dir / "test_metrics_summary.csv", index=False)

    plot_model_comparison(all_metrics, config.plots_dir / "retrieval_comparison.png")

    if last_ft_model is not None and last_ft_label is not None:
        plot_cross_lingual_pca(
            e5_base,
            last_ft_model,
            corpus_records,
            config.multilingual_base_model,
            config.plots_dir / "cross_lingual_pca.png",
        )
        generate_before_after_failure_report(
            all_details["mE5-small (Zero-Shot)"],
            all_details[last_ft_label],
            config.metrics_dir / "failure_analysis.json",
        )

    print("Evaluation complete! Metrics & plots saved to outputs/.")
    return all_metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate baselines and fine-tuned models.")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["m_e5_small_mnrl_pairs"],
        help="Subdirectory names inside outputs/models/ to evaluate.",
    )
    args = parser.parse_args()
    cfg = ProjectConfig()
    ckpts = {name: cfg.models_dir / name for name in args.models if (cfg.models_dir / name).exists()}
    run_full_evaluation(cfg, ckpts)
