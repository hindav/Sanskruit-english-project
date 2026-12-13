"""Contrastive fine-tuning script for Sanskrit-English retrieval using SentenceTransformers v3."""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Literal

import matplotlib.pyplot as plt
import torch
from datasets import Dataset
from sentence_transformers import (
    SentenceTransformer,
    SentenceTransformerTrainer,
    SentenceTransformerTrainingArguments,
)
from sentence_transformers.evaluation import InformationRetrievalEvaluator
from sentence_transformers.losses import (
    MultipleNegativesRankingLoss,
    TripletDistanceMetric,
    TripletLoss,
)
from sentence_transformers.training_args import BatchSamplers

from src.config import ProjectConfig
from src.data_prep import read_jsonl
from src.text_utils import format_for_model

LossMode = Literal["mnrl_pairs", "mnrl_triplets", "triplet_cosine"]


def build_hf_train_dataset(
    records: List[Dict[str, str]],
    model_name: str,
    include_negative: bool,
) -> Dataset:
    """Format training records with model-specific prefixes into a Hugging Face Dataset."""
    anchors = [format_for_model(r["anchor"], "query", model_name) for r in records]
    positives = [format_for_model(r["positive"], "passage", model_name) for r in records]
    data: Dict[str, List[str]] = {"anchor": anchors, "positive": positives}

    if include_negative:
        data["negative"] = [
            format_for_model(r["negative"], "passage", model_name) for r in records
        ]
    return Dataset.from_dict(data)


def build_val_evaluator(
    eval_suite: Dict[str, Dict[str, Any]],
    model_name: str,
    task_name: str = "en_to_sa",
) -> InformationRetrievalEvaluator:
    """Construct a SentenceTransformers InformationRetrievalEvaluator for validation."""
    split_data = eval_suite[task_name]
    queries = {
        qid: format_for_model(text, "query", model_name)
        for qid, text in split_data["queries"].items()
    }
    corpus = {
        cid: format_for_model(text, "passage", model_name)
        for cid, text in split_data["corpus"].items()
    }
    relevant_docs = {qid: set(cids) for qid, cids in split_data["relevant_docs"].items()}

    return InformationRetrievalEvaluator(
        queries=queries,
        corpus=corpus,
        relevant_docs=relevant_docs,
        name=f"val_{task_name}",
        show_progress_bar=False,
    )


def plot_training_history(log_history: List[Dict], out_path: Path, title: str) -> None:
    """Plot training loss and validation nDCG@10 across steps/epochs."""
    train_steps, train_losses = [], []
    eval_epochs, eval_ndcg = [], []

    for entry in log_history:
        if "loss" in entry and "step" in entry:
            train_steps.append(entry["step"])
            train_losses.append(entry["loss"])
        ndcg_keys = [k for k in entry if k.endswith("cosine_ndcg@10")]
        if ndcg_keys and "epoch" in entry:
            eval_epochs.append(entry["epoch"])
            eval_ndcg.append(entry[ndcg_keys[0]])

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    if train_steps:
        axes[0].plot(train_steps, train_losses, marker="o", linewidth=1.8)
        axes[0].set_title(f"{title} — Training Loss")
        axes[0].set_xlabel("Step")
        axes[0].set_ylabel("Loss")
        axes[0].grid(alpha=0.35)

    if eval_epochs:
        axes[1].plot(eval_epochs, eval_ndcg, marker="s", color="#2a9d8f", linewidth=2.0)
        axes[1].set_title(f"{title} — Validation nDCG@10")
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("cosine nDCG@10")
        axes[1].grid(alpha=0.35)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def train_model(
    config: ProjectConfig,
    loss_mode: LossMode = "mnrl_pairs",
    run_name: str = "",
    epochs: int = 0,
    batch_size: int = 0,
    lr: float = 0.0,
) -> Path:
    """Fine-tune the multilingual embedding model and save the best checkpoint."""
    config.ensure_dirs()
    effective_name = run_name or f"m_e5_small_{loss_mode}"
    num_epochs = epochs or config.num_train_epochs
    bs = batch_size or config.train_batch_size
    learning_rate = lr or config.learning_rate

    use_triplets = loss_mode in ("mnrl_triplets", "triplet_cosine")
    data_file = "train_triplets.jsonl" if use_triplets else "train_pairs.jsonl"
    records = read_jsonl(config.data_dir / data_file)
    train_dataset = build_hf_train_dataset(
        records, config.multilingual_base_model, include_negative=use_triplets
    )

    with (config.data_dir / "eval_val.json").open("r", encoding="utf-8") as f:
        eval_val = json.load(f)
    val_evaluator = build_val_evaluator(
        eval_val, config.multilingual_base_model, task_name="en_to_sa"
    )

    model = SentenceTransformer(config.multilingual_base_model)
    model.max_seq_length = config.max_seq_length

    if loss_mode in ("mnrl_pairs", "mnrl_triplets"):
        train_loss = MultipleNegativesRankingLoss(model=model)
        batch_sampler = BatchSamplers.NO_DUPLICATES
    elif loss_mode == "triplet_cosine":
        train_loss = TripletLoss(
            model=model,
            distance_metric=TripletDistanceMetric.COSINE,
            triplet_margin=0.35,
        )
        batch_sampler = BatchSamplers.BATCH_SAMPLER
    else:
        raise ValueError(f"Unsupported loss_mode: {loss_mode}")

    ckpt_dir = config.models_dir / f"{effective_name}_ckpts"
    final_dir = config.models_dir / effective_name

    # Probe exact metric key from evaluator to avoid version-specific naming mismatches
    pre_eval = val_evaluator(model)
    ndcg_key = next(k for k in pre_eval if k.endswith("cosine_ndcg@10"))
    metric_for_best = f"eval_{ndcg_key}" if not ndcg_key.startswith("eval_") else ndcg_key

    use_fp16 = bool(config.fp16 and torch.cuda.is_available())
    training_args = SentenceTransformerTrainingArguments(
        output_dir=str(ckpt_dir),
        num_train_epochs=num_epochs,
        per_device_train_batch_size=bs,
        per_device_eval_batch_size=config.eval_batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        learning_rate=learning_rate,
        warmup_ratio=config.warmup_ratio,
        weight_decay=config.weight_decay,
        fp16=use_fp16,
        batch_sampler=batch_sampler,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model=metric_for_best,
        greater_is_better=True,
        logging_steps=10,
        seed=config.seed,
        report_to="none",
    )

    trainer = SentenceTransformerTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        loss=train_loss,
        evaluator=val_evaluator,
    )

    print(
        f"[Train] Starting '{effective_name}' | samples={len(train_dataset)} "
        f"| loss={loss_mode} | epochs={num_epochs} | bs={bs} | fp16={use_fp16}"
    )
    trainer.train()

    model.save_pretrained(str(final_dir))
    history_path = config.metrics_dir / f"train_history_{effective_name}.json"
    with history_path.open("w", encoding="utf-8") as f:
        json.dump(trainer.state.log_history, f, indent=2)

    plot_training_history(
        trainer.state.log_history,
        config.plots_dir / f"training_curve_{effective_name}.png",
        title=effective_name,
    )
    print(f"[Train] Saved best model to {final_dir}")
    return final_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fine-tune Sanskrit-English embedding model.")
    parser.add_argument(
        "--loss_mode",
        type=str,
        default="mnrl_pairs",
        choices=["mnrl_pairs", "mnrl_triplets", "triplet_cosine"],
    )
    parser.add_argument("--run_name", type=str, default="")
    parser.add_argument("--epochs", type=int, default=0)
    parser.add_argument("--batch_size", type=int, default=0)
    parser.add_argument("--lr", type=float, default=0.0)
    args = parser.parse_args()

    cfg = ProjectConfig()
    train_model(
        cfg,
        loss_mode=args.loss_mode,
        run_name=args.run_name,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
    )
