"""Tokenizer fertility, UNK rate, and Devanagari/IAST/English segmentation analysis."""

import argparse
import json
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
from transformers import AutoTokenizer

from src.config import ProjectConfig
from src.data_prep import read_jsonl


def analyze_tokenizer_on_texts(
    tokenizer,
    texts: List[str],
    unk_token_id: int,
) -> Dict[str, float]:
    """Compute average tokens, fertility (tokens/word), chars/token, and UNK rate."""
    token_counts: List[int] = []
    fertilities: List[float] = []
    chars_per_tok: List[float] = []
    unk_count = 0
    total_tokens = 0

    for text in texts:
        if not text:
            continue
        ids = tokenizer.encode(text, add_special_tokens=False)
        n_toks = len(ids)
        n_words = max(1, len(text.split()))
        n_chars = len(text)

        token_counts.append(n_toks)
        fertilities.append(n_toks / n_words)
        chars_per_tok.append(n_chars / max(1, n_toks))
        total_tokens += n_toks
        if unk_token_id is not None:
            unk_count += sum(1 for tid in ids if tid == unk_token_id)

    return {
        "mean_tokens": float(np.mean(token_counts)) if token_counts else 0.0,
        "fertility_tokens_per_word": float(np.mean(fertilities)) if fertilities else 0.0,
        "chars_per_token": float(np.mean(chars_per_tok)) if chars_per_tok else 0.0,
        "unk_rate_pct": (100.0 * unk_count / max(1, total_tokens)),
    }


def inspect_compound_examples(
    tokenizers: Dict[str, object],
    examples: Dict[str, str],
) -> Dict[str, Dict[str, List[str]]]:
    """Show exact subword tokenization for representative Sanskrit/English samples."""
    breakdown: Dict[str, Dict[str, List[str]]] = {}
    for label, text in examples.items():
        breakdown[label] = {}
        for model_name, tok in tokenizers.items():
            breakdown[label][model_name] = tok.tokenize(text)
    return breakdown


def plot_fertility_comparison(results: Dict[str, Dict[str, Dict[str, float]]], out_path: Path) -> None:
    """Plot fertility (tokens/word) across scripts and models."""
    scripts = ["sanskrit", "iast", "ascii_roman", "english"]
    models = list(results.keys())

    x = np.arange(len(scripts))
    width = 0.35 if len(models) == 2 else 0.25

    fig, ax = plt.subplots(figsize=(9, 5))
    for i, model_name in enumerate(models):
        vals = [results[model_name][s]["fertility_tokens_per_word"] for s in scripts]
        short_name = model_name.split("/")[-1]
        offset = (i - (len(models) - 1) / 2) * width
        bars = ax.bar(x + offset, vals, width, label=short_name)
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.08,
                f"{v:.2f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(["Devanagari", "IAST", "ASCII Roman", "English"])
    ax.set_ylabel("Fertility (Subword Tokens / Word)")
    ax.set_title("Tokenizer Fertility Across Scripts (Lower = Less Fragmentation)")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def run_tokenizer_analysis(
    config: ProjectConfig,
    model_names: List[str],
    sample_limit: int = 200,
) -> Dict:
    """Run quantitative tokenizer comparison and save results + plot."""
    config.ensure_dirs()
    corpus = read_jsonl(config.data_dir / "corpus.jsonl")[:sample_limit]

    scripts = ["sanskrit", "iast", "ascii_roman", "english"]
    texts_by_script = {s: [r[s] for r in corpus if r.get(s)] for s in scripts}

    tokenizers = {}
    results: Dict[str, Dict[str, Dict[str, float]]] = {}

    for model_name in model_names:
        tok = AutoTokenizer.from_pretrained(model_name)
        tokenizers[model_name] = tok
        results[model_name] = {}
        for script in scripts:
            results[model_name][script] = analyze_tokenizer_on_texts(
                tok, texts_by_script[script], tok.unk_token_id
            )

    sample_phrases = {
        "devanagari_compound": "कर्मण्येवाधिकारस्ते मा फलेषु कदाचन",
        "iast_compound": "karmaṇy evādhikāras te mā phaleṣu kadācana",
        "ascii_query": "karmanye vadhikaraste ma phaleshu kadachana",
        "english_meaning": "You have a right to perform your prescribed duty only",
    }
    examples = inspect_compound_examples(tokenizers, sample_phrases)

    payload = {"metrics": results, "token_examples": examples}
    out_json = config.metrics_dir / "tokenizer_analysis.json"
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    plot_fertility_comparison(results, config.plots_dir / "tokenizer_fertility.png")
    print(f"Tokenizer analysis saved to {out_json}")
    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Analyze multilingual tokenizer behavior on Sanskrit.")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["BAAI/bge-small-en-v1.5", "intfloat/multilingual-e5-small"],
    )
    args = parser.parse_args()
    cfg = ProjectConfig()
    run_tokenizer_analysis(cfg, args.models)
