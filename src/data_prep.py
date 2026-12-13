"""Dataset loading, normalization, stratified verse splitting, and pair generation."""

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd

from src.config import ProjectConfig
from src.text_utils import (
    clean_sanskrit_verse,
    devanagari_to_iast,
    iast_to_ascii,
    normalize_unicode,
)


def _resolve_column(columns: Sequence[str], candidates: Sequence[str], label: str) -> str:
    """Resolve the first matching column name (case-insensitive) from candidates."""
    lower_map = {c.lower().strip(): c for c in columns}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    raise KeyError(
        f"Could not find {label} column. Tried {candidates}, found {list(columns)}."
    )


def load_raw_gita_datasets(
    verse_dataset_id: str,
    qa_dataset_id: str,
) -> Tuple[pd.DataFrame, Optional[pd.DataFrame]]:
    """Load Bhagavad Gita parallel verses and optional QA pairs from Hugging Face."""
    from datasets import load_dataset

    verse_ds = load_dataset(verse_dataset_id, split="train")
    verse_df = verse_ds.to_pandas()

    qa_df: Optional[pd.DataFrame] = None
    try:
        qa_ds = load_dataset(qa_dataset_id, split="train")
        qa_df = qa_ds.to_pandas()
    except Exception as exc:
        print(f"[WARN] Could not load QA dataset '{qa_dataset_id}': {exc}")
    return verse_df, qa_df


def normalize_verse_dataframe(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Normalize schema, Devanagari text, IAST, ASCII Romanization, and English."""
    cols = list(raw_df.columns)
    ch_col = _resolve_column(cols, ["chapter", "chapter_no", "chap", "chapter_number"], "chapter")
    vs_col = _resolve_column(cols, ["verse", "verse_no", "shloka_no", "verse_number"], "verse")
    sa_col = _resolve_column(
        cols, ["sanskrit", "shloka", "sloka", "sanskrit_text", "sa", "text"], "sanskrit"
    )
    en_col = _resolve_column(
        cols, ["english", "translation", "meaning", "en", "english_translation"], "english"
    )

    records: List[Dict[str, Any]] = []
    seen_ids = set()

    for _, row in raw_df.iterrows():
        chapter = int(row[ch_col])
        verse = int(row[vs_col])
        verse_id = f"{chapter}.{verse}"
        if verse_id in seen_ids:
            continue

        sanskrit = clean_sanskrit_verse(str(row[sa_col]))
        english = normalize_unicode(str(row[en_col]))
        if not sanskrit or not english or english.lower() == "nan":
            continue

        iast = devanagari_to_iast(sanskrit)
        ascii_roman = iast_to_ascii(iast)
        bilingual_passage = (
            f"[Bhagavad Gita {verse_id}]\n"
            f"Sanskrit: {sanskrit}\n"
            f"Transliteration: {iast}\n"
            f"English Meaning: {english}"
        )

        seen_ids.add(verse_id)
        records.append(
            {
                "verse_id": verse_id,
                "chapter": chapter,
                "verse": verse,
                "sanskrit": sanskrit,
                "iast": iast,
                "ascii_roman": ascii_roman,
                "english": english,
                "bilingual_passage": bilingual_passage,
            }
        )

    df = pd.DataFrame(records).sort_values(["chapter", "verse"]).reset_index(drop=True)
    return df


def normalize_qa_dataframe(
    raw_qa: Optional[pd.DataFrame],
    valid_verse_ids: set,
) -> pd.DataFrame:
    """Align QA rows to canonical verse IDs and filter malformed entries."""
    if raw_qa is None or raw_qa.empty:
        return pd.DataFrame(columns=["verse_id", "question", "answer"])

    cols = list(raw_qa.columns)
    try:
        ch_col = _resolve_column(cols, ["chapter_no", "chapter", "chap"], "qa_chapter")
        vs_col = _resolve_column(cols, ["verse_no", "verse", "shloka_no"], "qa_verse")
        q_col = _resolve_column(cols, ["question", "query", "q"], "question")
        a_col = _resolve_column(cols, ["answer", "ans", "a"], "answer")
    except KeyError as exc:
        print(f"[WARN] Skipping QA dataset due to unexpected schema: {exc}")
        return pd.DataFrame(columns=["verse_id", "question", "answer"])

    rows: List[Dict[str, str]] = []
    seen_q = set()
    for _, row in raw_qa.iterrows():
        try:
            verse_id = f"{int(row[ch_col])}.{int(row[vs_col])}"
        except (TypeError, ValueError):
            continue
        if verse_id not in valid_verse_ids:
            continue

        question = normalize_unicode(str(row[q_col]))
        answer = normalize_unicode(str(row[a_col]))
        if len(question) < 8 or question.lower() == "nan":
            continue

        dedup_key = (verse_id, question.lower())
        if dedup_key in seen_q:
            continue
        seen_q.add(dedup_key)
        rows.append({"verse_id": verse_id, "question": question, "answer": answer})

    return pd.DataFrame(rows)


def stratified_verse_split(
    verse_df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> Tuple[set, set, set]:
    """Split verses stratified by chapter so zero verses leak across splits."""
    rng = random.Random(seed)
    train_ids, val_ids, test_ids = set(), set(), set()

    for _, group in verse_df.groupby("chapter"):
        ids = list(group["verse_id"])
        rng.shuffle(ids)
        n = len(ids)
        n_train = max(1, int(round(n * train_ratio)))
        n_val = max(1, int(round(n * val_ratio))) if n >= 3 else 0
        if n_train + n_val >= n and n >= 3:
            n_train = n - 2
            n_val = 1

        train_ids.update(ids[:n_train])
        val_ids.update(ids[n_train : n_train + n_val])
        test_ids.update(ids[n_train + n_val :])

    return train_ids, val_ids, test_ids


def build_training_pairs(
    verse_df: pd.DataFrame,
    qa_df: pd.DataFrame,
    train_ids: set,
) -> List[Dict[str, str]]:
    """Construct diverse cross-lingual & cross-script pairs strictly from train verses."""
    train_verses = verse_df[verse_df["verse_id"].isin(train_ids)]
    pairs: List[Dict[str, str]] = []

    for _, row in train_verses.iterrows():
        vid = row["verse_id"]
        sa = row["sanskrit"]
        en = row["english"]
        iast = row["iast"]
        ascii_r = row["ascii_roman"]
        bilingual = row["bilingual_passage"]

        # 1. English translation <-> Sanskrit Devanagari (bidirectional cross-lingual)
        pairs.append({"verse_id": vid, "task": "en_to_sa", "anchor": en, "positive": sa})
        pairs.append({"verse_id": vid, "task": "sa_to_en", "anchor": sa, "positive": en})

        # 2. English translation -> Bilingual RAG chunk
        pairs.append({"verse_id": vid, "task": "en_to_bilingual", "anchor": en, "positive": bilingual})

        # 3. Transliteration robustness (ASCII / IAST -> Devanagari & Bilingual)
        if ascii_r:
            pairs.append({"verse_id": vid, "task": "ascii_to_sa", "anchor": ascii_r, "positive": sa})
            pairs.append(
                {"verse_id": vid, "task": "ascii_to_bilingual", "anchor": ascii_r, "positive": bilingual}
            )
        if iast:
            pairs.append({"verse_id": vid, "task": "iast_to_en", "anchor": iast, "positive": en})

    if not qa_df.empty:
        verse_lookup = train_verses.set_index("verse_id").to_dict(orient="index")
        for _, qrow in qa_df[qa_df["verse_id"].isin(train_ids)].iterrows():
            vid = qrow["verse_id"]
            if vid not in verse_lookup:
                continue
            v = verse_lookup[vid]
            question = qrow["question"]
            pairs.append(
                {"verse_id": vid, "task": "qa_to_sa", "anchor": question, "positive": v["sanskrit"]}
            )
            pairs.append(
                {
                    "verse_id": vid,
                    "task": "qa_to_bilingual",
                    "anchor": question,
                    "positive": v["bilingual_passage"],
                }
            )

    return pairs


def build_eval_suite(
    verse_df: pd.DataFrame,
    qa_df: pd.DataFrame,
    split_ids: set,
) -> Dict[str, Dict[str, Any]]:
    """Build 3 retrieval evaluation tasks for unseen split verses against the full corpus.

    Tasks:
    1. en_to_sa: English queries (translation / QA) -> pure Sanskrit Devanagari corpus.
    2. sa_to_en: Sanskrit Devanagari verses -> pure English translation corpus.
    3. mixed_to_bilingual: English + ASCII Romanized queries -> Bilingual RAG corpus.
    """
    sa_corpus = {r["verse_id"]: r["sanskrit"] for _, r in verse_df.iterrows()}
    en_corpus = {r["verse_id"]: r["english"] for _, r in verse_df.iterrows()}
    bi_corpus = {r["verse_id"]: r["bilingual_passage"] for _, r in verse_df.iterrows()}

    split_df = verse_df[verse_df["verse_id"].isin(split_ids)]
    qa_by_verse: Dict[str, List[str]] = defaultdict(list)
    if not qa_df.empty:
        for _, qrow in qa_df[qa_df["verse_id"].isin(split_ids)].iterrows():
            qa_by_verse[qrow["verse_id"]].append(qrow["question"])

    en_to_sa_queries, en_to_sa_rel = {}, {}
    sa_to_en_queries, sa_to_en_rel = {}, {}
    mixed_queries, mixed_rel = {}, {}

    for _, row in split_df.iterrows():
        vid = row["verse_id"]
        # Task 1: English -> Sanskrit
        q_en_id = f"en_{vid}"
        en_to_sa_queries[q_en_id] = row["english"]
        en_to_sa_rel[q_en_id] = [vid]

        # Task 2: Sanskrit -> English
        q_sa_id = f"sa_{vid}"
        sa_to_en_queries[q_sa_id] = row["sanskrit"]
        sa_to_en_rel[q_sa_id] = [vid]

        # Task 3: Realistic RAG queries (ASCII Romanized snippet + QA question if available)
        if row["ascii_roman"]:
            words = row["ascii_roman"].split()
            snippet = " ".join(words[: min(6, len(words))])
            q_rom_id = f"rom_{vid}"
            mixed_queries[q_rom_id] = snippet
            mixed_rel[q_rom_id] = [vid]

        for idx, q_text in enumerate(qa_by_verse.get(vid, [])[:2]):
            q_qa_id = f"qa_{vid}_{idx}"
            mixed_queries[q_qa_id] = q_text
            mixed_rel[q_qa_id] = [vid]
            # Also evaluate natural QA queries directly against pure Sanskrit!
            en_to_sa_queries[q_qa_id] = q_text
            en_to_sa_rel[q_qa_id] = [vid]

    return {
        "en_to_sa": {
            "queries": en_to_sa_queries,
            "corpus": sa_corpus,
            "relevant_docs": en_to_sa_rel,
        },
        "sa_to_en": {
            "queries": sa_to_en_queries,
            "corpus": en_corpus,
            "relevant_docs": sa_to_en_rel,
        },
        "mixed_to_bilingual": {
            "queries": mixed_queries,
            "corpus": bi_corpus,
            "relevant_docs": mixed_rel,
        },
    }


def write_jsonl(records: List[Dict[str, Any]], path: Path) -> None:
    """Write a list of dicts to a UTF-8 JSONL file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    """Read a UTF-8 JSONL file into a list of dicts."""
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def run_data_prep(config: ProjectConfig) -> Dict[str, Any]:
    """Run full data preparation pipeline and save processed datasets."""
    config.ensure_dirs()
    raw_verses, raw_qa = load_raw_gita_datasets(
        config.verse_dataset_id, config.qa_dataset_id
    )
    verse_df = normalize_verse_dataframe(raw_verses)
    qa_df = normalize_qa_dataframe(raw_qa, set(verse_df["verse_id"]))

    train_ids, val_ids, test_ids = stratified_verse_split(
        verse_df,
        train_ratio=config.train_ratio,
        val_ratio=config.val_ratio,
        seed=config.seed,
    )

    verse_df["split"] = verse_df["verse_id"].map(
        lambda v: "train" if v in train_ids else ("val" if v in val_ids else "test")
    )

    corpus_records = verse_df.to_dict(orient="records")
    write_jsonl(corpus_records, config.data_dir / "corpus.jsonl")

    train_pairs = build_training_pairs(verse_df, qa_df, train_ids)
    random.Random(config.seed).shuffle(train_pairs)
    write_jsonl(train_pairs, config.data_dir / "train_pairs.jsonl")

    eval_val = build_eval_suite(verse_df, qa_df, val_ids)
    eval_test = build_eval_suite(verse_df, qa_df, test_ids)

    with (config.data_dir / "eval_val.json").open("w", encoding="utf-8") as f:
        json.dump(eval_val, f, ensure_ascii=False, indent=2)
    with (config.data_dir / "eval_test.json").open("w", encoding="utf-8") as f:
        json.dump(eval_test, f, ensure_ascii=False, indent=2)

    summary = {
        "total_verses": len(verse_df),
        "total_qa_pairs": len(qa_df),
        "train_verses": len(train_ids),
        "val_verses": len(val_ids),
        "test_verses": len(test_ids),
        "train_pairs": len(train_pairs),
        "val_queries": {k: len(v["queries"]) for k, v in eval_val.items()},
        "test_queries": {k: len(v["queries"]) for k, v in eval_test.items()},
    }
    with (config.data_dir / "dataset_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("Dataset preparation complete:", json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare Sanskrit-English retrieval datasets.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    cfg = ProjectConfig(seed=args.seed)
    run_data_prep(cfg)
