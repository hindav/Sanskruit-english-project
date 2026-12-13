# Technical Report: Sanskrit–English Multilingual Embedding Fine-Tuning & Retrieval

> **Note on Observed Metrics:** The codebase and Colab notebook are ready to execute on Google Colab T4. After running `notebooks/sanskrit_english_retrieval_colab.ipynb`, fill in the `[To be populated from Colab run]` cells in Section 6 using `outputs/metrics/test_metrics_summary.csv`, `outputs/metrics/tokenizer_analysis.json`, and `outputs/metrics/failure_analysis.json`.

---

## 1. Problem Understanding

Standard dense retrieval models trained primarily on English web corpora fail dramatically on **cross-lingual Sanskrit–English semantic search** for three structural reasons:
1. **Script & Vocabulary Mismatch**: Sanskrit uses Devanagari (`कर्मण्येवाधिकारस्ते`), scholarly IAST (`karmaṇy evādhikāras te`), and informal diacritic-free ASCII Romanization (`karmanye vadhikaraste`). English-only tokenizers lack Devanagari subwords, collapsing verses into `[UNK]` tokens or byte fragments.
2. **Compound Words (Samāsa & Sandhi)**: Sanskrit fuses multiple stems into single whitespace-delimited tokens, inflating subword fertility and diluting pooled token embeddings.
3. **Cross-Lingual Embedding Misalignment**: Even multilingual encoders trained on general web corpora under-represent classical Sanskrit philosophical concepts (*karma*, *dharma*, *ātman*, *niṣkāma*), leaving English user queries poorly aligned with their corresponding Sanskrit verses.

Our objective is to fine-tune a compact, T4-compatible multilingual embedding model to retrieve relevant Sanskrit passages and bilingual explanations from natural English queries, Devanagari verses, or Romanized queries, and evaluate it rigorously inside a retrieval/RAG pipeline.

---

## 2. Dataset Preparation

### Sources
- **`JDhruv14/Bhagavad-Gita_Dataset`**: ~700 verse-aligned Sanskrit (Devanagari) and English translation entries across 18 chapters.
- **`JDhruv14/Bhagavad-Gita-QA`**: Verse-aligned natural language English questions and answers mapped to `(chapter, verse)`.

### Normalization & Cross-Script Augmentation (`src/text_utils.py`, `src/data_prep.py`)
1. **Unicode NFC Normalization**: Applied `unicodedata.normalize("NFC", ...)` so Devanagari combining matras and IAST diacritics use canonical composed code points.
2. **Verse Cleanup**: Stripped trailing verse markers (`|| 2.47 ||`) and standardized dandas (`।`, `॥`).
3. **Transliteration Generation**: Generated canonical **IAST** via `indic_transliteration.sanscript` and diacritic-stripped **ASCII Romanization** (via NFD combining-mark removal + `ś/ṣ -> sh`, `ṛ -> ri`) to reflect realistic search queries typed without diacritics.
4. **Chunking Strategy**: Each verse is formatted as a structured bilingual passage (`[Bhagavad Gita X.Y]\nSanskrit: ...\nTransliteration: ...\nEnglish Meaning: ...`) so a single retrieved chunk provides complete context without splitting shlokas mid-sentence.

### Leakage-Free Stratified Splitting
Splitting query–passage pairs randomly leaks target passages across splits (e.g., an English translation seen during training gets queried by a QA question in test). Instead, we perform **chapter-stratified splitting by unique `verse_id`** (70% train / 15% val / 15% test). All derived views (`en_to_sa`, `sa_to_en`, `ascii_to_sa`, `qa_to_bilingual`) inherit their verse's split, guaranteeing **zero verse overlap** between training and evaluation queries.

### Hard Negative Mining (`src/hard_negatives.py`)
Random in-batch negatives are often topically distant (e.g., Chapter 1 battlefield grief vs. Chapter 18 renunciation). Strictly within the **training split**, we mine two types of hard negatives:
1. **BM25 Lexical Hard Negatives**: Using word + character 4-gram tokenization to surface verses sharing surface stems or keywords.
2. **Base-Model Semantic Hard Negatives**: Top-scoring non-target verses from zero-shot `multilingual-e5-small`.
3. **False-Negative Mitigation**: Because philosophical texts contain near-paraphrase verses, any candidate with cosine similarity $\ge (\text{sim}_{\text{positive}} - 0.05)$ is filtered out to avoid pushing semantically valid verses apart.

---

## 3. Why We Selected the Base Model

| Model | Params | Dim | Tokenizer | Multilingual Support | Decision |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `BAAI/bge-small-en-v1.5` | 33M | 384 | BERT WordPiece (30.5k) | English-only | **Included as Negative Baseline** to demonstrate Devanagari OOV/fertility collapse. |
| `intfloat/multilingual-e5-small` | 118M | 384 | XLM-R SentencePiece (250k) | 100 languages (incl. Devanagari) | **Selected Primary Base Model**: strong multilingual pretraining, asymmetric `query:`/`passage:` conditioning, fast FP16 training on Colab T4. |
| `Alibaba-NLP/gte-multilingual-base` | 305M | 768 | XLM-R / multilingual | Multilingual, 8192 ctx | Documented trade-off: ~2.6× larger and slower iteration on free T4; better suited for long commentary chunks if compute allows. |

We deliberately inspect tokenizer behavior in `src/tokenizer_analysis.py` (fertility, characters/token, and `[UNK]` rate) rather than attempting vocabulary expansion, because adding new tokens to a frozen or small fine-tuning run with ~490 training verses would leave new embeddings severely under-trained.

---

## 4. Fine-Tuning Approach

We use **SentenceTransformers v3 (`SentenceTransformerTrainer`)** and run three controlled ablations with identical splits, seed (`42`), learning rate (`2e-5`), cosine warmup (`10%`), and `max_seq_length=256`:

1. **`mnrl_pairs`**: `MultipleNegativesRankingLoss` (InfoNCE over in-batch negatives) on multi-view `(anchor, positive)` pairs using `BatchSamplers.NO_DUPLICATES` so identical texts never collide inside a batch as false negatives.
2. **`mnrl_triplets`**: `MultipleNegativesRankingLoss` over `(anchor, positive, hard_negative)` triplets, combining $(B-1)$ in-batch negatives with explicit BM25 + semantic hard negatives.
3. **`triplet_cosine`**: Margin-based `TripletLoss` (`TripletDistanceMetric.COSINE`, `triplet_margin=0.35`) to compare explicit pairwise margin optimization against InfoNCE softmax ranking.

All E5 inputs strictly follow asymmetric prompting (`"query: "` for queries, `"passage: "` for documents) and L2-normalized cosine similarity.

---

## 5. Hardware Constraints & Optimizations

- **Target Hardware**: Google Colab Free NVIDIA T4 (16 GB VRAM).
- **Optimizations**:
  - `fp16=True` mixed precision halves activation and weight memory (~0.24 GB model weights in FP16) and accelerates tensor cores.
  - `max_seq_length=256` covers >99% of Gita shlokas + English translations without quadratic attention waste at 512.
  - `train_batch_size=32` keeps peak VRAM well under ~3–4 GB while providing 31 in-batch negatives per anchor in MNRL.
  - `load_best_model_at_end=True` selects the best checkpoint via validation `cosine_ndcg@10`, preventing overfitting on a ~700-verse corpus.

---

## 6. Evaluation Methodology & Results

We evaluate unseen **held-out test verses** queried against the **full ~700-verse corpus** (harder and far more realistic than restricting candidates to the ~105 test verses) across three retrieval directions:
1. `en_to_sa`: English translations & QA questions $\rightarrow$ pure Sanskrit Devanagari verses
2. `sa_to_en`: Sanskrit Devanagari verses $\rightarrow$ pure English translations
3. `mixed_to_bilingual`: English QA + ASCII Romanized snippets $\rightarrow$ bilingual RAG chunks

Metrics: **Recall@1**, **Recall@5**, **Recall@10**, **MRR@10**, **nDCG@10**, plus **Alignment Gap** ($\text{mean cosine}_{\text{pos}} - \text{mean cosine}_{\text{neg}}$) and **2D PCA cross-lingual visualization**.

### Results Table *(Populate from `outputs/metrics/test_metrics_summary.csv` after Colab run)*

| Model | Task | Recall@1 | Recall@5 | MRR@10 | nDCG@10 | Align Gap |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `bge-small-en` (Zero-Shot) | `en_to_sa` | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |
| `mE5-small` (Zero-Shot) | `en_to_sa` | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |
| `mE5-small` (MNRL Pairs) | `en_to_sa` | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |
| `mE5-small` (MNRL + HardNeg) | `en_to_sa` | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |
| `mE5-small` (Triplet Cosine) | `en_to_sa` | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |

*(Repeat or attach full CSV rows for `sa_to_en` and `mixed_to_bilingual`.)*

---

## 7. Failure Cases & Error Analysis

`src/evaluate.py` automatically outputs `outputs/metrics/failure_analysis.json`, computing exact rank shifts (`baseline_rank - finetuned_rank`) and categorizing remaining errors into:
- **Short ASCII / Transliteration Ambiguity**: Diacritic-stripped 4–6 word snippets where phonetic collisions occur (e.g., *sat* / *śat*).
- **Lexical Distractor / Shared Philosophical Terms**: Distinct verses sharing high-frequency terms (*karma*, *yoga*, *ātman*, *buddhi*).
- **Cross-Lingual Semantic / Compound Sandhi Gap**: Long Sanskrit compounds without explicit word boundaries.
- **Long Multi-Clause Verse Compression**: Mean pooling compressing multi-line metaphorical verses into 384 dimensions.

We also demonstrate how **Hybrid Retrieval (Dense FAISS + BM25 Reciprocal Rank Fusion)** in `src/rag_demo.py` rescues exact keyword and Romanized name matches where dense cosine alone blurs nearby concepts.

---

## 8. Challenges Encountered

1. **Preventing Dataset Leakage**: Multi-view datasets derived from the same verses can silently leak test targets into training unless split strictly at the `verse_id` level.
2. **In-Batch False Negatives**: Multi-task pairs from the same batch can contain duplicate texts; solved using `BatchSamplers.NO_DUPLICATES`.
3. **Philosophical Near-Duplicates in Hard Negatives**: Mitigated via our similarity margin filter (`sim < pos_sim - 0.05`) during semantic mining.
4. **E5 Prefix Sensitivity**: Omitting `query: ` / `passage: ` degrades E5 zero-shot and fine-tuned representations; centralized via `format_for_model()`.

---

## 9. What We Would Improve With More Time

1. **Two-Stage Retrieve + Rerank**: Pair fine-tuned `multilingual-e5-small` (fast top-20 recall) with a multilingual cross-encoder reranker (e.g., `BAAI/bge-reranker-v2-m3`) for higher precision@1.
2. **Sandhi Splitting & Morphological Normalization**: Use a Sanskrit Sandhi splitter before tokenization to reduce Devanagari compound fertility.
3. **Broader Corpus & Commentary**: Expand beyond the Bhagavad Gita to Upanishads, GRETIL, and OPUS Sanskrit–English corpora, plus synthetic LLM-generated user paraphrases.
4. **Matryoshka Representation Learning (MRL) & Quantization**: Train Matryoshka embeddings (384 -> 128/64 dims) or `int8` scalar quantization to cut FAISS index RAM by 4× in production.
