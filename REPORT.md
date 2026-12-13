# Technical Report: Sanskrit–English Multilingual Embedding Fine-Tuning & Retrieval

**Track:** Option 2 — Train/Fine-Tune a Multilingual Embedding Model for Sanskrit + English Retrieval  
**Base Model:** `intfloat/multilingual-e5-small` (118M params, 384-dim, XLM-R SentencePiece 250k vocab)  
**English Negative Baseline:** `BAAI/bge-small-en-v1.5` (33M params, 384-dim, BERT WordPiece 30.5k vocab)  
**Environment:** Google Colab NVIDIA T4 (16 GB VRAM), PyTorch + SentenceTransformers v3, `fp16=True`  
**Live Interactive Showcase:** https://sanskrit-rag-immerse.netlify.app/

> **Run Summary:** Trained and evaluated across **701 Bhagavad Gita verses** (`490` train / `103` validation / `108` held-out test, `3,500` QA pairs, `7,830` multi-view training pairs, `15,660` mined hard-negative triplets) with **zero verse-level leakage** across splits.

---

## 1. Problem Understanding

Standard dense retrieval models trained primarily on English web corpora fail sharply on **cross-lingual Sanskrit–English semantic search** for three structural reasons:

1. **Script & Vocabulary Mismatch**: Sanskrit content and user queries appear across three scripts: Devanagari (`कर्मण्येवाधिकारस्ते`), scholarly IAST (`karmaṇy evādhikāras te`), and informal diacritic-free ASCII Romanization (`karmanye vadhikaraste`). Monolingual English tokenizers lack Devanagari subwords, collapsing words into `[UNK]` tokens or single-character fragments.
2. **Compound Words (*Samāsa* & *Sandhi*)**: Sanskrit fuses multiple stems into single whitespace-delimited words, inflating subword fertility and diluting mean-pooled token embeddings.
3. **Cross-Lingual Embedding Misalignment & Anisotropy**: Even general-purpose multilingual encoders under-represent classical Sanskrit philosophical terminology (*karma*, *dharma*, *ātman*, *niṣkāma*), clustering Sanskrit and English embeddings in separate regions of a narrow, anisotropic cone.

**Goal:** Fine-tune a compact, T4-compatible multilingual embedding model via contrastive learning so that natural English questions, Devanagari verses, and Romanized queries map into a shared semantic space, and validate it inside a FAISS + Hybrid BM25 Reciprocal Rank Fusion (RRF) mini RAG pipeline.

---

## 2. Dataset Preparation

### Data Sources
- **`JDhruv14/Bhagavad-Gita_Dataset`**: `701` verse-aligned Sanskrit (Devanagari) and English translation entries across all 18 chapters.
- **`JDhruv14/Bhagavad-Gita-QA`**: `3,500` deduplicated verse-aligned English questions and answers mapped to `(chapter, verse)`.

### Normalization, Transliteration & Chunking (`src/text_utils.py`, `src/data_prep.py`)
1. **Unicode NFC Normalization**: Applied `unicodedata.normalize("NFC", ...)` so Devanagari combining *mātrās* and IAST diacritics use canonical composed code points.
2. **Verse Cleanup**: Stripped trailing verse numbering (`|| 2.47 ||`) and standardized dandas (`।`, `॥`).
3. **Cross-Script Augmentation**: Generated canonical **IAST** via `indic_transliteration.sanscript` and diacritic-stripped **ASCII Romanization** (NFD combining-mark removal + `ś/ṣ -> sh`, `ṛ -> ri`) to simulate realistic user search queries typed without diacritics.
4. **Verse-Level Chunking Strategy**: Rather than fixed-length token windowing that could split a śloka mid-thought, each verse is indexed as one coherent bilingual passage (`[Bhagavad Gita X.Y]\nSanskrit: ...\nTransliteration: ...\nEnglish Meaning: ...`).

### Leakage-Free Chapter-Stratified Splitting
Randomly splitting `(query, passage)` pairs leaks target verses across splits (e.g., a verse's English translation seen in training gets queried by a QA question in test). Instead, we perform **chapter-stratified splitting by unique `verse_id`**:
- **Train:** `490` verses (70%) → `7,830` multi-view training pairs (`en_to_sa`, `sa_to_en`, `en_to_bilingual`, `ascii_to_sa`, `ascii_to_bilingual`, `iast_to_en`, `qa_to_sa`, `qa_to_bilingual`).
- **Validation:** `103` verses (15%) → `309` `en_to_sa`, `103` `sa_to_en`, `309` `mixed_to_bilingual` queries.
- **Test (Held-Out):** `108` verses (15%) → `324` `en_to_sa`, `108` `sa_to_en`, `324` `mixed_to_bilingual` queries.
- **Zero Verse Overlap:** All derived views and QA queries inherit their parent `verse_id` split.

### Hard Negative Mining & False-Negative Mitigation (`src/hard_negatives.py`)
Random in-batch negatives are often trivially separable across chapters. Strictly within the **490 training verses**, we mined `15,660` triplets (`1` BM25 + `1` semantic hard negative per pair):
1. **BM25 Lexical Hard Negatives**: Word + character 4-gram tokenization (`_tokenize_for_bm25`) surfaces verses sharing surface stems or philosophical terms.
2. **Base-Model Semantic Hard Negatives**: Top-scoring non-target training verses from zero-shot `intfloat/multilingual-e5-small`.
3. **False-Negative Margin Filter**: Because the Gita contains near-paraphrase verses across chapters, any semantic candidate with cosine similarity $\ge (\text{sim}_{\text{positive}} - 0.05)$ is skipped so valid thematic neighbors are not pushed apart.

---

## 3. Why We Selected the Base Model

| Model | Params | Dim | Tokenizer | Multilingual Support | Decision & Justification |
| --- | --- | --- | --- | --- | --- |
| `BAAI/bge-small-en-v1.5` | 33M | 384 | BERT WordPiece (30.5k) | English-only | **Negative Baseline**: Demonstrates Devanagari `[UNK]` collapse (`5.84%`) and zero-shot failure (`0.0%` R@1). |
| `intfloat/multilingual-e5-small` | 118M | 384 | XLM-R SentencePiece (250k) | 100 languages (incl. Devanagari) | **Selected Primary Model**: Strong multilingual pretraining, native Devanagari support (`0.0%` `[UNK]`), compact `384`-dim embeddings, asymmetric `query:`/`passage:` conditioning, fast FP16 training on Colab T4. |
| `Alibaba-NLP/gte-multilingual-base` | 305M | 768 | XLM-R / multilingual | Multilingual, 8192 ctx | **Documented Trade-Off**: ~2.6× larger parameters and 2× vector size; slower T4 iteration for short 2-line verses, better suited if indexing multi-page commentaries. |

### Tokenizer Inspection (`outputs/metrics/tokenizer_analysis.json`)

| Tokenizer | Script | Mean Tokens / Verse | Fertility (Tokens / Word) | Chars / Token | `[UNK]` Rate |
| --- | --- | --- | --- | --- | --- |
| `BAAI/bge-small-en-v1.5` | Devanagari | 41.36 | 4.20 | 2.36 | **5.84%** |
| `intfloat/multilingual-e5-small` | Devanagari | 33.00 | **3.43** | 2.63 | **0.00%** |
| `BAAI/bge-small-en-v1.5` | IAST | 36.64 | **3.80** | 2.58 | 0.00% |
| `intfloat/multilingual-e5-small` | IAST | 42.21 | 4.38 | 2.25 | 0.02% |
| `BAAI/bge-small-en-v1.5` | ASCII Roman | 35.14 | 4.10 | 2.68 | 0.00% |
| `intfloat/multilingual-e5-small` | ASCII Roman | 30.66 | **3.57** | 3.07 | 0.00% |
| `BAAI/bge-small-en-v1.5` | English | 37.14 | **1.36** | 4.32 | 0.00% |
| `intfloat/multilingual-e5-small` | English | 41.35 | 1.52 | 3.87 | 0.00% |

**Why No Tokenizer Adaptation:** Expanding the 250k XLM-R vocabulary with new Sanskrit tokens would introduce randomly initialized embedding rows; with only `490` training verses, new token embeddings would be severely under-trained compared to leveraging `mE5-small`'s existing zero-`[UNK]` Devanagari subwords (`▁कर्म`, `ण्य`, `ाधिकार`, `स्ते`).

![Tokenizer Fertility Across Scripts](outputs/plots/tokenizer_fertility.png)

---

## 4. Fine-Tuning Approach

Using **SentenceTransformers v3 (`SentenceTransformerTrainer`)**, we ran three controlled ablations with identical splits, `seed=42`, `learning_rate=2e-5`, cosine scheduler with `10%` warmup, `weight_decay=0.01`, `epochs=4`, and `max_seq_length=256`:

1. **`mnrl_pairs`** (`7,830` pairs, `980` steps, `247.0 s` / `4.1 min`): `MultipleNegativesRankingLoss` (InfoNCE over in-batch negatives) with `BatchSamplers.NO_DUPLICATES` so duplicate anchors/positives never collide inside a batch as false negatives.
2. **`mnrl_triplets`** (`15,660` triplets, `1,960` steps, `857.1 s` / `14.3 min`): `MultipleNegativesRankingLoss` over `(anchor, positive, hard_negative)` triplets, combining `B - 1 = 31` in-batch negatives with explicit BM25 + semantic hard negatives.
3. **`triplet_cosine`** (`15,660` triplets, `1,960` steps, `766.2 s` / `12.8 min`): Margin-based `TripletLoss` (`TripletDistanceMetric.COSINE`, `triplet_margin=0.35`) to compare single-negative pairwise margin optimization against InfoNCE softmax ranking.

All E5 inputs consistently apply asymmetric prompting (`"query: "` for queries, `"passage: "` for documents) via `format_for_model()` and L2-normalized cosine similarity (`raw_norm_mean = 1.0`).

---

## 5. Hardware Constraints & Optimizations

- **Target Hardware:** Google Colab Free NVIDIA T4 (16 GB VRAM).
- **Applied Optimizations:**
  - **`fp16=True` Mixed Precision:** Halves weight and activation memory (~0.24 GB model footprint) and uses T4 Tensor Cores.
  - **`max_seq_length=256`:** Covers >99% of Gita śloka + translation chunks while avoiding the 4× quadratic attention overhead of `512`.
  - **`train_batch_size=32` / `eval_batch_size=64`:** Keeps peak VRAM under ~3–4 GB while supplying 31 in-batch negatives per anchor in MNRL.
  - **Best-Checkpoint Selection (`load_best_model_at_end=True`):** Selects the checkpoint maximizing validation `en_to_sa` `cosine_ndcg@10`. Notably, `triplet_cosine` peaked at Epoch 3 (`0.3200`) and overfit slightly at Epoch 4 (`0.2979`), so Epoch 3 was automatically restored, whereas `mnrl_triplets` improved monotonically through Epoch 4 (`0.3809 → 0.4165 → 0.4245 → 0.4341`).

![Training Curve for MNRL + Hard Negatives](outputs/plots/training_curve_m_e5_small_mnrl_triplets.png)

---

## 6. Evaluation Methodology & Results

### Protocol
Instead of evaluating test queries only against the `108` test verses (an artificially easy setup), we query each held-out test set against the **full 701-verse corpus** (`108` test + `593` train/val distractors) across three directions:
1. **`en_to_sa`** (`324` queries): English translations & QA questions → pure Devanagari Sanskrit verses.
2. **`sa_to_en`** (`108` queries): Pure Devanagari Sanskrit verses → pure English translations.
3. **`mixed_to_bilingual`** (`324` queries): English QA + 6-word ASCII Romanized snippets → structured bilingual RAG passages.

### Quantitative Results (Held-Out Test Set vs. Full 701-Verse Corpus)

| Model | Task | Recall@1 | Recall@5 | Recall@10 | MRR@10 | nDCG@10 | Align Gap |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `bge-small-en` (Zero-Shot) | `en_to_sa` | 0.0% | 0.0% | 0.3% | 0.001 | 0.001 | 0.001 |
| `mE5-small` (Zero-Shot) | `en_to_sa` | 16.0% | 31.5% | 36.4% | 0.222 | 0.256 | 0.024 |
| `mE5-small` (MNRL Pairs) | `en_to_sa` | 35.2% | 53.4% | 59.9% | 0.430 | 0.471 | 0.280 |
| `mE5-small` (MNRL + HardNeg) | `en_to_sa` | **36.4%** | **54.0%** | **60.8%** | **0.439** | **0.480** | 0.289 |
| `mE5-small` (Triplet Cosine) | `en_to_sa` | 24.1% | 43.8% | 53.4% | 0.325 | 0.374 | **0.318** |
| `bge-small-en` (Zero-Shot) | `sa_to_en` | 0.0% | 0.0% | 0.9% | 0.001 | 0.003 | -0.000 |
| `mE5-small` (Zero-Shot) | `sa_to_en` | 15.7% | 32.4% | 41.7% | 0.228 | 0.272 | 0.043 |
| `mE5-small` (MNRL Pairs) | `sa_to_en` | **67.6%** | **87.0%** | 90.7% | **0.761** | **0.797** | 0.313 |
| `mE5-small` (MNRL + HardNeg) | `sa_to_en` | 65.7% | 85.2% | **91.7%** | 0.746 | 0.788 | 0.362 |
| `mE5-small` (Triplet Cosine) | `sa_to_en` | 45.4% | 73.1% | 79.6% | 0.563 | 0.620 | **0.477** |
| `bge-small-en` (Zero-Shot) | `mixed_to_bilingual` | 47.8% | 63.9% | 69.4% | 0.546 | 0.582 | 0.100 |
| `mE5-small` (Zero-Shot) | `mixed_to_bilingual` | 46.9% | 67.3% | 77.5% | 0.568 | 0.617 | 0.036 |
| `mE5-small` (MNRL Pairs) | `mixed_to_bilingual` | 74.4% | 88.3% | **92.6%** | **0.806** | **0.835** | 0.387 |
| `mE5-small` (MNRL + HardNeg) | `mixed_to_bilingual` | **74.7%** | **88.6%** | 91.7% | 0.803 | 0.831 | 0.401 |
| `mE5-small` (Triplet Cosine) | `mixed_to_bilingual` | 61.1% | 78.4% | 84.9% | 0.684 | 0.723 | **0.435** |

### Embedding Space & Loss Analysis
- **Before vs. After Retrieval Gains:** Fine-tuning `mE5-small` with `MNRL + HardNeg` more than doubled `en_to_sa` Recall@1 (**16.0% → 36.4%**, `nDCG@10`: `0.256 → 0.480`), quadrupled `sa_to_en` Recall@1 (**15.7% → 65.7%**; `67.6%` with `MNRL Pairs`), and boosted `mixed_to_bilingual` Recall@1 from **46.9% → 74.7%**.
- **Anisotropy Collapse & Alignment Gap:** Zero-shot `mE5-small` suffered severe narrow-cone anisotropy (`pos_cos = 0.816`, `neg_cos = 0.792`, gap = `0.024` on `en_to_sa`). Contrastive training expanded the alignment gap **12×** to `0.289` (`pos_cos = 0.365`, `neg_cos = 0.076`) on `en_to_sa` and `0.401` on `mixed_to_bilingual`.
- **Why InfoNCE (MNRL) Beats Margin Triplet Loss:** `Triplet Cosine` achieved the largest raw alignment gap (`0.477` on `sa_to_en`), yet trailed `MNRL + HardNeg` by **-12.3 pts Recall@1** on `en_to_sa` (`24.1%` vs. `36.4%`). Optimizing a fixed `0.35` margin against one negative stretches global cosine separation without sharpening top-1 ranking across the full candidate neighborhood, whereas InfoNCE simultaneously pushes down 31 in-batch + hard negatives via softmax temperature scaling.

![Retrieval Comparison Across Models](outputs/plots/retrieval_comparison.png)
![Cross-Lingual PCA Embedding Alignment](outputs/plots/cross_lingual_pca.png)

### Qualitative Mini RAG Outputs (`outputs/rag_demo_outputs.json`, Dense FAISS w/ `MNRL + HardNeg`)

| Query Type & Input | Top-1 Retrieved Verse | Cosine | Grounded Output Excerpt |
| --- | --- | --- | --- |
| **English Thematic Query:** *"What does this verse say about performing duty without attachment to karma or results?"* | **BG 3.8** *(also retrieved 3.19, 18.60)* | `0.519` | *"Therefore, do you perform your allotted duty, because action is indeed better than inaction..."* |
| **Devanagari Verse Query:** *"कर्मण्येवाधिकारस्ते मा फलेषु कदाचन"* | **BG 2.47** *(also retrieved 4.14, 3.22)* | `0.437` | *"Your right is to work only, but never to the fruit thereof..."* |
| **ASCII Romanized Query:** *"karmanye vadhikaraste ma phaleshu kadachana"* | **BG 2.47** *(also retrieved 18.23, 18.11)* | `0.327` | *"Your right is to work only, but never to the fruit thereof..."* |
| **English Conceptual Query:** *"How can a restless mind be controlled through practice and detachment?"* | **BG 2.61** *(#2: **BG 6.35**, #3: 6.26)* | `0.394` | Top-3 includes both sense restraint (**2.61**) and exact *abhyāsa/vairāgya* verse (**6.35**, `0.373`). |
| **English Metaphorical Query:** *"Whenever dharma declines and adharma rises, what happens?"* | **BG 4.7** *(also retrieved 1.40, 9.3)* | `0.426` | *"Arjuna, whenever righteousness is on the decline, and unrighteousness is in the ascendant, then I body Myself forth."* |

---

## 7. Failure Cases & Error Analysis

Comparing zero-shot `mE5-small` vs. fine-tuned `MNRL + HardNeg` across all held-out queries (`outputs/metrics/failure_analysis.json`):
- **`en_to_sa`:** **196 / 324** queries improved in rank (`89` regressions).
- **`sa_to_en`:** **85 / 108** queries improved in rank (`8` regressions).
- **`mixed_to_bilingual`:** **124 / 324** queries improved in rank (`84` regressions).

### Before-vs-After Rank Shifts & Failure Taxonomy

| Query ID | Task | Query Snippet | Rank Shift (Before → After) | Category / Root Cause |
| --- | --- | --- | --- | --- |
| `qa_2.25_1` | `en_to_sa` | *"what does it mean when Krishna calls the soul 'avyakta', or unmanifest?"* | **#589 → #1** (`+588`) | **Resolved:** Cross-lingual alignment of English concept + Sanskrit term *avyakta*. |
| `qa_18.36_0` | `mixed_to_bilingual` | *"who does Krishna address as 'Bharatarshabha'?"* | **#373 → #1** (`+372`) | **Resolved:** Bilingual passage embeds IAST vocative alongside English meaning. |
| `rom_5.8` | `mixed_to_bilingual` | *"naiva kincitkaromiti yukto manyeta tattvavit..."* | **#98 → #1** (`+97`) | **Resolved:** Diacritic-free ASCII Romanization matched to IAST/Devanagari chunk. |
| `qa_11.35_0` | `en_to_sa` | *"In Chapter 11, Verse 35, who is speaking and what is he describing?"* | **#11 → #651** (`-640`) | **Cross-Lingual Semantic / Metadata Gap:** Conversational QA prompt lacks concrete Sanskrit keywords (`sañjaya uvāca`) when matched against raw Devanagari without chapter metadata. |
| `qa_13.25_1` | `en_to_sa` | *"What does it mean to 'cross the ocean of mundane existence in the shape of death'?"* | **#106 → #667** (`-561`) | **Metaphorical / Compound Sandhi Gap:** Abstract English idiom has weak lexical overlap with the underlying Sanskrit compound wording. |
| `qa_13.17_0` | `mixed_to_bilingual` | *"what does it mean when the verse says 'the light of all lights'?"* | **#108 → #230** (`-122`) | **Lexical Distractor:** Adjacent verse `13.18` shares dense Chapter-13 *jñāna/jyotis* vocabulary and outranked `13.17`. |
| `sa_11.3` | `sa_to_en` | *"एवमेतद्यथात्थ त्वमात्मानं परमेश्वर..."* | **#6 → #89** (`-83`) | **Near-Duplicate Neighbor:** Predicted `11.4`, an adjacent Chapter-11 request by Arjuna with overlapping devotional phrasing. |

**Mitigation Built Into Pipeline:** In `src/rag_demo.py`, **Hybrid Retrieval (FAISS Dense Cosine + BM25 Reciprocal Rank Fusion)** combines semantic similarity with exact lexical matching to rescue Romanized proper nouns and chapter/term queries, and the RAG synthesizer grounds answers strictly in retrieved verse IDs to avoid hallucination.

---

## 8. Challenges Encountered

1. **Preventing Verse-Level Data Leakage:** Multi-view pairs (`en_to_sa`, `qa_to_bilingual`, `ascii_to_sa`) share underlying verses; random pair splitting would leak test passages. Solved by chapter-stratified splitting at `verse_id` granularity.
2. **In-Batch False Negatives:** Multi-task pairs sharing a verse or identical passage text can appear inside the same MNRL batch. Enforced `BatchSamplers.NO_DUPLICATES` in `SentenceTransformerTrainer`.
3. **Near-Paraphrase False Negatives in Hard Mining:** Unfiltered semantic mining selects closely related Gita verses as negatives, hurting recall. Mitigated with the `sim < pos_sim - 0.05` safety margin in `mine_semantic_hard_negatives()`.
4. **E5 Asymmetric Prefix Sensitivity:** Omitting `"query: "` or `"passage: "` severely degrades E5 retrieval quality; centralized inside `format_for_model()` across training, evaluation, and FAISS indexing.
5. **Query-Style Mismatch (`en_to_sa` vs. `mixed_to_bilingual`):** Pure English QA questions often ask meta-questions (*"who is speaking?"*) that do not appear literally in Devanagari text, explaining why `mixed_to_bilingual` (`74.7%` R@1) substantially outperforms raw `en_to_sa` (`36.4%` R@1).

---

## 9. What We Would Improve With More Time

1. **Two-Stage Retrieve + Cross-Encoder Reranking:** Use fine-tuned `multilingual-e5-small` for fast top-20 FAISS + BM25 RRF candidate generation, then rerank with a multilingual cross-encoder (e.g., `BAAI/bge-reranker-v2-m3`) to resolve adjacent-verse distractors like `13.17` vs. `13.18` and `11.3` vs. `11.4`.
2. **Sanskrit *Sandhi* Splitting & Morphological Lemmatization:** Apply a Sanskrit *sandhi* splitter prior to BM25 and dense encoding to break long compounds into root stems, lowering Devanagari fertility (`3.43 → ~2.0`) and improving `en_to_sa` alignment.
3. **Larger & Broader Corpus + LLM Query Rewriting:** Expand beyond the 701 Gita verses to the Upanishads, GRETIL, and OPUS Sanskrit–English parallel corpora, and generate synthetic paraphrase/metadata-aware queries so conversational questions (*"who is speaking in 11.35?"*) carry explicit context.
4. **Metadata-Aware Indexing & Matryoshka/Quantized Deployment:** Prepend speaker/chapter metadata to dense passages (`Speaker: Sanjaya | Chapter 11`) and explore Matryoshka Representation Learning (MRL `384 → 128` dims) or `int8` FAISS scalar quantization for 3–4× smaller production indices.
5. **LLM-Powered Abstractive Answer Verification:** Replace the extractive grounded synthesizer in `src/rag_demo.py` with a small instruction-tuned model constrained by citation checks (`[BG X.Y]`) and faithfulness scoring.

---

### Interactive Evaluation Showcase

To inspect all experiment outputs, charts, and retrieval results interactively:

- **Live Dashboard:** https://sanskrit-rag-immerse.netlify.app/
- **Includes:** Full held-out benchmarks, tokenizer fertility breakdown, training curves, 2D PCA alignment plot, before-vs-after rank shifts, failure analysis, and an interactive Sanskrit–English & Hybrid search playground across all 701 verses.
