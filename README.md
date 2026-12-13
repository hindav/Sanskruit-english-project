# Sanskrit–English Multilingual Retrieval & Mini RAG

Fine-tuning `intfloat/multilingual-e5-small` via contrastive learning (`MultipleNegativesRankingLoss` + BM25/Semantic Hard Negatives) for cross-lingual and cross-script semantic search across Sanskrit (Devanagari), IAST/ASCII Romanization, and English.

## Project Structure

```text
├── notebooks/
│   └── sanskrit_english_retrieval_colab.ipynb   # End-to-end Google Colab T4 notebook
├── src/
│   ├── config.py              # Hyperparameters, dataset IDs, and paths
│   ├── text_utils.py          # Unicode NFC normalization, Devanagari->IAST->ASCII, E5 prefixes
│   ├── metrics.py             # Recall@K, MRR@K, nDCG@K, alignment/anisotropy diagnostics, RRF
│   ├── data_prep.py           # HF dataset loading & chapter-stratified zero-leakage splitting
│   ├── hard_negatives.py      # BM25 lexical + semantic hard-negative mining w/ false-neg filter
│   ├── tokenizer_analysis.py  # Fertility, chars/token, and UNK analysis (BGE vs mE5)
│   ├── train.py               # SentenceTransformers v3 trainer (MNRL pairs, MNRL+HN, Triplet)
│   ├── evaluate.py            # Held-out test benchmarks, PCA plots, failure analysis
│   └── rag_demo.py            # FAISS IndexFlatIP + Hybrid BM25 RRF retrieval & grounded QA
├── tests/
│   └── test_pipeline.py       # Unit tests for normalization, leakage-free splits, and metrics
├── requirements.txt
├── REPORT.md                  # Technical report covering all 9 required sections
├── STEP_BY_STEP_GUIDE.md      # Detailed execution & submission walkthrough for Colab T4
└── INTERVIEW_PREP.md          # Comprehensive technical interview preparation guide
```

## Quick Start (Google Colab Free T4 GPU — Recommended)

1. Zip this workspace folder (or push it to a GitHub repository).
2. Open [notebooks/sanskrit_english_retrieval_colab.ipynb](notebooks/sanskrit_english_retrieval_colab.ipynb) in Google Colab.
3. Set **Runtime -> Change runtime type -> T4 GPU**.
4. Upload the repository zip (or `git clone` it) into `/content/` and run all cells top to bottom (~15–20 minutes total).
5. Download the generated `submission_outputs.zip` (metrics, plots, sample RAG outputs, dataset summary).


## Quick Start (CLI / Local or Colab Terminal)

```bash
pip install -r requirements.txt

# 0. Run unit tests
python -m unittest discover -s tests -v

# 1. Prepare datasets & leakage-free splits
python -m src.data_prep

# 2. Analyze tokenizer fertility (bge-small-en-v1.5 vs multilingual-e5-small)
python -m src.tokenizer_analysis

# 3. Mine BM25 + semantic hard negatives
python -m src.hard_negatives

# 4. Train models (compare MNRL pairs, MNRL + hard negatives, and Cosine Triplet)
python -m src.train --loss_mode mnrl_pairs --run_name m_e5_small_mnrl_pairs
python -m src.train --loss_mode mnrl_triplets --run_name m_e5_small_mnrl_triplets
python -m src.train --loss_mode triplet_cosine --run_name m_e5_small_triplet_cosine

# 5. Evaluate baselines & fine-tuned models on held-out test set
python -m src.evaluate --models m_e5_small_mnrl_pairs m_e5_small_mnrl_triplets m_e5_small_triplet_cosine

# 6. Run Mini RAG / Hybrid Search demo
python -m src.rag_demo --model_path outputs/models/m_e5_small_mnrl_triplets --hybrid

# 7. Export interactive dashboard JSON & launch visual website
python -m src.export_web_data
python -m web.server
# Open http://127.0.0.1:8000 in your browser (or upload submission_outputs.zip in the UI)
```
"# Sanskruit-english-project" 
