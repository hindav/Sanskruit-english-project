"""Central configuration for Sanskrit-English multilingual retrieval experiments."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import List


@dataclass
class ProjectConfig:
    """Configuration for dataset preparation, training, evaluation, and RAG."""

    # Reproducibility
    seed: int = 42

    # Datasets
    verse_dataset_id: str = "JDhruv14/Bhagavad-Gita_Dataset"
    qa_dataset_id: str = "JDhruv14/Bhagavad-Gita-QA"

    # Verse-level split ratios (stratified by chapter to avoid leakage)
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15

    # Models
    english_baseline_model: str = "BAAI/bge-small-en-v1.5"
    multilingual_base_model: str = "intfloat/multilingual-e5-small"
    # Optional secondary multilingual candidate for comparison
    secondary_multilingual_model: str = "Alibaba-NLP/gte-multilingual-base"

    # E5 asymmetric prefixes
    e5_query_prefix: str = "query: "
    e5_passage_prefix: str = "passage: "

    # Training hyperparameters (tuned for Google Colab T4 16GB GPU)
    max_seq_length: int = 256
    num_train_epochs: int = 4
    train_batch_size: int = 32
    eval_batch_size: int = 64
    gradient_accumulation_steps: int = 1
    learning_rate: float = 2e-5
    warmup_ratio: float = 0.1
    weight_decay: float = 0.01
    fp16: bool = True

    # Hard negative mining settings
    bm25_negatives_per_query: int = 3
    semantic_negatives_per_query: int = 2
    # Safety margin below positive similarity to reduce false-negative mining
    false_negative_sim_margin: float = 0.05

    # Paths
    root_dir: Path = field(default_factory=lambda: Path("."))
    data_dir: Path = field(default_factory=lambda: Path("data/processed"))
    output_dir: Path = field(default_factory=lambda: Path("outputs"))
    models_dir: Path = field(default_factory=lambda: Path("outputs/models"))
    metrics_dir: Path = field(default_factory=lambda: Path("outputs/metrics"))
    plots_dir: Path = field(default_factory=lambda: Path("outputs/plots"))

    # Retrieval evaluation cutoffs
    eval_k_values: List[int] = field(default_factory=lambda: [1, 5, 10])

    def ensure_dirs(self) -> None:
        """Create required output and data directories if missing."""
        for path in [
            self.data_dir,
            self.output_dir,
            self.models_dir,
            self.metrics_dir,
            self.plots_dir,
        ]:
            path.mkdir(parents=True, exist_ok=True)
