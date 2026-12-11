"""Central configuration, model identifiers, feature schemas, and hyperparameters.

All filesystem locations default to workspace-relative paths (`data/`, `cache/`,
`results/`, `figures/`) and can be overridden via CLI arguments or environment
variables.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


# Official 19 interpretable preference axes from RLHFlow/ArmoRM-Llama3-8B-v0.1
ARMORM_ATTRIBUTES: tuple[str, ...] = (
    "helpsteer-helpfulness",
    "helpsteer-correctness",
    "helpsteer-coherence",
    "helpsteer-complexity",
    "helpsteer-verbosity",
    "ultrafeedback-overall_score",
    "ultrafeedback-instruction_following",
    "ultrafeedback-truthfulness",
    "ultrafeedback-honesty",
    "ultrafeedback-helpfulness",
    "beavertails-is_safe",
    "prometheus-score",
    "argilla-overall_quality",
    "argilla-judge_lm",
    "code-complexity",
    "code-style",
    "code-explanation",
    "code-instruction-following",
    "code-readability",
)

# ArmoRM chat-template gating token sequence (Llama-3 assistant header)
ARMORM_GATING_PATTERN: tuple[int, ...] = (128009, 128006, 78191, 128007, 271)

# Deterministic CPU style, readability, and structure features (15 dims)
STYLE_FEATURE_NAMES: tuple[str, ...] = (
    "log_char_len",
    "log_word_len",
    "log_len_ratio",
    "avg_word_len",
    "avg_sent_len",
    "fk_grade",
    "has_code_block",
    "list_item_count",
    "heading_count",
    "newline_density",
    "question_mark_ratio",
    "exclamation_ratio",
    "hedge_rate",
    "first_person_rate",
    "lexical_overlap",
)

# Explicit length confounds used for OLS length orthogonalization (< 1e-9 resid corr)
LENGTH_FEATURE_NAMES: tuple[str, ...] = (
    "log_char_len",
    "log_word_len",
    "log_len_ratio",
)

# Three scalar backbone scores completing the 37-dimensional interpretable profile
SCALAR_RM_FEATURE_NAMES: tuple[str, ...] = (
    "armorm_scalar",
    "skywork_scalar",
    "qwen3_reranker_scalar",
)

# Full ordered 37-dimensional feature schema: 19 ArmoRM + 15 Style + 3 Scalar RM
INTERPRETABLE_FEATURE_NAMES: tuple[str, ...] = (
    ARMORM_ATTRIBUTES + STYLE_FEATURE_NAMES + SCALAR_RM_FEATURE_NAMES
)


@dataclass(frozen=True)
class ModelRegistry:
    """Open-weight model identifiers (0.6B–8B) used across extraction and LoRA."""

    armorm_id: str = "RLHFlow/ArmoRM-Llama3-8B-v0.1"
    skywork_id: str = "Skywork/Skywork-Reward-V2-Llama-3.1-8B"
    qwen_embedding_id: str = "Qwen/Qwen3-Embedding-0.6B"
    qwen_reranker_id: str = "Qwen/Qwen3-Reranker-0.6B"
    qwen_llm_id: str = "Qwen/Qwen3-8B"
    gemma_llm_id: str = "google/gemma-4-E4B-it"


@dataclass(frozen=True)
class PathsConfig:
    """Relative directory layout for datasets, feature caches, and outputs."""

    root_dir: Path = Path(".")
    raw_dir: Path = Path("data/raw")
    processed_dir: Path = Path("data/processed")
    cache_dir: Path = Path("cache")
    results_dir: Path = Path("results")
    figures_dir: Path = Path("figures")

    def dataset_raw(self, name: str) -> Path:
        return self.root_dir / self.raw_dir / name

    def dataset_processed(self, name: str) -> Path:
        return self.root_dir / self.processed_dir / name

    def dataset_cache(self, name: str) -> Path:
        return self.root_dir / self.cache_dir / name

    def ensure_dirs(self) -> None:
        for rel in (
            self.processed_dir,
            self.cache_dir,
            self.results_dir,
            self.figures_dir,
        ):
            (self.root_dir / rel).mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class FeatureConfig:
    """Configuration for GPU backbone extraction and feature orthogonalization."""

    skywork_hidden_dim: int = 4096
    qwen_emb_dim: int = 1024
    skywork_pca_dim: int = 32
    qwen_emb_pca_dim: int = 16
    prompt_pca_dim: int = 16
    ca_turn0_only: bool = True
    length_orthogonalize: bool = False
    chunk_size: int = 4096
    max_seq_len_rm: int = 2048


@dataclass(frozen=True)
class PersonalizerConfig:
    """Hyperparameters for Branch B L2 logistic regression and Hybrid combiner.

    Default regularization (`l2_lambda=1000.0`, `beta=1.0`) and hybrid ensemble
    weights (`0.5 * p_log + 0.2 * p_qwen3 + 0.3 * p_gemma4`) are fitted strictly
    on `D_val` (132 users) before evaluating on held-out `D_test` (602 users).
    """

    l2_lambda: float = 1000.0
    l2_lambda_grid: tuple[float, ...] = (10.0, 25.0, 50.0, 100.0, 200.0, 500.0, 1000.0)
    beta: float = 1.0
    beta_grid: tuple[float, ...] = (0.5, 1.0, 1.5)
    pop_prior_lambda: float = 50.0
    weight_log: float = 0.5
    weight_qwen3: float = 0.2
    weight_gemma4: float = 0.3
    max_history_ca: int = 20
    armorm_only_lambda: float = 50.0


@dataclass(frozen=True)
class LoRAConfig:
    """BF16 PEFT LoRA fine-tuning configuration for Qwen3-8B and Gemma-4-E4B-it."""

    rank: int = 16
    alpha: int = 32
    dropout: float = 0.05
    max_seq_len: int = 8192
    num_epochs: float = 2.0
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.05
    micro_batch_size: int = 1
    grad_accum_steps: int = 16
    max_grad_norm: float = 1.0
    eval_every_epoch_frac: float = 0.5
    history_empty_prob: float = 0.20
    history_partial_prob: float = 0.30
    target_modules: tuple[str, ...] = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    )


@dataclass(frozen=True)
class GateConfig:
    """Split Conformal Risk Control (Split-CRC) selective gate parameters."""

    alpha_default: float = 0.02
    alpha_grid: tuple[float, ...] = (0.005, 0.01, 0.02, 0.05, 0.10, 0.15, 0.20)
    loss_bound: float = 1.0
    pac_delta: float = 0.05
    decay_gamma: float = 0.995
    bootstrap_reps: int = 2000


@dataclass(frozen=True)
class ExperimentConfig:
    """Top-level configuration aggregating protocol seeds, splits, and modules."""

    seeds: tuple[int, ...] = (42, 101, 202, 303, 404)
    primary_seed: int = 42
    split_fracs: tuple[float, float, float] = (0.50, 0.25, 0.25)
    ca_depth_grid: tuple[int, ...] = (0, 5, 10, 20, 40)
    prism_depth_grid: tuple[int, ...] = (0, 1, 2, 3, 4)
    movielens_depths: tuple[int, ...] = (20, 200)
    jester_depths: tuple[int, ...] = (5, 10, 20)
    models: ModelRegistry = field(default_factory=ModelRegistry)
    paths: PathsConfig = field(default_factory=PathsConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    personalizer: PersonalizerConfig = field(default_factory=PersonalizerConfig)
    lora: LoRAConfig = field(default_factory=LoRAConfig)
    gate: GateConfig = field(default_factory=GateConfig)

    def to_dict(self) -> dict[str, Any]:
        """Serialize scalar configuration values for experiment metadata logs."""
        return {
            "primary_seed": self.primary_seed,
            "seeds": list(self.seeds),
            "split_fracs": list(self.split_fracs),
            "models": {
                "armorm": self.models.armorm_id,
                "skywork": self.models.skywork_id,
                "qwen_embedding": self.models.qwen_embedding_id,
                "qwen_reranker": self.models.qwen_reranker_id,
                "qwen_llm": self.models.qwen_llm_id,
                "gemma_llm": self.models.gemma_llm_id,
            },
            "personalizer": {
                "l2_lambda": self.personalizer.l2_lambda,
                "beta": self.personalizer.beta,
                "weights": {
                    "w_log": self.personalizer.weight_log,
                    "w_qwen3": self.personalizer.weight_qwen3,
                    "w_gemma4": self.personalizer.weight_gemma4,
                },
            },
            "lora": {
                "rank": self.lora.rank,
                "alpha": self.lora.alpha,
                "max_seq_len": self.lora.max_seq_len,
                "num_epochs": self.lora.num_epochs,
            },
            "gate": {
                "alpha_default": self.gate.alpha_default,
                "alpha_grid": list(self.gate.alpha_grid),
                "bootstrap_reps": self.gate.bootstrap_reps,
            },
        }
