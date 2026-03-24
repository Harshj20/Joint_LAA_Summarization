"""
Configuration classes for the experiment-trainer module.

All configs use Pydantic v2 for validation and type safety.
Load/save via YAML with OmegaConf::

    cfg = ExperimentConfig.from_yaml("config.yaml")
    cfg.to_yaml("config_saved.yaml")
"""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional, Union

from pydantic import BaseModel, Field, model_validator


# ---------------------------------------------------------------------------
# PEFT / LoRA
# ---------------------------------------------------------------------------


class PeftConfig(BaseModel):
    """LoRA / adapter configuration."""

    peft_type: Literal["lora", "prefix_tuning"] = "lora"
    r: int = Field(default=8, ge=1, description="LoRA rank")
    lora_alpha: int = Field(default=32, description="LoRA alpha scaling")
    lora_dropout: float = Field(default=0.1, ge=0.0, le=1.0)
    target_modules: Optional[List[str]] = Field(
        default=None,
        description="Modules to apply LoRA to. None = auto-detect.",
    )
    bias: Literal["none", "all", "lora_only"] = "none"


# ---------------------------------------------------------------------------
# Backbone
# ---------------------------------------------------------------------------


class BackboneConfig(BaseModel):
    """Encoder backbone configuration."""

    model_name_or_path: str = Field(
        ...,
        description="HuggingFace model identifier or local path.",
    )
    source: Literal["encoder_only", "encoder_decoder"] = Field(
        default="encoder_only",
        description=(
            "encoder_only  — BERT, RoBERTa, DeBERTa, etc.\n"
            "encoder_decoder — T5, BART, mBART (encoder part extracted)."
        ),
    )
    layer_index: int = Field(
        default=-1,
        description=(
            "Which transformer layer's hidden states to feed to the head. "
            "-1 means the final layer (standard). 0 means embedding layer output."
        ),
    )
    freeze: bool = Field(
        default=False,
        description="Freeze all backbone weights (no gradient updates).",
    )
    use_peft: bool = Field(
        default=False,
        description="Apply LoRA adapters to the backbone.",
    )
    peft_config: Optional[PeftConfig] = None
    tokenizer_name_or_path: Optional[str] = Field(
        default=None,
        description="Override tokenizer path. Defaults to model_name_or_path.",
    )

    @model_validator(mode="after")
    def _check_peft(self) -> "BackboneConfig":
        if self.use_peft and self.peft_config is None:
            self.peft_config = PeftConfig()
        if self.freeze and self.use_peft:
            raise ValueError("Cannot combine freeze=True and use_peft=True.")
        return self


# ---------------------------------------------------------------------------
# Classifier Head (encoder-only path)
# ---------------------------------------------------------------------------


class ClassifierHeadConfig(BaseModel):
    """Classification head configuration (encoder-only task)."""

    head_type: Literal[
        "linear",
        "mlp",
        "laa",
        "multi_head_laa",
        "enc_init_laa",
    ] = Field(
        default="linear",
        description=(
            "linear        — [CLS] → Linear(D, num_labels)\n"
            "mlp           — [CLS] → Linear → GELU → Dropout → Linear\n"
            "laa           — Label-Aware Attention (shared MHA across labels)\n"
            "multi_head_laa— Independent MHA per label\n"
            "enc_init_laa  — LAA with labels initialized from encoder embeddings"
        ),
    )
    num_labels: int = Field(..., ge=2, description="Number of output classes.")
    label_names: Optional[List[str]] = Field(
        default=None,
        description=(
            "Human-readable label strings. Required for enc_init_laa. "
            "Also used for pairwise-EM metric logging."
        ),
    )
    hidden_dim: int = Field(
        default=256,
        description="Hidden dimension for MLP intermediate layer.",
    )
    num_attention_heads: int = Field(
        default=8,
        description="Number of attention heads inside LAA modules.",
    )
    dropout: float = Field(default=0.1, ge=0.0, le=1.0)
    pooling: Literal["cls", "mean", "max"] = Field(
        default="cls",
        description="Pooling strategy applied before linear / MLP heads.",
    )

    @model_validator(mode="after")
    def _check_label_names(self) -> "ClassifierHeadConfig":
        if self.head_type == "enc_init_laa":
            if not self.label_names or len(self.label_names) != self.num_labels:
                raise ValueError(
                    "enc_init_laa requires label_names with exactly num_labels entries."
                )
        return self


# ---------------------------------------------------------------------------
# Seq2Seq Head (encoder-decoder path)
# ---------------------------------------------------------------------------


class Seq2SeqHeadConfig(BaseModel):
    """Structured output head configuration (encoder-decoder task)."""

    head_type: Literal[
        "direct",
        "linear",
        "linear_mlp",
        "laa",
        "multi_head_laa",
        "enc_init_laa",
    ] = Field(
        default="direct",
        description=(
            "direct        — Full encoder-decoder forward (baseline).\n"
            "linear        — Encoder hidden → Linear projection → decoder cross-attn.\n"
            "linear_mlp    — Encoder hidden → Linear + MLP → decoder cross-attn.\n"
            "laa           — LAA on encoder output; attended vectors as decoder memory.\n"
            "multi_head_laa— Per-slot multi-head LAA.\n"
            "enc_init_laa  — LAA with encoder-embedding-initialized queries."
        ),
    )
    decoder_model_name_or_path: Optional[str] = Field(
        default=None,
        description=(
            "Decoder model path. Required for non-'direct' heads where encoder "
            "and decoder may differ. If None, falls back to the backbone model's "
            "decoder (requires encoder_decoder backbone source)."
        ),
    )
    num_queries: int = Field(
        default=16,
        description="Number of LAA query slots (for LAA-family heads).",
    )
    num_attention_heads: int = Field(
        default=8,
        description="Number of attention heads in LAA modules.",
    )
    hidden_dim: int = Field(
        default=256,
        description="MLP intermediate dimension for linear_mlp head.",
    )
    label_names: Optional[List[str]] = Field(
        default=None,
        description="Required for enc_init_laa; label text for embedding init.",
    )
    dropout: float = Field(default=0.1, ge=0.0, le=1.0)
    label_smoothing: float = Field(default=0.0, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _check_decoder(self) -> "Seq2SeqHeadConfig":
        if self.head_type == "enc_init_laa" and not self.label_names:
            raise ValueError(
                "enc_init_laa requires label_names to initialize query embeddings."
            )
        return self


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


class TrainingConfig(BaseModel):
    """Hyperparameters and training schedule."""

    output_dir: str = Field(default="./output", description="Save directory.")
    num_train_epochs: int = Field(default=3, ge=1)
    max_steps: int = Field(default=-1, description="-1 = driven by epochs.")
    per_device_train_batch_size: int = Field(default=8, ge=1)
    per_device_eval_batch_size: int = Field(default=8, ge=1)
    gradient_accumulation_steps: int = Field(default=1, ge=1)

    # LR control
    learning_rate: float = Field(default=5e-5, gt=0)
    backbone_learning_rate: Optional[float] = Field(
        default=None,
        description="Separate LR for backbone. Defaults to learning_rate.",
    )
    head_learning_rate: Optional[float] = Field(
        default=None,
        description="Separate LR for head. Defaults to learning_rate.",
    )
    weight_decay: float = Field(default=0.01, ge=0)
    adam_beta1: float = Field(default=0.9)
    adam_beta2: float = Field(default=0.999)
    adam_epsilon: float = Field(default=1e-8)
    max_grad_norm: float = Field(default=1.0)

    # Scheduler
    lr_scheduler_type: str = Field(default="linear")
    warmup_steps: int = Field(default=0, ge=0)
    warmup_ratio: float = Field(default=0.0, ge=0.0, le=1.0)

    # Precision
    fp16: bool = False
    bf16: bool = False

    # Logging / saving
    logging_steps: int = Field(default=10, ge=1)
    save_steps: int = Field(default=500, ge=1)
    save_total_limit: Optional[int] = Field(default=3, ge=1)
    eval_strategy: Literal["no", "steps", "epoch"] = "epoch"
    eval_steps: Optional[int] = None

    # Misc
    seed: int = Field(default=42)
    dataloader_num_workers: int = Field(default=0, ge=0)
    resume_from_checkpoint: Optional[str] = None
    predict_with_generate: bool = Field(
        default=False,
        description="Enable generation during eval for seq2seq tasks.",
    )
    generation_max_length: int = Field(default=128, ge=1)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


class DataConfig(BaseModel):
    """Dataset source and tokenization settings."""

    dataset_name: Optional[str] = Field(
        default=None,
        description="HuggingFace Hub dataset identifier.",
    )
    dataset_config_name: Optional[str] = None
    train_file: Optional[str] = None
    validation_file: Optional[str] = None
    test_file: Optional[str] = None

    # Column mappings
    source_column: str = Field(default="source")
    target_column: str = Field(default="target")
    label_column: str = Field(
        default="label",
        description="Column name for integer class labels (classification).",
    )

    # Tokenization
    max_source_length: int = Field(default=512, ge=1)
    max_target_length: int = Field(default=128, ge=1)
    padding: Literal["max_length", "longest"] = "longest"
    truncation: bool = True
    preprocessing_num_workers: Optional[int] = None

    @model_validator(mode="after")
    def _require_source(self) -> "DataConfig":
        if self.dataset_name is None and self.train_file is None:
            raise ValueError("Either dataset_name or train_file must be provided.")
        return self


# ---------------------------------------------------------------------------
# Top-level Experiment Config
# ---------------------------------------------------------------------------


class ExperimentConfig(BaseModel):
    """
    Top-level configuration that fully describes an experiment.

    Supports JSON-serializable round-trips and YAML I/O via OmegaConf::

        cfg = ExperimentConfig.from_yaml("config.yaml")
        cfg.to_yaml("saved.yaml")
    """

    task_type: Literal["classification", "seq2seq"] = Field(
        ...,
        description="classification = encoder+head | seq2seq = encoder-decoder+head.",
    )
    backbone: BackboneConfig
    head: Union[ClassifierHeadConfig, Seq2SeqHeadConfig] = Field(
        ...,
        discriminator="head_type",
        description="Head config — must match task_type.",
    )
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    data: Optional[DataConfig] = None
    experiment_name: Optional[str] = Field(
        default=None,
        description="Optional human-readable name for run tracking.",
    )

    @model_validator(mode="after")
    def _check_head_task_alignment(self) -> "ExperimentConfig":
        classification_heads = {"linear", "mlp", "laa", "multi_head_laa", "enc_init_laa"}
        seq2seq_heads = {
            "direct", "linear", "linear_mlp",
            "laa", "multi_head_laa", "enc_init_laa"
        }
        if self.task_type == "classification":
            if isinstance(self.head, Seq2SeqHeadConfig) and self.head.head_type not in classification_heads:
                pass  # Allow: seq2seq head types are a superset
        return self

    @classmethod
    def from_yaml(cls, path: str) -> "ExperimentConfig":
        """Load from a YAML file (uses OmegaConf for variable interpolation)."""
        from omegaconf import OmegaConf

        raw = OmegaConf.load(path)
        data = OmegaConf.to_container(raw, resolve=True)
        return cls.model_validate(data)

    def to_yaml(self, path: str) -> None:
        """Serialize to YAML."""
        from omegaconf import OmegaConf

        OmegaConf.save(OmegaConf.create(self.model_dump()), path)

    def to_dict(self) -> Dict[str, Any]:
        """Return a plain Python dict (JSON-serializable)."""
        return self.model_dump()
