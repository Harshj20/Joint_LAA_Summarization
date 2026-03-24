"""
experiment_trainer
==================
Unified experiment trainer for structured prediction with Small Language Models.

Supports:
  - Encoder-only classification with Linear / MLP / LAA / MultiHeadLAA / EncoderInitLAA heads
  - Encoder-decoder structured output with Direct / Linear / LinearMLP / LAA / MultiHeadLAA / EncoderInitLAA heads

Quick start::

    from experiment_trainer import ExperimentConfig, ExperimentModel, ExperimentTrainer

    cfg = ExperimentConfig.from_yaml("configs/bert_laa_classification.yaml")
    model = ExperimentModel.from_config(cfg)
    trainer = ExperimentTrainer.from_config(model, cfg, train_dataset=..., eval_dataset=...)
    trainer.train()
"""

from experiment_trainer.config import (
    ExperimentConfig,
    BackboneConfig,
    ClassifierHeadConfig,
    Seq2SeqHeadConfig,
    TrainingConfig,
    DataConfig,
    PeftConfig,
)
from experiment_trainer.modeling.model import ExperimentModel
from experiment_trainer.trainer import ExperimentTrainer
from experiment_trainer.metrics import compute_metrics

__all__ = [
    "ExperimentConfig",
    "BackboneConfig",
    "ClassifierHeadConfig",
    "Seq2SeqHeadConfig",
    "TrainingConfig",
    "DataConfig",
    "PeftConfig",
    "ExperimentModel",
    "ExperimentTrainer",
    "compute_metrics",
]
