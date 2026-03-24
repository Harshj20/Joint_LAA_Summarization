"""
run_seq2seq.py — End-to-end seq2seq training script.

Usage:
    python scripts/run_seq2seq.py --config configs/t5_laa_seq2seq.yaml

Supports all seq2seq head types:
    direct, linear, linear_mlp, laa, multi_head_laa, enc_init_laa
"""

from __future__ import annotations

import argparse
import logging

from datasets import load_dataset
from transformers import AutoTokenizer

from experiment_trainer.config import ExperimentConfig
from experiment_trainer.data.collator import ExperimentDataset, Seq2SeqCollator
from experiment_trainer.metrics import make_hf_compute_metrics
from experiment_trainer.modeling.model import ExperimentModel
from experiment_trainer.trainer import ExperimentTrainer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
logger = logging.getLogger(__name__)


def main(args: argparse.Namespace) -> None:
    logger.info("Loading config from %s", args.config)
    cfg = ExperimentConfig.from_yaml(args.config)

    # Tokenizer — use backbone tokenizer; for mismatched enc-dec share the same
    tok_path = cfg.backbone.tokenizer_name_or_path or cfg.backbone.model_name_or_path
    tokenizer = AutoTokenizer.from_pretrained(tok_path)

    # Load dataset
    data_cfg = cfg.data
    if data_cfg.dataset_name:
        raw = load_dataset(data_cfg.dataset_name, data_cfg.dataset_config_name)
    else:
        raw = load_dataset(
            "json",
            data_files={
                "train": data_cfg.train_file,
                "validation": data_cfg.validation_file,
            },
        )

    train_ds = ExperimentDataset.from_config(raw["train"], tokenizer, cfg.task_type, data_cfg)
    eval_ds = ExperimentDataset.from_config(
        raw.get("validation", raw.get("test", raw["train"])),
        tokenizer,
        cfg.task_type,
        data_cfg,
    )

    # Model
    logger.info("Building seq2seq model with head_type=%s", cfg.head.head_type)
    model = ExperimentModel.from_config(cfg, tokenizer=tokenizer)

    # Collator
    collator = Seq2SeqCollator(
        tokenizer=tokenizer,
        max_source_length=data_cfg.max_source_length,
        max_target_length=data_cfg.max_target_length,
    )

    # Metrics (ROUGE only in main loop; BERTScore can be run post-hoc)
    compute_metrics = make_hf_compute_metrics(
        task_type="seq2seq",
        tokenizer=tokenizer,
        lang="en",
    )

    # Trainer
    trainer = ExperimentTrainer.from_config(
        model=model,
        config=cfg,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=collator,
        tokenizer=tokenizer,
        compute_metrics=compute_metrics,
    )

    logger.info("Starting training…")
    trainer.train(resume_from_checkpoint=cfg.training.resume_from_checkpoint)

    # Evaluation
    logger.info("Running final evaluation…")
    metrics = trainer.evaluate()
    logger.info("Eval metrics: %s", metrics)

    # Save
    logger.info("Saving model to %s", cfg.training.output_dir)
    model.save_pretrained(cfg.training.output_dir)
    tokenizer.save_pretrained(cfg.training.output_dir)

    # Log final ROUGE
    for key, val in metrics.items():
        if "rouge" in key.lower():
            logger.info("  %s = %.4f", key, val)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run seq2seq experiment.")
    parser.add_argument("--config", required=True, help="Path to ExperimentConfig YAML.")
    main(parser.parse_args())
