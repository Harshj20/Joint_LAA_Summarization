"""
ExperimentTrainer — HuggingFace Trainer wrapper for the experiment module.

Extends ``transformers.Trainer`` with:
  - Per-component learning rates (backbone vs head)
  - Task-aware compute_loss
  - ``from_config`` factory to build TrainingArguments from ExperimentConfig

Usage::

    from experiment_trainer import ExperimentTrainer, ExperimentConfig, ExperimentModel

    cfg = ExperimentConfig.from_yaml("configs/bert_laa.yaml")
    model = ExperimentModel.from_config(cfg)
    trainer = ExperimentTrainer.from_config(
        model=model,
        config=cfg,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        tokenizer=tokenizer,
        compute_metrics=my_metrics_fn,
    )
    trainer.train()
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Dict, Optional, Tuple, Union

import torch
from torch.utils.data import Dataset
from transformers import (
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    Trainer,
    TrainingArguments,
    PreTrainedTokenizerBase,
    EvalPrediction,
)

logger = logging.getLogger(__name__)


class ExperimentTrainer(Trainer):
    """
    Custom Trainer for ExperimentModel.

    Inherits from ``transformers.Trainer`` (not Seq2SeqTrainer) for maximum
    flexibility across classification and seq2seq tasks. Generation-based
    evaluation can be enabled by passing ``predict_with_generate=True`` in
    the training config and overriding ``prediction_step``.

    Parameters
    ----------
    model : ExperimentModel
    args : TrainingArguments
    backbone_lr : optional separate LR for backbone parameters
    head_lr : optional separate LR for head parameters
    label_smoothing : passed to cross-entropy loss (classification only)
    compute_metrics : HF-compatible metrics function
    """

    def __init__(
        self,
        model: Any,
        args: TrainingArguments,
        train_dataset: Optional[Dataset] = None,
        eval_dataset: Optional[Dataset] = None,
        data_collator: Optional[Any] = None,
        tokenizer: Optional[PreTrainedTokenizerBase] = None,
        backbone_lr: Optional[float] = None,
        head_lr: Optional[float] = None,
        label_smoothing: float = 0.0,
        compute_metrics: Optional[Callable[[EvalPrediction], Dict[str, float]]] = None,
        **kwargs: Any,
    ) -> None:
        self._backbone_lr = backbone_lr
        self._head_lr = head_lr
        self._label_smoothing = label_smoothing

        super().__init__(
            model=model,
            args=args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            data_collator=data_collator,
            tokenizer=tokenizer,
            compute_metrics=compute_metrics,
            **kwargs,
        )

    # ------------------------------------------------------------------
    # Optimizer
    # ------------------------------------------------------------------

    def create_optimizer(self) -> torch.optim.Optimizer:
        """
        Build optimizer with optional per-component learning rates.

        If ``backbone_lr`` or ``head_lr`` is set, creates two parameter groups;
        otherwise delegates to parent (standard AdamW).
        """
        if self.optimizer is not None:
            return self.optimizer

        use_split = self._backbone_lr is not None or self._head_lr is not None
        if not use_split:
            return super().create_optimizer()

        base_lr = self.args.learning_rate
        b_lr = self._backbone_lr or base_lr
        h_lr = self._head_lr or base_lr

        backbone_params, head_params, other_params = [], [], []
        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            if "backbone" in name:
                backbone_params.append(param)
            elif "head" in name:
                head_params.append(param)
            else:
                other_params.append(param)

        param_groups = [
            {"params": backbone_params, "lr": b_lr, "weight_decay": self.args.weight_decay},
            {"params": head_params, "lr": h_lr, "weight_decay": self.args.weight_decay},
            {"params": other_params, "lr": base_lr, "weight_decay": self.args.weight_decay},
        ]
        param_groups = [g for g in param_groups if len(g["params"]) > 0]

        optimizer_cls, optimizer_kwargs = Trainer.get_optimizer_cls_and_kwargs(self.args)
        optimizer_kwargs.pop("lr", None)  # remove global lr; set per-group above
        self.optimizer = optimizer_cls(param_groups, **optimizer_kwargs)
        return self.optimizer

    # ------------------------------------------------------------------
    # Loss
    # ------------------------------------------------------------------

    def compute_loss(
        self,
        model: Any,
        inputs: Dict[str, torch.Tensor],
        return_outputs: bool = False,
        num_items_in_batch: Optional[int] = None,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Any]]:
        """
        Dispatch to classification CE or seq2seq CE.

        For classification, applies optional label smoothing.
        For seq2seq, uses the model's built-in loss (already computed in head).
        """
        outputs = model(**inputs)
        loss = outputs.loss

        # Classification: re-compute with label smoothing if needed
        if (
            self._label_smoothing > 0
            and loss is None
            and "labels" in inputs
            and outputs.logits is not None
        ):
            loss = torch.nn.functional.cross_entropy(
                outputs.logits,
                inputs["labels"],
                label_smoothing=self._label_smoothing,
            )
        elif loss is None:
            raise RuntimeError(
                "Model returned no loss. Ensure labels are passed in the batch."
            )

        return (loss, outputs) if return_outputs else loss

    # ------------------------------------------------------------------
    # Factory
    # ------------------------------------------------------------------

    @classmethod
    def from_config(
        cls,
        model: Any,
        config: Any,
        train_dataset: Optional[Dataset] = None,
        eval_dataset: Optional[Dataset] = None,
        data_collator: Optional[Any] = None,
        tokenizer: Optional[PreTrainedTokenizerBase] = None,
        compute_metrics: Optional[Callable] = None,
        **kwargs: Any,
    ) -> "ExperimentTrainer":
        """
        Instantiate from an ``ExperimentConfig``.

        Parameters
        ----------
        model : ExperimentModel
        config : ExperimentConfig
        train_dataset, eval_dataset, data_collator, tokenizer : standard HF args
        compute_metrics : HF-compatible metrics function
        """
        tcfg = config.training

        training_args = TrainingArguments(
            output_dir=tcfg.output_dir,
            num_train_epochs=tcfg.num_train_epochs,
            max_steps=tcfg.max_steps,
            per_device_train_batch_size=tcfg.per_device_train_batch_size,
            per_device_eval_batch_size=tcfg.per_device_eval_batch_size,
            gradient_accumulation_steps=tcfg.gradient_accumulation_steps,
            learning_rate=tcfg.learning_rate,
            weight_decay=tcfg.weight_decay,
            adam_beta1=tcfg.adam_beta1,
            adam_beta2=tcfg.adam_beta2,
            adam_epsilon=tcfg.adam_epsilon,
            max_grad_norm=tcfg.max_grad_norm,
            lr_scheduler_type=tcfg.lr_scheduler_type,
            warmup_steps=tcfg.warmup_steps,
            warmup_ratio=tcfg.warmup_ratio,
            fp16=tcfg.fp16,
            bf16=tcfg.bf16,
            logging_steps=tcfg.logging_steps,
            save_steps=tcfg.save_steps,
            save_total_limit=tcfg.save_total_limit,
            eval_strategy=tcfg.eval_strategy,
            eval_steps=tcfg.eval_steps,
            seed=tcfg.seed,
            dataloader_num_workers=tcfg.dataloader_num_workers,
            report_to="none",
        )

        return cls(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            data_collator=data_collator,
            tokenizer=tokenizer,
            backbone_lr=tcfg.backbone_learning_rate,
            head_lr=tcfg.head_learning_rate,
            label_smoothing=0.0,  # handled in head for seq2seq; explicit for classification
            compute_metrics=compute_metrics,
            **kwargs,
        )
