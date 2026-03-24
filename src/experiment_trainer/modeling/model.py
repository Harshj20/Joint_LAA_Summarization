"""
ExperimentModel — unified backbone + head composed model.

Supports both task types from a single ``ExperimentConfig``::

    cfg = ExperimentConfig(
        task_type="classification",
        backbone=BackboneConfig(model_name_or_path="bert-base-uncased"),
        head=ClassifierHeadConfig(head_type="laa", num_labels=3, label_names=["a","b","c"]),
        ...
    )
    model = ExperimentModel.from_config(cfg)
    out = model(input_ids, attention_mask, labels=labels)
    print(out.loss, out.logits.shape)
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


@dataclass
class ModelOutput:
    """Unified output for any ExperimentModel forward pass."""

    loss: Optional[torch.Tensor]
    logits: torch.Tensor
    hidden_states: Optional[torch.Tensor] = None
    encoder_hidden_states: Optional[torch.Tensor] = None


class ExperimentModel(nn.Module):
    """
    Unified experiment model that composes:
      - A ``BackboneWrapper`` (encoder or encoder-decoder)
      - A head (classification or seq2seq) chosen by ``ExperimentConfig``

    The model is fully serializable via ``save_pretrained`` / ``from_pretrained``.

    Parameters
    ----------
    backbone : BackboneWrapper
    head : nn.Module
    config : ExperimentConfig
        Stored for serialization.

    Example
    -------
    ::

        model = ExperimentModel.from_config(cfg)
        out = model(input_ids=ids, attention_mask=mask, labels=labels)
    """

    def __init__(
        self,
        backbone: nn.Module,
        head: nn.Module,
        config: Any,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.head = head
        self._experiment_config = config

    # ------------------------------------------------------------------
    # Factory
    # ------------------------------------------------------------------

    @classmethod
    def from_config(
        cls,
        config: Any,
        tokenizer: Optional[Any] = None,
    ) -> "ExperimentModel":
        """
        Build an ExperimentModel from an ``ExperimentConfig``.

        Parameters
        ----------
        config : ExperimentConfig
        tokenizer : optional
            Required if the head type is enc_init_laa.
        """
        from experiment_trainer.modeling.backbone import BackboneWrapper
        from experiment_trainer.modeling.heads.classification import build_classifier_head
        from experiment_trainer.modeling.heads.seq2seq import build_seq2seq_head

        # Build backbone
        backbone = BackboneWrapper(config.backbone)
        hidden_size = backbone.hidden_size

        # Get backbone word embedding (for enc_init_laa)
        backbone_embedding = _get_word_embedding(backbone.encoder)

        # Build head
        if config.task_type == "classification":
            head = build_classifier_head(
                config=config.head,
                hidden_size=hidden_size,
                backbone_embedding=backbone_embedding,
                tokenizer=tokenizer,
            )
        elif config.task_type == "seq2seq":
            decoder, full_model, decoder_hidden_size = _load_decoder(config)
            head = build_seq2seq_head(
                config=config.head,
                encoder_hidden_size=hidden_size,
                decoder=full_model or decoder,
                backbone_embedding=backbone_embedding,
                tokenizer=tokenizer,
                full_seq2seq_model=full_model,
                decoder_hidden_size=decoder_hidden_size,
            )
        else:
            raise ValueError(f"Unknown task_type: {config.task_type!r}")

        return cls(backbone=backbone, head=head, config=config)

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        decoder_input_ids: Optional[torch.Tensor] = None,
        **kwargs: Any,
    ) -> ModelOutput:
        """
        Parameters
        ----------
        input_ids : [B, L]
        attention_mask : [B, L]
        labels : [B] for classification, [B, T] for seq2seq
        decoder_input_ids : [B, T_dec] — seq2seq teacher-forcing inputs (optional)

        Returns
        -------
        ModelOutput with .loss and .logits
        """
        task = self._experiment_config.task_type

        # --- Backbone (encoder) ---
        enc_out = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            **{k: v for k, v in kwargs.items() if k not in ("token_type_ids",)},
        )
        hidden_states = enc_out["hidden_states"]      # [B, L, D]
        enc_mask = enc_out["attention_mask"]          # [B, L]

        # --- Head ---
        if task == "classification":
            logits = self.head(hidden_states, enc_mask)  # [B, num_labels]
            loss = None
            if labels is not None:
                loss = F.cross_entropy(logits, labels)
            return ModelOutput(loss=loss, logits=logits, hidden_states=hidden_states)

        elif task == "seq2seq":
            from experiment_trainer.modeling.heads.seq2seq import DirectSeq2SeqHead

            if isinstance(self.head, DirectSeq2SeqHead):
                # Direct head needs raw input_ids, not backbone hidden states
                head_out = self.head(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                    decoder_input_ids=decoder_input_ids,
                )
            else:
                head_out = self.head(
                    hidden_states=hidden_states,
                    attention_mask=enc_mask,
                    labels=labels,
                    decoder_input_ids=decoder_input_ids,
                )
            return ModelOutput(
                loss=head_out.loss,
                logits=head_out.logits,
                hidden_states=hidden_states,
                encoder_hidden_states=head_out.encoder_hidden_states,
            )
        else:
            raise ValueError(f"Unknown task_type: {task!r}")

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def save_pretrained(self, save_directory: str) -> None:
        """
        Save model weights + config to ``save_directory``.

        Saves:
        - ``pytorch_model.bin`` — state dict
        - ``experiment_config.json`` — full ExperimentConfig
        """
        os.makedirs(save_directory, exist_ok=True)
        torch.save(self.state_dict(), os.path.join(save_directory, "pytorch_model.bin"))
        config_path = os.path.join(save_directory, "experiment_config.json")
        with open(config_path, "w", encoding="utf-8") as f:
            json.dump(self._experiment_config.to_dict(), f, indent=2)
        logger.info("Model saved to %s", save_directory)

    @classmethod
    def from_pretrained(
        cls,
        load_directory: str,
        tokenizer: Optional[Any] = None,
        map_location: Optional[str] = None,
    ) -> "ExperimentModel":
        """
        Reload a model saved with ``save_pretrained``.

        Parameters
        ----------
        load_directory : str
        tokenizer : optional — needed for enc_init_laa heads
        map_location : optional — e.g. "cpu" or "cuda:0"
        """
        from experiment_trainer.config import ExperimentConfig

        config_path = os.path.join(load_directory, "experiment_config.json")
        with open(config_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        config = ExperimentConfig.model_validate(raw)

        model = cls.from_config(config, tokenizer=tokenizer)

        weights_path = os.path.join(load_directory, "pytorch_model.bin")
        state = torch.load(weights_path, map_location=map_location or "cpu", weights_only=True)
        model.load_state_dict(state, strict=False)
        logger.info("Model loaded from %s", load_directory)
        return model


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _get_word_embedding(encoder: nn.Module) -> Optional[nn.Embedding]:
    """
    Heuristically locate the word embedding layer inside an encoder.
    Returns None if not found.
    """
    search_paths = [
        # BERT / RoBERTa / DeBERTa
        "embeddings.word_embeddings",
        # T5
        "embed_tokens",
        "shared",
        # BART
        "embed_tokens",
        # Generic
        "wte",
        "word_embedding",
    ]
    for path in search_paths:
        obj = encoder
        for attr in path.split("."):
            obj = getattr(obj, attr, None)
            if obj is None:
                break
        if isinstance(obj, nn.Embedding):
            return obj
    logger.debug("Could not find word embedding in encoder %s.", type(encoder).__name__)
    return None


def _load_decoder(
    config: Any,
) -> tuple[Optional[Any], Optional[Any], Optional[int]]:
    """
    Load the decoder model from config.

    Returns
    -------
    (decoder_encoder_part, full_seq2seq_model, decoder_hidden_size)
    """
    from transformers import AutoConfig, AutoModelForSeq2SeqLM

    head_cfg = config.head

    # Direct head: reload the backbone as a full seq2seq model
    if head_cfg.head_type == "direct":
        model_name = (
            head_cfg.decoder_model_name_or_path
            or config.backbone.model_name_or_path
        )
        full = AutoModelForSeq2SeqLM.from_pretrained(model_name)
        d_cfg = AutoConfig.from_pretrained(model_name)
        d_size = getattr(d_cfg, "d_model", getattr(d_cfg, "hidden_size", None))
        return None, full, d_size

    # Other heads need a separate decoder model
    decoder_model_name = (
        head_cfg.decoder_model_name_or_path
        or config.backbone.model_name_or_path
    )
    full = AutoModelForSeq2SeqLM.from_pretrained(decoder_model_name)
    d_cfg = AutoConfig.from_pretrained(decoder_model_name)
    d_size = getattr(d_cfg, "d_model", getattr(d_cfg, "hidden_size", None))
    return None, full, d_size
