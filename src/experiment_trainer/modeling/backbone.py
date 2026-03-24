"""
Backbone wrapper with configurable layer-hook extraction.

Uses nn.Module.register_forward_hook to capture hidden states at any
transformer layer without modifying the backbone's forward signature.

Supported architectures:
  - Any encoder-only model (BERT, RoBERTa, DeBERTa, ELECTRA, …)
  - Encoder part of any encoder-decoder model (T5, BART, mBART, …)
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
from transformers import (
    AutoConfig,
    AutoModel,
    PreTrainedModel,
    T5EncoderModel,
)

logger = logging.getLogger(__name__)

try:
    from peft import LoraConfig, TaskType, get_peft_model

    PEFT_AVAILABLE = True
except ImportError:
    PEFT_AVAILABLE = False


# ---------------------------------------------------------------------------
# Internal hook container
# ---------------------------------------------------------------------------


class _HookStore:
    """Thread-safe container for a single forward hook output."""

    def __init__(self) -> None:
        self.hidden_states: Optional[torch.Tensor] = None

    def hook_fn(
        self,
        module: nn.Module,
        inputs: Tuple[Any, ...],
        outputs: Any,
    ) -> None:
        """Registered as a forward hook on a transformer layer."""
        # Most HF layers return (hidden_state, ...) or a dataclass with
        # .last_hidden_state. We always want the first tensor element.
        if isinstance(outputs, torch.Tensor):
            self.hidden_states = outputs
        elif isinstance(outputs, (tuple, list)):
            self.hidden_states = outputs[0]
        elif hasattr(outputs, "last_hidden_state"):
            self.hidden_states = outputs.last_hidden_state
        else:
            # Fallback: try attributes typically found on HF outputs
            for attr in ("hidden_states", "output"):
                if hasattr(outputs, attr):
                    val = getattr(outputs, attr)
                    if isinstance(val, torch.Tensor):
                        self.hidden_states = val
                        break

    def clear(self) -> None:
        self.hidden_states = None


# ---------------------------------------------------------------------------
# Public BackboneWrapper
# ---------------------------------------------------------------------------


class BackboneWrapper(nn.Module):
    """
    Unified wrapper for any HuggingFace encoder.

    Uses ``nn.Module.register_forward_hook`` to extract hidden states at a
    configurable layer index without touching the backbone's forward method.

    Parameters
    ----------
    config : experiment_trainer.config.BackboneConfig
        Full backbone configuration.

    Attributes
    ----------
    hidden_size : int
        Output dimensionality of the backbone encoder.

    Example
    -------
    ::

        from experiment_trainer.config import BackboneConfig
        from experiment_trainer.modeling.backbone import BackboneWrapper

        cfg = BackboneConfig(
            model_name_or_path="bert-base-uncased",
            source="encoder_only",
            layer_index=-1,   # last encoder layer
        )
        wrapper = BackboneWrapper(cfg)
        out = wrapper(input_ids, attention_mask)
        print(out["hidden_states"].shape)   # [B, L, 768]
    """

    def __init__(self, config: Any) -> None:
        super().__init__()
        self._config = config
        self._hook_store = _HookStore()
        self._hook_handle: Optional[Any] = None

        # Load the actual encoder nn.Module
        self.encoder: PreTrainedModel = self._load_encoder()
        self._hidden_size: Optional[int] = self._infer_hidden_size()

        # Register the layer hook
        self._register_layer_hook(config.layer_index)

        # Freeze / PEFT
        if config.freeze:
            self._freeze()
        if config.use_peft:
            self._apply_peft()

    # ------------------------------------------------------------------
    # Loading helpers
    # ------------------------------------------------------------------

    def _load_encoder(self) -> PreTrainedModel:
        model_name = self._config.model_name_or_path

        if self._config.source == "encoder_only":
            logger.info("Loading encoder-only backbone: %s", model_name)
            return AutoModel.from_pretrained(model_name)
        elif self._config.source == "encoder_decoder":
            return self._load_enc_from_enc_dec(model_name)
        else:
            raise ValueError(f"Unknown backbone source: {self._config.source!r}")

    def _load_enc_from_enc_dec(self, model_name: str) -> PreTrainedModel:
        """Extract just the encoder from a seq2seq model."""
        hf_cfg = AutoConfig.from_pretrained(model_name)

        # T5 family → dedicated T5EncoderModel is cleaner
        if "t5" in hf_cfg.model_type.lower():
            logger.info("Loading T5EncoderModel from: %s", model_name)
            return T5EncoderModel.from_pretrained(model_name)

        # BART, mBART, PEGASUS, …
        logger.info(
            "Loading encoder from encoder-decoder model (type=%s): %s",
            hf_cfg.model_type,
            model_name,
        )
        from transformers import AutoModelForSeq2SeqLM

        full_model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
        encoder = full_model.get_encoder()
        # Attach config so _infer_hidden_size can find d_model
        if not hasattr(encoder, "config"):
            encoder.config = full_model.config  # type: ignore[attr-defined]
        return encoder

    # ------------------------------------------------------------------
    # Hidden size inference
    # ------------------------------------------------------------------

    def _infer_hidden_size(self) -> int:
        enc_cfg = getattr(self.encoder, "config", None)
        if enc_cfg is None:
            raise RuntimeError("Encoder has no .config; cannot infer hidden_size.")
        for attr in ("hidden_size", "d_model"):
            if hasattr(enc_cfg, attr):
                return int(getattr(enc_cfg, attr))
        raise RuntimeError(
            f"Cannot infer hidden_size from encoder config: {enc_cfg}"
        )

    @property
    def hidden_size(self) -> int:
        """Dimensionality of the encoder's hidden representations."""
        return self._hidden_size  # type: ignore[return-value]

    # ------------------------------------------------------------------
    # Layer hook registration
    # ------------------------------------------------------------------

    def _get_layer_list(self) -> Optional[nn.ModuleList]:
        """
        Heuristically locate the list of transformer layers inside the encoder.

        Traverses the module name hierarchy looking for common patterns:
        ``encoder.layer``, ``encoder.block``, ``layers``, ``h``, ``blocks``.
        """
        search_order = [
            # (parent attr, child attr)
            ("encoder", "layer"),
            ("encoder", "block"),
            ("encoder", "layers"),
            ("transformer", "layer"),
            ("transformer", "h"),
            ("model", "layers"),
            ("model", "encoder"),
        ]
        enc = self.encoder
        for parent_attr, child_attr in search_order:
            parent = getattr(enc, parent_attr, None)
            if parent is not None:
                child = getattr(parent, child_attr, None)
                if isinstance(child, nn.ModuleList) and len(child) > 0:
                    return child
        # Fallback: look directly on encoder
        for attr in ("layer", "block", "layers", "h", "blocks"):
            child = getattr(enc, attr, None)
            if isinstance(child, nn.ModuleList) and len(child) > 0:
                return child
        return None

    def _register_layer_hook(self, layer_index: int) -> None:
        """Register a forward hook on the target transformer layer."""
        layers = self._get_layer_list()
        if layers is None:
            logger.warning(
                "Could not find transformer layer list in encoder %s. "
                "Hook will not be registered; falling back to last_hidden_state.",
                type(self.encoder).__name__,
            )
            return

        target_layer = layers[layer_index]  # supports negative indexing
        self._hook_handle = target_layer.register_forward_hook(
            self._hook_store.hook_fn
        )
        logger.debug(
            "Registered hidden-state hook on %s layer[%d].",
            type(self.encoder).__name__,
            layer_index,
        )

    # ------------------------------------------------------------------
    # Freeze / PEFT
    # ------------------------------------------------------------------

    def _freeze(self) -> None:
        for p in self.encoder.parameters():
            p.requires_grad = False
        logger.info("Backbone frozen (no gradient updates).")

    def _apply_peft(self) -> None:
        if not PEFT_AVAILABLE:
            raise ImportError(
                "peft is not installed. Run: pip install peft"
            )
        peft_cfg = self._config.peft_config
        lora_cfg = LoraConfig(
            task_type=TaskType.FEATURE_EXTRACTION,
            inference_mode=False,
            r=peft_cfg.r,
            lora_alpha=peft_cfg.lora_alpha,
            lora_dropout=peft_cfg.lora_dropout,
            target_modules=peft_cfg.target_modules,
            bias=peft_cfg.bias,
        )
        self.encoder = get_peft_model(self.encoder, lora_cfg)
        self.encoder.print_trainable_parameters()

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        **kwargs: Any,
    ) -> Dict[str, torch.Tensor]:
        """
        Run the backbone encoder and return hidden states.

        Parameters
        ----------
        input_ids : torch.Tensor
            Shape ``[B, L]``.
        attention_mask : torch.Tensor, optional
            Shape ``[B, L]``. Ones where tokens are real, zeros for padding.

        Returns
        -------
        dict with keys:
            ``hidden_states``   — ``[B, L, D]`` from the hooked layer (or last layer).
            ``attention_mask``  — ``[B, L]`` passed through for downstream use.
            ``pooler_output``   — ``[B, D]`` CLS pooler output when available, else None.
        """
        self._hook_store.clear()

        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=False,
            **kwargs,
        )

        # Prefer hook-captured states; fall back to last_hidden_state
        if self._hook_store.hidden_states is not None:
            hidden_states = self._hook_store.hidden_states
        elif hasattr(outputs, "last_hidden_state"):
            hidden_states = outputs.last_hidden_state
        elif isinstance(outputs, (tuple, list)):
            hidden_states = outputs[0]
        else:
            raise RuntimeError(
                "Could not determine hidden states from backbone output."
            )

        pooler_output: Optional[torch.Tensor] = getattr(
            outputs, "pooler_output", None
        )

        return {
            "hidden_states": hidden_states,
            "attention_mask": attention_mask,
            "pooler_output": pooler_output,
        }

    def remove_hook(self) -> None:
        """Deregister the forward hook (call before serialization if needed)."""
        if self._hook_handle is not None:
            self._hook_handle.remove()
            self._hook_handle = None

    def __del__(self) -> None:
        self.remove_hook()
