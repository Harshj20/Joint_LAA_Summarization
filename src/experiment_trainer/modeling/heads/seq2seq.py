"""
Structured output (Seq2Seq) heads for encoder-decoder experiments.

All heads share a common interface::

    head(encoder_output, attention_mask, labels=None, decoder_input_ids=None)
        -> Seq2SeqHeadOutput(loss, logits, ...)

Heads implemented (baseline → LAA family):
  DirectSeq2SeqHead         — Full native encoder-decoder forward (brute-force baseline)
  LinearProjectionHead      — Encoder hidden → Linear proj → decoder cross-attn memory
  LinearMLPHead             — Encoder hidden → Linear + MLP → decoder cross-attn memory
  LAASeq2SeqHead            — LAA on encoder; attended slots as decoder memory
  MultiHeadLAASeq2SeqHead   — Per-slot independent MHA LAA
  EncoderInitLAASeq2SeqHead — LAA with encoder-embedding-initialized query slots
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Output dataclass
# ---------------------------------------------------------------------------


@dataclass
class Seq2SeqHeadOutput:
    """Unified output from all seq2seq heads."""

    loss: Optional[torch.Tensor]
    logits: torch.Tensor  # [B, T_dec, vocab_size]
    encoder_hidden_states: Optional[torch.Tensor] = None  # [B, L, D]
    decoder_hidden_states: Optional[torch.Tensor] = None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _shift_right(
    input_ids: torch.Tensor, pad_token_id: int, decoder_start_token_id: int
) -> torch.Tensor:
    """Prepare decoder_input_ids by right-shifting labels (teacher forcing)."""
    shifted = input_ids.new_zeros(input_ids.shape)
    shifted[:, 1:] = input_ids[:, :-1].clone()
    shifted[:, 0] = decoder_start_token_id
    shifted[shifted == -100] = pad_token_id
    return shifted


def _seq2seq_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    label_smoothing: float = 0.0,
) -> torch.Tensor:
    """Cross-entropy loss with optional label smoothing; ignores -100 positions."""
    vocab_size = logits.size(-1)
    loss = F.cross_entropy(
        logits.view(-1, vocab_size),
        labels.view(-1),
        ignore_index=-100,
        label_smoothing=label_smoothing,
    )
    return loss


# ---------------------------------------------------------------------------
# 1. Direct Seq2Seq (baseline brute-force)
# ---------------------------------------------------------------------------


class DirectSeq2SeqHead(nn.Module):
    """
    Baseline: runs the full pre-trained encoder-decoder model as-is.

    The encoder is used only to produce encoder_last_hidden_state which is
    passed to the decoder through standard cross-attention. No projection.

    This matches the "brute-force structured output" baseline in the blog.
    """

    def __init__(self, seq2seq_model: Any, label_smoothing: float = 0.0) -> None:
        """
        Parameters
        ----------
        seq2seq_model : transformers.AutoModelForSeq2SeqLM
            A fully initialized encoder-decoder model (T5, BART, …).
        label_smoothing : float
        """
        super().__init__()
        self.model = seq2seq_model
        self.label_smoothing = label_smoothing

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        decoder_input_ids: Optional[torch.Tensor] = None,
        **kwargs: Any,
    ) -> Seq2SeqHeadOutput:
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
            decoder_input_ids=decoder_input_ids,
            **kwargs,
        )
        return Seq2SeqHeadOutput(
            loss=outputs.loss,
            logits=outputs.logits,
            encoder_hidden_states=getattr(outputs, "encoder_last_hidden_state", None),
        )


# ---------------------------------------------------------------------------
# Helper: Memory-injection decoder base
# ---------------------------------------------------------------------------


class _MemoryInjectionHead(nn.Module):
    """
    Abstract base for heads that project encoder output to ``encoder_outputs``
    fed into a decoder.

    Sub-classes must implement ``_project(hidden_states, attention_mask)``
    returning ``(memory, memory_mask)`` where
    ``memory: [B, T_mem, D_dec]`` and ``memory_mask: [B, T_mem]``.
    """

    def __init__(self, decoder: Any, label_smoothing: float = 0.0) -> None:
        super().__init__()
        self.decoder_model = decoder
        self.label_smoothing = label_smoothing

    def _project(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        **kwargs: Any,
    ) -> Seq2SeqHeadOutput:
        memory, memory_mask = self._project(hidden_states, attention_mask)

        # decoder_model is an AutoModelForSeq2SeqLM; pass pre-computed
        # encoder hidden states via encoder_outputs argument
        from transformers.modeling_outputs import BaseModelOutput

        encoder_outputs = BaseModelOutput(last_hidden_state=memory)

        out = self.decoder_model(
            encoder_outputs=encoder_outputs,
            attention_mask=memory_mask,
            labels=labels,
            **kwargs,
        )
        return Seq2SeqHeadOutput(
            loss=out.loss,
            logits=out.logits,
            encoder_hidden_states=memory,
        )


# ---------------------------------------------------------------------------
# 2. Linear Projection Head
# ---------------------------------------------------------------------------


class LinearProjectionHead(_MemoryInjectionHead):
    """
    Encoder hidden states projected via a single linear layer then fed to
    the decoder as encoder memory. No sequence length change.

    Architecture: hidden [B,L,D_enc] → Linear(D_enc, D_dec) → memory [B,L,D_dec]
    """

    def __init__(
        self,
        encoder_hidden_size: int,
        decoder_hidden_size: int,
        decoder: Any,
        dropout: float = 0.1,
        label_smoothing: float = 0.0,
    ) -> None:
        super().__init__(decoder, label_smoothing)
        self.proj = nn.Linear(encoder_hidden_size, decoder_hidden_size)
        self.dropout = nn.Dropout(dropout)

    def _project(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        memory = self.dropout(self.proj(hidden_states))  # [B, L, D_dec]
        return memory, attention_mask


# ---------------------------------------------------------------------------
# 3. Linear + MLP Head
# ---------------------------------------------------------------------------


class LinearMLPHead(_MemoryInjectionHead):
    """
    Encoder hidden states are projected through a two-layer MLP.

    Architecture: hidden [B,L,D_enc] → Linear → GELU → Dropout → Linear → memory [B,L,D_dec]
    """

    def __init__(
        self,
        encoder_hidden_size: int,
        decoder_hidden_size: int,
        hidden_dim: int,
        decoder: Any,
        dropout: float = 0.1,
        label_smoothing: float = 0.0,
    ) -> None:
        super().__init__(decoder, label_smoothing)
        self.mlp = nn.Sequential(
            nn.Linear(encoder_hidden_size, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, decoder_hidden_size),
        )

    def _project(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        memory = self.mlp(hidden_states)  # [B, L, D_dec]
        return memory, attention_mask


# ---------------------------------------------------------------------------
# 4. LAA Seq2Seq Head (shared MHA)
# ---------------------------------------------------------------------------


class LAASeq2SeqHead(_MemoryInjectionHead):
    """
    Label-Aware Attention for structured generation.

    ``num_queries`` learnable slot vectors attend over the encoder output.
    The resulting fixed-size memory (``[B, num_queries, D_dec]``) is then
    fed to the decoder as encoder memory.

    This decouples the decoder from the raw encoder sequence length and
    allows task-specific slots to extract relevant information.
    """

    def __init__(
        self,
        encoder_hidden_size: int,
        decoder_hidden_size: int,
        num_queries: int,
        num_attention_heads: int,
        decoder: Any,
        dropout: float = 0.1,
        label_smoothing: float = 0.0,
    ) -> None:
        super().__init__(decoder, label_smoothing)
        self.num_queries = num_queries

        self.query_embs = nn.Parameter(
            torch.randn(num_queries, encoder_hidden_size) * 0.02
        )
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=encoder_hidden_size,
            num_heads=num_attention_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.proj = nn.Linear(encoder_hidden_size, decoder_hidden_size)
        self.dropout = nn.Dropout(dropout)

    def _project(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B = hidden_states.size(0)
        queries = self.query_embs.unsqueeze(0).expand(B, -1, -1)  # [B, Q, D_enc]
        key_padding_mask = attention_mask == 0

        attended, _ = self.cross_attn(
            query=queries,
            key=hidden_states,
            value=hidden_states,
            key_padding_mask=key_padding_mask,
        )  # [B, Q, D_enc]

        memory = self.proj(self.dropout(attended))  # [B, Q, D_dec]
        memory_mask = torch.ones(B, self.num_queries, dtype=torch.long, device=hidden_states.device)
        return memory, memory_mask


# ---------------------------------------------------------------------------
# 5. Multi-Head LAA Seq2Seq
# ---------------------------------------------------------------------------


class MultiHeadLAASeq2SeqHead(_MemoryInjectionHead):
    """
    Per-slot independent MHA for structured generation.

    Like LAASeq2SeqHead but each query slot has its own MHA module,
    enabling maximally independent specialization per generation slot.
    """

    def __init__(
        self,
        encoder_hidden_size: int,
        decoder_hidden_size: int,
        num_queries: int,
        num_attention_heads: int,
        decoder: Any,
        dropout: float = 0.1,
        label_smoothing: float = 0.0,
    ) -> None:
        super().__init__(decoder, label_smoothing)
        self.num_queries = num_queries

        self.query_embs = nn.ParameterList(
            [nn.Parameter(torch.randn(encoder_hidden_size) * 0.02) for _ in range(num_queries)]
        )
        self.attention_heads = nn.ModuleList(
            [
                nn.MultiheadAttention(
                    embed_dim=encoder_hidden_size,
                    num_heads=num_attention_heads,
                    dropout=dropout,
                    batch_first=True,
                )
                for _ in range(num_queries)
            ]
        )
        self.proj = nn.Linear(encoder_hidden_size, decoder_hidden_size)
        self.dropout = nn.Dropout(dropout)

    def _project(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B = hidden_states.size(0)
        key_padding_mask = attention_mask == 0

        slots = []
        for i in range(self.num_queries):
            q = self.query_embs[i].unsqueeze(0).unsqueeze(0).expand(B, 1, -1)
            attended, _ = self.attention_heads[i](
                query=q,
                key=hidden_states,
                value=hidden_states,
                key_padding_mask=key_padding_mask,
            )  # [B, 1, D_enc]
            slots.append(attended)

        memory_enc = torch.cat(slots, dim=1)  # [B, Q, D_enc]
        memory = self.proj(self.dropout(memory_enc))  # [B, Q, D_dec]
        memory_mask = torch.ones(B, self.num_queries, dtype=torch.long, device=hidden_states.device)
        return memory, memory_mask


# ---------------------------------------------------------------------------
# 6. Encoder-Initialized LAA Seq2Seq Head
# ---------------------------------------------------------------------------


class EncoderInitLAASeq2SeqHead(_MemoryInjectionHead):
    """
    LAA seq2seq head with query slots initialized from the encoder's word
    embeddings of ``label_names`` tokens.

    Provides a semantic prior for the query slots aligned with the encoder's
    representation space — analogous to EncoderInitLAAClassifierHead.
    """

    def __init__(
        self,
        encoder_hidden_size: int,
        decoder_hidden_size: int,
        num_queries: int,
        label_names: List[str],
        backbone_embedding: nn.Embedding,
        tokenizer: Any,
        num_attention_heads: int,
        decoder: Any,
        dropout: float = 0.1,
        label_smoothing: float = 0.0,
    ) -> None:
        super().__init__(decoder, label_smoothing)
        self.num_queries = num_queries

        with torch.no_grad():
            init_vecs = _build_init_vecs(
                label_names, backbone_embedding, tokenizer, encoder_hidden_size
            )
        # Pad or truncate to num_queries
        if init_vecs.size(0) < num_queries:
            pad = torch.randn(num_queries - init_vecs.size(0), encoder_hidden_size) * 0.02
            init_vecs = torch.cat([init_vecs, pad], dim=0)
        else:
            init_vecs = init_vecs[:num_queries]

        self.query_embs = nn.Parameter(init_vecs)  # [Q, D_enc]
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=encoder_hidden_size,
            num_heads=num_attention_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.proj = nn.Linear(encoder_hidden_size, decoder_hidden_size)
        self.dropout = nn.Dropout(dropout)

    def _project(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B = hidden_states.size(0)
        queries = self.query_embs.unsqueeze(0).expand(B, -1, -1)
        key_padding_mask = attention_mask == 0

        attended, _ = self.cross_attn(
            query=queries,
            key=hidden_states,
            value=hidden_states,
            key_padding_mask=key_padding_mask,
        )  # [B, Q, D_enc]

        memory = self.proj(self.dropout(attended))  # [B, Q, D_dec]
        memory_mask = torch.ones(B, self.num_queries, dtype=torch.long, device=hidden_states.device)
        return memory, memory_mask


# ---------------------------------------------------------------------------
# Shared init helper
# ---------------------------------------------------------------------------


def _build_init_vecs(
    label_names: List[str],
    embedding: nn.Embedding,
    tokenizer: Any,
    hidden_size: int,
) -> torch.Tensor:
    """Mean-pool encoder embeddings for each label name."""
    vecs = []
    for name in label_names:
        token_ids = tokenizer.encode(name, add_special_tokens=False) or [
            tokenizer.unk_token_id or 0
        ]
        ids = torch.tensor(token_ids, dtype=torch.long)
        emb = embedding(ids).mean(dim=0).detach()
        vecs.append(emb)
    mat = torch.stack(vecs, dim=0)
    if mat.size(-1) != hidden_size:
        logger.warning("Embedding dim mismatch; using random init.")
        return torch.randn(len(label_names), hidden_size) * 0.02
    return mat


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def build_seq2seq_head(
    config: Any,
    encoder_hidden_size: int,
    decoder: Any,
    backbone_embedding: Optional[nn.Embedding] = None,
    tokenizer: Optional[Any] = None,
    full_seq2seq_model: Optional[Any] = None,
    decoder_hidden_size: Optional[int] = None,
) -> nn.Module:
    """
    Factory for seq2seq heads.

    Parameters
    ----------
    config : Seq2SeqHeadConfig
    encoder_hidden_size : int
    decoder : transformers seq2seq model (for non-direct heads)
    backbone_embedding : required for enc_init_laa
    tokenizer : required for enc_init_laa
    full_seq2seq_model : required for 'direct' head type
    decoder_hidden_size : int, defaults to encoder_hidden_size
    """
    ht = config.head_type
    d_dec = decoder_hidden_size or encoder_hidden_size

    if ht == "direct":
        if full_seq2seq_model is None:
            raise ValueError("'direct' head requires full_seq2seq_model argument.")
        return DirectSeq2SeqHead(full_seq2seq_model, config.label_smoothing)

    elif ht == "linear":
        return LinearProjectionHead(
            encoder_hidden_size=encoder_hidden_size,
            decoder_hidden_size=d_dec,
            decoder=decoder,
            dropout=config.dropout,
            label_smoothing=config.label_smoothing,
        )

    elif ht == "linear_mlp":
        return LinearMLPHead(
            encoder_hidden_size=encoder_hidden_size,
            decoder_hidden_size=d_dec,
            hidden_dim=config.hidden_dim,
            decoder=decoder,
            dropout=config.dropout,
            label_smoothing=config.label_smoothing,
        )

    elif ht == "laa":
        return LAASeq2SeqHead(
            encoder_hidden_size=encoder_hidden_size,
            decoder_hidden_size=d_dec,
            num_queries=config.num_queries,
            num_attention_heads=config.num_attention_heads,
            decoder=decoder,
            dropout=config.dropout,
            label_smoothing=config.label_smoothing,
        )

    elif ht == "multi_head_laa":
        return MultiHeadLAASeq2SeqHead(
            encoder_hidden_size=encoder_hidden_size,
            decoder_hidden_size=d_dec,
            num_queries=config.num_queries,
            num_attention_heads=config.num_attention_heads,
            decoder=decoder,
            dropout=config.dropout,
            label_smoothing=config.label_smoothing,
        )

    elif ht == "enc_init_laa":
        if backbone_embedding is None or tokenizer is None:
            raise ValueError("enc_init_laa requires backbone_embedding and tokenizer.")
        if not config.label_names:
            raise ValueError("enc_init_laa requires label_names in head config.")
        return EncoderInitLAASeq2SeqHead(
            encoder_hidden_size=encoder_hidden_size,
            decoder_hidden_size=d_dec,
            num_queries=config.num_queries,
            label_names=config.label_names,
            backbone_embedding=backbone_embedding,
            tokenizer=tokenizer,
            num_attention_heads=config.num_attention_heads,
            decoder=decoder,
            dropout=config.dropout,
            label_smoothing=config.label_smoothing,
        )

    else:
        raise ValueError(f"Unknown seq2seq head type: {ht!r}")
