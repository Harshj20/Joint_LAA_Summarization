"""
Classification heads for encoder-only structured prediction experiments.

All heads share a common interface::

    head(hidden_states, attention_mask) -> logits  # [B, num_labels]

Heads implemented:
  LinearClassifierHead      — CLS pooling + single Linear (baseline)
  MLPClassifierHead         — CLS pooling + Linear → GELU → Dropout → Linear
  LAAClassifierHead         — Label-Aware Attention (shared MHA across labels)
  MultiHeadLAAClassifierHead— Independent MHA per label
  EncoderInitLAAClassifierHead — LAA with encoder-embedding-initialized queries
"""

from __future__ import annotations

import logging
from typing import Any, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Pooling helpers
# ---------------------------------------------------------------------------


def _pool(
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor,
    mode: str = "cls",
) -> torch.Tensor:
    """
    Pool a sequence of hidden states to a single vector per example.

    Parameters
    ----------
    hidden_states : [B, L, D]
    attention_mask : [B, L]
    mode : "cls" | "mean" | "max"
    """
    if mode == "cls":
        return hidden_states[:, 0, :]  # [B, D]
    elif mode == "mean":
        mask = attention_mask.unsqueeze(-1).float()  # [B, L, 1]
        return (hidden_states * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
    elif mode == "max":
        mask = attention_mask.unsqueeze(-1).bool()
        hs = hidden_states.masked_fill(~mask, float("-inf"))
        return hs.max(dim=1).values
    else:
        raise ValueError(f"Unknown pooling mode: {mode!r}")


# ---------------------------------------------------------------------------
# Linear Head
# ---------------------------------------------------------------------------


class LinearClassifierHead(nn.Module):
    """
    Baseline: pool the [CLS] token then project to num_labels.

    Architecture: pool([CLS]) → Dropout → Linear(D, num_labels)
    """

    def __init__(
        self,
        hidden_size: int,
        num_labels: int,
        dropout: float = 0.1,
        pooling: str = "cls",
    ) -> None:
        super().__init__()
        self.pooling = pooling
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size, num_labels)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        hidden_states : [B, L, D]
        attention_mask : [B, L]

        Returns
        -------
        logits : [B, num_labels]
        """
        pooled = _pool(hidden_states, attention_mask, self.pooling)  # [B, D]
        return self.classifier(self.dropout(pooled))


# ---------------------------------------------------------------------------
# MLP Head
# ---------------------------------------------------------------------------


class MLPClassifierHead(nn.Module):
    """
    Two-layer MLP classifier.

    Architecture: pool → Linear(D, H) → GELU → Dropout → Linear(H, num_labels)
    """

    def __init__(
        self,
        hidden_size: int,
        num_labels: int,
        hidden_dim: int = 256,
        dropout: float = 0.1,
        pooling: str = "cls",
    ) -> None:
        super().__init__()
        self.pooling = pooling
        self.net = nn.Sequential(
            nn.Linear(hidden_size, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_labels),
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        pooled = _pool(hidden_states, attention_mask, self.pooling)  # [B, D]
        return self.net(pooled)


# ---------------------------------------------------------------------------
# LAA Head (shared MHA)
# ---------------------------------------------------------------------------


class LAAClassifierHead(nn.Module):
    """
    Label-Aware Attention (LAA) classifier.

    Each label has a learnable query embedding. All labels share a single
    ``nn.MultiheadAttention`` module. Each attended query is then passed through
    a linear layer to produce a per-label scalar logit.

    This avoids forcing the model to learn an arbitrary label ordering and
    instead leverages semantic attention as the learning signal.

    Architecture::

        label_embs [num_labels, D]   (learnable)
            └─ MHA(Q=label_embs, K=hidden_states, V=hidden_states)
            → attended [B, num_labels, D]
            → Linear(D, 1) per label
            → logits [B, num_labels]
    """

    def __init__(
        self,
        hidden_size: int,
        num_labels: int,
        num_attention_heads: int = 8,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.num_labels = num_labels

        # Learnable label query embeddings
        self.label_embs = nn.Parameter(
            torch.randn(num_labels, hidden_size) * 0.02
        )

        # Shared cross-attention: labels attend to encoder sequence
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=hidden_size,
            num_heads=num_attention_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.proj = nn.Linear(hidden_size, 1)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        hidden_states : [B, L, D]
        attention_mask : [B, L]  (1 = real token, 0 = padding)

        Returns
        -------
        logits : [B, num_labels]
        """
        B = hidden_states.size(0)

        # Expand label embeddings to batch: [B, num_labels, D]
        queries = self.label_embs.unsqueeze(0).expand(B, -1, -1)

        # Convert padding mask: MHA expects True where *ignored* (inverted)
        key_padding_mask = attention_mask == 0  # [B, L]

        attended, _ = self.cross_attn(
            query=queries,
            key=hidden_states,
            value=hidden_states,
            key_padding_mask=key_padding_mask,
        )  # [B, num_labels, D]

        attended = self.dropout(attended)
        logits = self.proj(attended).squeeze(-1)  # [B, num_labels]
        return logits


# ---------------------------------------------------------------------------
# Multi-Head LAA (independent MHA per label)
# ---------------------------------------------------------------------------


class MultiHeadLAAClassifierHead(nn.Module):
    """
    Multi-Headed Label-Aware Attention.

    Each label gets its own independent ``nn.MultiheadAttention`` module,
    enabling specialized attention patterns per class.

    Architecture::

        For each label i:
            query_i [D]  (learnable scalar → expanded as [B, 1, D])
            MHA_i(Q=query_i, K=hidden_states, V=hidden_states)
            → attended_i [B, 1, D]
            → Linear_i(D, 1) → logit_i [B, 1]
        stack → logits [B, num_labels]
    """

    def __init__(
        self,
        hidden_size: int,
        num_labels: int,
        num_attention_heads: int = 8,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.num_labels = num_labels

        # Per-label query embeddings
        self.label_embs = nn.ParameterList(
            [nn.Parameter(torch.randn(hidden_size) * 0.02) for _ in range(num_labels)]
        )
        # Per-label attention modules
        self.attention_heads = nn.ModuleList(
            [
                nn.MultiheadAttention(
                    embed_dim=hidden_size,
                    num_heads=num_attention_heads,
                    dropout=dropout,
                    batch_first=True,
                )
                for _ in range(num_labels)
            ]
        )
        self.dropout = nn.Dropout(dropout)
        # Per-label projection to scalar
        self.projections = nn.ModuleList(
            [nn.Linear(hidden_size, 1) for _ in range(num_labels)]
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        B = hidden_states.size(0)
        key_padding_mask = attention_mask == 0  # [B, L]

        logit_list = []
        for i in range(self.num_labels):
            # [B, 1, D]
            q = self.label_embs[i].unsqueeze(0).unsqueeze(0).expand(B, 1, -1)
            attn_out, _ = self.attention_heads[i](
                query=q,
                key=hidden_states,
                value=hidden_states,
                key_padding_mask=key_padding_mask,
            )  # [B, 1, D]
            attn_out = self.dropout(attn_out)
            logit_i = self.projections[i](attn_out).squeeze(-1)  # [B, 1]
            logit_list.append(logit_i)

        return torch.cat(logit_list, dim=-1)  # [B, num_labels]


# ---------------------------------------------------------------------------
# Encoder-initialized LAA
# ---------------------------------------------------------------------------


class EncoderInitLAAClassifierHead(nn.Module):
    """
    LAA with label queries initialized from the encoder's token embeddings.

    The label query vectors are seeded with the mean-pooled encoder embedding
    of each label's name string. After initialization they remain trainable.

    This gives the attention mechanism a semantic prior aligned with the
    encoder's representation space.

    Parameters
    ----------
    hidden_size : int
    num_labels : int
    label_names : List[str]
        Text strings of each label (e.g. ["positive", "negative"]).
    backbone_embedding : nn.Embedding
        The encoder's word embedding table used for initialization.
    tokenizer : transformers.PreTrainedTokenizer
        Tokenizer for encoding label_names.
    num_attention_heads : int
    dropout : float
    """

    def __init__(
        self,
        hidden_size: int,
        num_labels: int,
        label_names: List[str],
        backbone_embedding: nn.Embedding,
        tokenizer: Any,
        num_attention_heads: int = 8,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        assert len(label_names) == num_labels, (
            f"len(label_names)={len(label_names)} != num_labels={num_labels}"
        )
        self.num_labels = num_labels

        # Build initial query embeddings from encoder word embeddings
        with torch.no_grad():
            init_vecs = self._build_init_vecs(
                label_names, backbone_embedding, tokenizer, hidden_size
            )
        # Make them learnable parameters
        self.label_embs = nn.Parameter(init_vecs)  # [num_labels, D]

        # Shared cross-attention
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=hidden_size,
            num_heads=num_attention_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.proj = nn.Linear(hidden_size, 1)

    @staticmethod
    def _build_init_vecs(
        label_names: List[str],
        embedding: nn.Embedding,
        tokenizer: Any,
        hidden_size: int,
    ) -> torch.Tensor:
        """Mean-pool encoder embeddings of each label name's tokens."""
        vecs = []
        for name in label_names:
            token_ids = tokenizer.encode(name, add_special_tokens=False)
            if not token_ids:
                token_ids = [tokenizer.unk_token_id or 0]
            ids_tensor = torch.tensor(token_ids, dtype=torch.long)
            # embedding weight may be on CPU during __init__
            emb = embedding(ids_tensor).mean(dim=0)  # [D]
            vecs.append(emb)
        init_matrix = torch.stack(vecs, dim=0)  # [num_labels, D]
        # Clip to hidden_size in case embedding dim differs (shouldn't normally)
        if init_matrix.size(-1) != hidden_size:
            logger.warning(
                "Embedding dim %d != hidden_size %d; using random init fallback.",
                init_matrix.size(-1),
                hidden_size,
            )
            return torch.randn(len(label_names), hidden_size) * 0.02
        return init_matrix

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        B = hidden_states.size(0)
        queries = self.label_embs.unsqueeze(0).expand(B, -1, -1)
        key_padding_mask = attention_mask == 0

        attended, _ = self.cross_attn(
            query=queries,
            key=hidden_states,
            value=hidden_states,
            key_padding_mask=key_padding_mask,
        )  # [B, num_labels, D]

        attended = self.dropout(attended)
        return self.proj(attended).squeeze(-1)  # [B, num_labels]


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def build_classifier_head(
    config: Any,
    hidden_size: int,
    backbone_embedding: Optional[nn.Embedding] = None,
    tokenizer: Optional[Any] = None,
) -> nn.Module:
    """
    Factory function that instantiates the correct head from a
    ``ClassifierHeadConfig``.

    Parameters
    ----------
    config : ClassifierHeadConfig
    hidden_size : int  — backbone encoder's hidden dimensionality
    backbone_embedding : nn.Embedding, optional — required for enc_init_laa
    tokenizer : optional — required for enc_init_laa
    """
    ht = config.head_type

    if ht == "linear":
        return LinearClassifierHead(
            hidden_size=hidden_size,
            num_labels=config.num_labels,
            dropout=config.dropout,
            pooling=config.pooling,
        )
    elif ht == "mlp":
        return MLPClassifierHead(
            hidden_size=hidden_size,
            num_labels=config.num_labels,
            hidden_dim=config.hidden_dim,
            dropout=config.dropout,
            pooling=config.pooling,
        )
    elif ht == "laa":
        return LAAClassifierHead(
            hidden_size=hidden_size,
            num_labels=config.num_labels,
            num_attention_heads=config.num_attention_heads,
            dropout=config.dropout,
        )
    elif ht == "multi_head_laa":
        return MultiHeadLAAClassifierHead(
            hidden_size=hidden_size,
            num_labels=config.num_labels,
            num_attention_heads=config.num_attention_heads,
            dropout=config.dropout,
        )
    elif ht == "enc_init_laa":
        if backbone_embedding is None or tokenizer is None:
            raise ValueError(
                "enc_init_laa requires backbone_embedding and tokenizer arguments."
            )
        return EncoderInitLAAClassifierHead(
            hidden_size=hidden_size,
            num_labels=config.num_labels,
            label_names=config.label_names,
            backbone_embedding=backbone_embedding,
            tokenizer=tokenizer,
            num_attention_heads=config.num_attention_heads,
            dropout=config.dropout,
        )
    else:
        raise ValueError(f"Unknown classifier head type: {ht!r}")
