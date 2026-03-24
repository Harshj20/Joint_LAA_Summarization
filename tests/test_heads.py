"""
Shape / output tests for all classification and seq2seq heads.

Uses random tensors (no model downloads) for fast CI runs.
"""

import pytest
import torch
import torch.nn as nn

from experiment_trainer.modeling.heads.classification import (
    EncoderInitLAAClassifierHead,
    LAAClassifierHead,
    LinearClassifierHead,
    MLPClassifierHead,
    MultiHeadLAAClassifierHead,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

B, L, D = 2, 8, 64
NUM_LABELS = 3


@pytest.fixture
def dummy_inputs():
    hidden = torch.randn(B, L, D)
    mask = torch.ones(B, L, dtype=torch.long)
    mask[0, 6:] = 0  # simulate padding
    return hidden, mask


@pytest.fixture
def dummy_embedding():
    """Small word embedding table for enc_init_laa tests."""
    return nn.Embedding(500, D)


@pytest.fixture
def dummy_tokenizer():
    """Minimal tokenizer stub with the encode method."""

    class _Tok:
        unk_token_id = 0

        def encode(self, text, add_special_tokens=False):
            # Return some deterministic ids based on text length
            return list(range(1, max(2, len(text.split()) + 1)))

    return _Tok()


# ---------------------------------------------------------------------------
# LinearClassifierHead
# ---------------------------------------------------------------------------


def test_linear_head_shape(dummy_inputs):
    head = LinearClassifierHead(hidden_size=D, num_labels=NUM_LABELS)
    hidden, mask = dummy_inputs
    logits = head(hidden, mask)
    assert logits.shape == (B, NUM_LABELS), f"Got {logits.shape}"


def test_linear_head_mean_pooling(dummy_inputs):
    head = LinearClassifierHead(hidden_size=D, num_labels=NUM_LABELS, pooling="mean")
    hidden, mask = dummy_inputs
    logits = head(hidden, mask)
    assert logits.shape == (B, NUM_LABELS)


def test_linear_head_max_pooling(dummy_inputs):
    head = LinearClassifierHead(hidden_size=D, num_labels=NUM_LABELS, pooling="max")
    hidden, mask = dummy_inputs
    logits = head(hidden, mask)
    assert logits.shape == (B, NUM_LABELS)


# ---------------------------------------------------------------------------
# MLPClassifierHead
# ---------------------------------------------------------------------------


def test_mlp_head_shape(dummy_inputs):
    head = MLPClassifierHead(
        hidden_size=D, num_labels=NUM_LABELS, hidden_dim=32
    )
    hidden, mask = dummy_inputs
    logits = head(hidden, mask)
    assert logits.shape == (B, NUM_LABELS)


# ---------------------------------------------------------------------------
# LAAClassifierHead
# ---------------------------------------------------------------------------


def test_laa_head_shape(dummy_inputs):
    head = LAAClassifierHead(
        hidden_size=D, num_labels=NUM_LABELS, num_attention_heads=4
    )
    hidden, mask = dummy_inputs
    logits = head(hidden, mask)
    assert logits.shape == (B, NUM_LABELS)


def test_laa_head_gradient_flows(dummy_inputs):
    head = LAAClassifierHead(
        hidden_size=D, num_labels=NUM_LABELS, num_attention_heads=4
    )
    hidden, mask = dummy_inputs
    hidden = hidden.requires_grad_(True)
    logits = head(hidden, mask)
    logits.sum().backward()
    assert hidden.grad is not None


# ---------------------------------------------------------------------------
# MultiHeadLAAClassifierHead
# ---------------------------------------------------------------------------


def test_multi_head_laa_shape(dummy_inputs):
    head = MultiHeadLAAClassifierHead(
        hidden_size=D, num_labels=NUM_LABELS, num_attention_heads=4
    )
    hidden, mask = dummy_inputs
    logits = head(hidden, mask)
    assert logits.shape == (B, NUM_LABELS)


# ---------------------------------------------------------------------------
# EncoderInitLAAClassifierHead
# ---------------------------------------------------------------------------


def test_enc_init_laa_shape(dummy_inputs, dummy_embedding, dummy_tokenizer):
    label_names = ["positive", "negative", "neutral"]
    head = EncoderInitLAAClassifierHead(
        hidden_size=D,
        num_labels=NUM_LABELS,
        label_names=label_names,
        backbone_embedding=dummy_embedding,
        tokenizer=dummy_tokenizer,
        num_attention_heads=4,
    )
    hidden, mask = dummy_inputs
    logits = head(hidden, mask)
    assert logits.shape == (B, NUM_LABELS)


def test_enc_init_laa_label_count_mismatch(dummy_embedding, dummy_tokenizer):
    with pytest.raises(AssertionError):
        EncoderInitLAAClassifierHead(
            hidden_size=D,
            num_labels=3,
            label_names=["a", "b"],  # mismatch
            backbone_embedding=dummy_embedding,
            tokenizer=dummy_tokenizer,
        )


# ---------------------------------------------------------------------------
# Seq2Seq head shape tests (no decoder — project only)
# ---------------------------------------------------------------------------


from experiment_trainer.modeling.heads.seq2seq import (
    LAASeq2SeqHead,
    LinearMLPHead,
    LinearProjectionHead,
    MultiHeadLAASeq2SeqHead,
    EncoderInitLAASeq2SeqHead,
)

D_DEC = 32  # different from encoder dim to test projection


def _dec_stub():
    """Minimal decoder stub that accepts encoder_outputs and labels."""

    class _DecOut:
        def __init__(self, memory):
            B_, Q_, D_ = memory.shape
            self.loss = torch.tensor(0.5)
            self.logits = torch.randn(B_, Q_, 100)  # vocab_size=100

    class _Dec(nn.Module):
        def forward(self, encoder_outputs=None, attention_mask=None, labels=None, **kw):
            return _DecOut(encoder_outputs.last_hidden_state)

    return _Dec()


def test_linear_proj_shape():
    hidden = torch.randn(B, L, D)
    mask = torch.ones(B, L, dtype=torch.long)
    head = LinearProjectionHead(
        encoder_hidden_size=D,
        decoder_hidden_size=D_DEC,
        decoder=_dec_stub(),
    )
    out = head(hidden, mask, labels=None)
    assert out.logits.shape[0] == B


def test_linear_mlp_shape():
    hidden = torch.randn(B, L, D)
    mask = torch.ones(B, L, dtype=torch.long)
    head = LinearMLPHead(
        encoder_hidden_size=D,
        decoder_hidden_size=D_DEC,
        hidden_dim=48,
        decoder=_dec_stub(),
    )
    out = head(hidden, mask, labels=None)
    assert out.logits.shape[0] == B


def test_laa_seq2seq_shape():
    hidden = torch.randn(B, L, D)
    mask = torch.ones(B, L, dtype=torch.long)
    head = LAASeq2SeqHead(
        encoder_hidden_size=D,
        decoder_hidden_size=D_DEC,
        num_queries=4,
        num_attention_heads=4,
        decoder=_dec_stub(),
    )
    out = head(hidden, mask, labels=None)
    assert out.logits.shape[0] == B
    assert out.encoder_hidden_states.shape == (B, 4, D_DEC)


def test_multi_head_laa_seq2seq_shape():
    hidden = torch.randn(B, L, D)
    mask = torch.ones(B, L, dtype=torch.long)
    head = MultiHeadLAASeq2SeqHead(
        encoder_hidden_size=D,
        decoder_hidden_size=D_DEC,
        num_queries=4,
        num_attention_heads=4,
        decoder=_dec_stub(),
    )
    out = head(hidden, mask, labels=None)
    assert out.logits.shape[0] == B


def test_enc_init_laa_seq2seq_shape(dummy_embedding, dummy_tokenizer):
    hidden = torch.randn(B, L, D)
    mask = torch.ones(B, L, dtype=torch.long)
    head = EncoderInitLAASeq2SeqHead(
        encoder_hidden_size=D,
        decoder_hidden_size=D_DEC,
        num_queries=3,
        label_names=["slot_a", "slot_b", "slot_c"],
        backbone_embedding=dummy_embedding,
        tokenizer=dummy_tokenizer,
        num_attention_heads=4,
        decoder=_dec_stub(),
    )
    out = head(hidden, mask, labels=None)
    assert out.logits.shape[0] == B
