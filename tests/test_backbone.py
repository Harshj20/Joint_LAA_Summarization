"""
Tests for BackboneWrapper including register_forward_hook extraction.

Uses prajjwal1/bert-tiny (~5 MB) for fast CI runs.
"""

import pytest
import torch

from experiment_trainer.config import BackboneConfig
from experiment_trainer.modeling.backbone import BackboneWrapper

TINY_MODEL = "prajjwal1/bert-tiny"


@pytest.fixture(scope="module")
def tiny_backbone_last():
    cfg = BackboneConfig(
        model_name_or_path=TINY_MODEL,
        source="encoder_only",
        layer_index=-1,
    )
    return BackboneWrapper(cfg)


@pytest.fixture(scope="module")
def tiny_backbone_first():
    cfg = BackboneConfig(
        model_name_or_path=TINY_MODEL,
        source="encoder_only",
        layer_index=0,
    )
    return BackboneWrapper(cfg)


def _dummy_inputs(batch_size: int = 2, seq_len: int = 8):
    input_ids = torch.randint(0, 1000, (batch_size, seq_len))
    attention_mask = torch.ones(batch_size, seq_len, dtype=torch.long)
    return input_ids, attention_mask


# ---------------------------------------------------------------------------
# hidden_size
# ---------------------------------------------------------------------------


def test_hidden_size(tiny_backbone_last):
    assert tiny_backbone_last.hidden_size == 128  # bert-tiny has d=128


# ---------------------------------------------------------------------------
# Forward pass: output keys
# ---------------------------------------------------------------------------


def test_forward_output_keys(tiny_backbone_last):
    ids, mask = _dummy_inputs()
    out = tiny_backbone_last(ids, mask)
    assert "hidden_states" in out
    assert "attention_mask" in out


# ---------------------------------------------------------------------------
# Hook captures correct shape at last layer
# ---------------------------------------------------------------------------


def test_hook_shape_last_layer(tiny_backbone_last):
    B, L = 2, 8
    ids, mask = _dummy_inputs(B, L)
    out = tiny_backbone_last(ids, mask)
    hs = out["hidden_states"]
    assert hs.shape == (B, L, tiny_backbone_last.hidden_size), (
        f"Expected [{B}, {L}, {tiny_backbone_last.hidden_size}], got {hs.shape}"
    )


# ---------------------------------------------------------------------------
# Hook captures correct shape at first layer
# ---------------------------------------------------------------------------


def test_hook_shape_first_layer(tiny_backbone_first):
    B, L = 2, 10
    ids, mask = _dummy_inputs(B, L)
    out = tiny_backbone_first(ids, mask)
    hs = out["hidden_states"]
    assert hs.shape == (B, L, tiny_backbone_first.hidden_size)


# ---------------------------------------------------------------------------
# Frozen backbone: no grad updates
# ---------------------------------------------------------------------------


def test_frozen_backbone_no_grad():
    cfg = BackboneConfig(
        model_name_or_path=TINY_MODEL,
        source="encoder_only",
        freeze=True,
    )
    backbone = BackboneWrapper(cfg)
    for p in backbone.encoder.parameters():
        assert not p.requires_grad


# ---------------------------------------------------------------------------
# Layer states differ between layer 0 and last layer
# ---------------------------------------------------------------------------


def test_different_states_at_different_layers():
    cfg_first = BackboneConfig(model_name_or_path=TINY_MODEL, layer_index=0)
    cfg_last = BackboneConfig(model_name_or_path=TINY_MODEL, layer_index=-1)
    b_first = BackboneWrapper(cfg_first)
    b_last = BackboneWrapper(cfg_last)

    ids, mask = _dummy_inputs(2, 8)
    out_first = b_first(ids, mask)["hidden_states"]
    out_last = b_last(ids, mask)["hidden_states"]

    # They should differ (different layers)
    assert not torch.allclose(out_first, out_last, atol=1e-4), (
        "Layer 0 and last layer hidden states should differ."
    )
