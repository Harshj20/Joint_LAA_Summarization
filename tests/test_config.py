"""
Tests for the config system: validation, round-trips, YAML I/O.
Uses only pydantic; no heavy model loads.
"""

import json
import os
import tempfile

import pytest

from experiment_trainer.config import (
    BackboneConfig,
    ClassifierHeadConfig,
    DataConfig,
    ExperimentConfig,
    PeftConfig,
    Seq2SeqHeadConfig,
    TrainingConfig,
)


# ---------------------------------------------------------------------------
# BackboneConfig
# ---------------------------------------------------------------------------


def test_backbone_config_defaults():
    cfg = BackboneConfig(model_name_or_path="bert-base-uncased")
    assert cfg.source == "encoder_only"
    assert cfg.layer_index == -1
    assert not cfg.freeze
    assert not cfg.use_peft
    assert cfg.peft_config is None


def test_backbone_peft_auto_creates_peft_config():
    cfg = BackboneConfig(model_name_or_path="bert-base-uncased", use_peft=True)
    assert cfg.peft_config is not None
    assert cfg.peft_config.r == 8


def test_backbone_freeze_and_peft_raises():
    with pytest.raises(ValueError, match="freeze"):
        BackboneConfig(
            model_name_or_path="bert-base-uncased",
            freeze=True,
            use_peft=True,
        )


# ---------------------------------------------------------------------------
# ClassifierHeadConfig
# ---------------------------------------------------------------------------


def test_classifier_head_defaults():
    cfg = ClassifierHeadConfig(head_type="linear", num_labels=3)
    assert cfg.pooling == "cls"
    assert cfg.dropout == 0.1


def test_enc_init_laa_requires_label_names():
    with pytest.raises(ValueError, match="label_names"):
        ClassifierHeadConfig(
            head_type="enc_init_laa",
            num_labels=2,
            # label_names intentionally omitted
        )


def test_enc_init_laa_label_name_count_mismatch():
    with pytest.raises(ValueError, match="label_names"):
        ClassifierHeadConfig(
            head_type="enc_init_laa",
            num_labels=3,
            label_names=["a", "b"],  # only 2 but num_labels=3
        )


def test_enc_init_laa_valid():
    cfg = ClassifierHeadConfig(
        head_type="enc_init_laa",
        num_labels=2,
        label_names=["positive", "negative"],
    )
    assert cfg.label_names == ["positive", "negative"]


# ---------------------------------------------------------------------------
# Seq2SeqHeadConfig
# ---------------------------------------------------------------------------


def test_seq2seq_head_direct():
    cfg = Seq2SeqHeadConfig(head_type="direct")
    assert cfg.num_queries == 16


def test_seq2seq_enc_init_laa_requires_labels():
    with pytest.raises(ValueError, match="label_names"):
        Seq2SeqHeadConfig(head_type="enc_init_laa")


# ---------------------------------------------------------------------------
# DataConfig
# ---------------------------------------------------------------------------


def test_data_config_requires_source():
    with pytest.raises(ValueError, match="dataset_name or train_file"):
        DataConfig()


def test_data_config_with_dataset_name():
    cfg = DataConfig(dataset_name="glue", dataset_config_name="sst2")
    assert cfg.source_column == "source"


# ---------------------------------------------------------------------------
# ExperimentConfig — round-trip
# ---------------------------------------------------------------------------


def _make_classification_config() -> ExperimentConfig:
    return ExperimentConfig(
        task_type="classification",
        backbone=BackboneConfig(model_name_or_path="prajjwal1/bert-tiny"),
        head=ClassifierHeadConfig(head_type="laa", num_labels=2),
        training=TrainingConfig(output_dir="/tmp/test_output", num_train_epochs=1),
        data=DataConfig(dataset_name="glue"),
    )


def test_experiment_config_round_trip_dict():
    cfg = _make_classification_config()
    d = cfg.to_dict()
    cfg2 = ExperimentConfig.model_validate(d)
    assert cfg2.task_type == cfg.task_type
    assert cfg2.backbone.model_name_or_path == cfg.backbone.model_name_or_path
    assert cfg2.head.head_type == cfg.head.head_type


def test_experiment_config_round_trip_json():
    cfg = _make_classification_config()
    raw = json.dumps(cfg.to_dict())
    cfg2 = ExperimentConfig.model_validate(json.loads(raw))
    assert cfg2.head.num_labels == 2


def test_experiment_config_yaml_round_trip():
    cfg = _make_classification_config()
    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "cfg.yaml")
        cfg.to_yaml(path)
        cfg2 = ExperimentConfig.from_yaml(path)
    assert cfg2.task_type == "classification"
    assert cfg2.backbone.layer_index == -1


def test_seq2seq_experiment_config():
    cfg = ExperimentConfig(
        task_type="seq2seq",
        backbone=BackboneConfig(
            model_name_or_path="t5-small",
            source="encoder_decoder",
        ),
        head=Seq2SeqHeadConfig(
            head_type="laa",
            decoder_model_name_or_path="t5-small",
            num_queries=8,
        ),
    )
    assert cfg.task_type == "seq2seq"
    assert cfg.head.num_queries == 8
