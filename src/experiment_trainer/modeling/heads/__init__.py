"""Heads sub-package."""

from experiment_trainer.modeling.heads.classification import (
    LinearClassifierHead,
    MLPClassifierHead,
    LAAClassifierHead,
    MultiHeadLAAClassifierHead,
    EncoderInitLAAClassifierHead,
    build_classifier_head,
)
from experiment_trainer.modeling.heads.seq2seq import (
    DirectSeq2SeqHead,
    LinearProjectionHead,
    LinearMLPHead,
    LAASeq2SeqHead,
    MultiHeadLAASeq2SeqHead,
    EncoderInitLAASeq2SeqHead,
    Seq2SeqHeadOutput,
    build_seq2seq_head,
)

__all__ = [
    # Classification
    "LinearClassifierHead",
    "MLPClassifierHead",
    "LAAClassifierHead",
    "MultiHeadLAAClassifierHead",
    "EncoderInitLAAClassifierHead",
    "build_classifier_head",
    # Seq2Seq
    "DirectSeq2SeqHead",
    "LinearProjectionHead",
    "LinearMLPHead",
    "LAASeq2SeqHead",
    "MultiHeadLAASeq2SeqHead",
    "EncoderInitLAASeq2SeqHead",
    "Seq2SeqHeadOutput",
    "build_seq2seq_head",
]
