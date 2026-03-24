"""
Tests for metrics: exact_match_accuracy, pairwise_exact_match.
BERTScore tests are marked @pytest.mark.slow and skipped by default.
"""

import pytest

from experiment_trainer.metrics import (
    compute_metrics,
    exact_match_accuracy,
    pairwise_exact_match,
)


# ---------------------------------------------------------------------------
# exact_match_accuracy
# ---------------------------------------------------------------------------


def test_exact_match_all_correct():
    preds = ["cat", "dog", "bird"]
    refs = ["cat", "dog", "bird"]
    assert exact_match_accuracy(preds, refs) == 1.0


def test_exact_match_all_wrong():
    preds = ["cat", "cat", "cat"]
    refs = ["dog", "dog", "dog"]
    assert exact_match_accuracy(preds, refs) == 0.0


def test_exact_match_50_percent():
    preds = ["cat", "dog"]
    refs = ["cat", "fish"]
    assert exact_match_accuracy(preds, refs) == 0.5


def test_exact_match_case_insensitive():
    preds = ["Positive", "NEGATIVE"]
    refs = ["positive", "negative"]
    assert exact_match_accuracy(preds, refs) == 1.0


def test_exact_match_strips_whitespace():
    preds = [" cat ", "dog"]
    refs = ["cat", " dog"]
    assert exact_match_accuracy(preds, refs) == 1.0


def test_exact_match_length_mismatch_raises():
    with pytest.raises(ValueError, match="len"):
        exact_match_accuracy(["a", "b"], ["a"])


def test_exact_match_empty():
    assert exact_match_accuracy([], []) == 0.0


# ---------------------------------------------------------------------------
# pairwise_exact_match
# ---------------------------------------------------------------------------


def test_pairwise_em_all_match():
    preds = [["a", "b"], ["c", "d"]]
    refs = [["a", "b"], ["c", "d"]]
    result = pairwise_exact_match(preds, refs)
    assert result["pairwise_em_all"] == 1.0
    assert result["pairwise_em_any"] == 1.0
    assert result["pairwise_em_mean"] == 1.0


def test_pairwise_em_none_match():
    preds = [["x", "y"]]
    refs = [["a", "b"]]
    result = pairwise_exact_match(preds, refs)
    assert result["pairwise_em_all"] == 0.0
    assert result["pairwise_em_any"] == 0.0
    assert result["pairwise_em_mean"] == 0.0


def test_pairwise_em_partial_match():
    preds = [["a", "wrong"]]
    refs = [["a", "b"]]
    result = pairwise_exact_match(preds, refs)
    assert result["pairwise_em_all"] == 0.0       # not all matched
    assert result["pairwise_em_any"] == 1.0       # at least one matched
    assert result["pairwise_em_mean"] == pytest.approx(0.5)


def test_pairwise_em_empty():
    result = pairwise_exact_match([], [])
    assert result["pairwise_em_all"] == 0.0


# ---------------------------------------------------------------------------
# compute_metrics dispatcher
# ---------------------------------------------------------------------------


def test_compute_metrics_classification():
    result = compute_metrics(
        task_type="classification",
        predictions=["pos", "neg", "pos"],
        references=["pos", "pos", "pos"],
    )
    assert "exact_match" in result
    assert result["exact_match"] == pytest.approx(2 / 3, abs=0.001)


def test_compute_metrics_pairwise():
    result = compute_metrics(
        task_type="classification",
        predictions=[["a", "b"], ["c", "d"]],
        references=[["a", "b"], ["c", "x"]],
        pairwise=True,
    )
    assert "pairwise_em_all" in result
    assert result["pairwise_em_all"] == pytest.approx(0.5)


def test_compute_metrics_unknown_task():
    with pytest.raises(ValueError, match="task_type"):
        compute_metrics(task_type="unknown", predictions=["a"], references=["a"])


# ---------------------------------------------------------------------------
# seq2seq_metrics (stubbed — skipped if evaluate/bert_score not installed)
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_seq2seq_rouge():
    from experiment_trainer.metrics import seq2seq_metrics

    preds = ["the cat sat on the mat"]
    refs = ["the cat sat on a mat"]
    result = seq2seq_metrics(preds, refs)
    assert "rouge1" in result
    assert result["rouge1"] > 0.0


@pytest.mark.slow
def test_seq2seq_bertscore():
    from experiment_trainer.metrics import seq2seq_metrics

    preds = ["the cat sat on the mat"]
    refs = ["the cat sat on a mat"]
    result = seq2seq_metrics(preds, refs)
    assert "bertscore_f1" in result
    assert 0.0 <= result["bertscore_f1"] <= 1.0
