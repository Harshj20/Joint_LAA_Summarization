"""
Evaluation metrics for the experiment-trainer module.

Three metric families:
  - Classification: exact_match_accuracy, pairwise_exact_match
  - Seq2Seq: seq2seq_metrics (BERTScore + ROUGE via evaluate library)
  - Dispatcher: compute_metrics(task_type, ...)

Usage::

    from experiment_trainer.metrics import compute_metrics

    # Classification
    results = compute_metrics(
        task_type="classification",
        predictions=["label_a", "label_b"],
        references=["label_a", "label_a"],
    )
    # {"exact_match": 0.5, "pairwise_exact_match": ...}

    # Seq2Seq
    results = compute_metrics(
        task_type="seq2seq",
        predictions=["the cat sat", "hello world"],
        references=["the cat sat on a mat", "hello earth"],
    )
    # {"rouge1": ..., "rouge2": ..., "rougeL": ..., "bertscore_f1": ...}
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Sequence, Union

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Classification metrics
# ---------------------------------------------------------------------------


def exact_match_accuracy(
    predictions: Sequence[str],
    references: Sequence[str],
) -> float:
    """
    Compute per-sample exact match accuracy (case-insensitive, stripped).

    Parameters
    ----------
    predictions : sequence of predicted label strings
    references  : sequence of ground-truth label strings

    Returns
    -------
    float in [0, 1]
    """
    if len(predictions) != len(references):
        raise ValueError(
            f"len(predictions)={len(predictions)} != len(references)={len(references)}"
        )
    if not predictions:
        return 0.0
    matches = sum(
        p.strip().lower() == r.strip().lower()
        for p, r in zip(predictions, references)
    )
    return matches / len(predictions)


def pairwise_exact_match(
    predictions: Sequence[Sequence[str]],
    references: Sequence[Sequence[str]],
) -> Dict[str, float]:
    """
    Pairwise exact match for structured classification tasks where each
    example has multiple label fields (e.g. NER tags, slot filling).

    Each element of ``predictions`` / ``references`` is a list of field values
    for one example. The function reports:
      - ``pairwise_em_any``  — fraction of examples with at least one matching field
      - ``pairwise_em_all``  — fraction of examples with all fields matching
      - ``pairwise_em_mean`` — mean per-field exact match across all examples

    Parameters
    ----------
    predictions : List[List[str]]
    references  : List[List[str]]

    Returns
    -------
    dict with keys pairwise_em_any, pairwise_em_all, pairwise_em_mean
    """
    if len(predictions) != len(references):
        raise ValueError(
            f"len(predictions)={len(predictions)} != len(references)={len(references)}"
        )
    if not predictions:
        return {"pairwise_em_any": 0.0, "pairwise_em_all": 0.0, "pairwise_em_mean": 0.0}

    any_count = 0
    all_count = 0
    field_scores: List[float] = []

    for pred_fields, ref_fields in zip(predictions, references):
        # Pad to same length
        max_len = max(len(pred_fields), len(ref_fields))
        pf = list(pred_fields) + [""] * (max_len - len(pred_fields))
        rf = list(ref_fields) + [""] * (max_len - len(ref_fields))

        matches = [
            p.strip().lower() == r.strip().lower() for p, r in zip(pf, rf)
        ]
        per_sample_score = sum(matches) / len(matches) if matches else 0.0
        field_scores.append(per_sample_score)
        any_count += int(any(matches))
        all_count += int(all(matches))

    n = len(predictions)
    return {
        "pairwise_em_any": any_count / n,
        "pairwise_em_all": all_count / n,
        "pairwise_em_mean": sum(field_scores) / n,
    }


# ---------------------------------------------------------------------------
# Seq2Seq metrics
# ---------------------------------------------------------------------------


def seq2seq_metrics(
    predictions: Sequence[str],
    references: Sequence[str],
    lang: str = "en",
    bertscore_model: str = "microsoft/deberta-xlarge-mnli",
    device: Optional[str] = None,
) -> Dict[str, float]:
    """
    Compute ROUGE and BERTScore for seq2seq outputs.

    Parameters
    ----------
    predictions : decoded model outputs (strings)
    references  : ground-truth strings
    lang        : language code passed to bert_score (default "en")
    bertscore_model : rescoring model for BERTScore
    device      : "cpu", "cuda", or None (auto)

    Returns
    -------
    dict with keys:
        rouge1, rouge2, rougeL, rougeLSum,
        bertscore_precision, bertscore_recall, bertscore_f1
    """
    results: Dict[str, float] = {}

    # --- ROUGE via evaluate ---
    try:
        import evaluate

        rouge = evaluate.load("rouge")
        rouge_scores = rouge.compute(
            predictions=list(predictions),
            references=list(references),
            use_stemmer=True,
        )
        results.update(
            {
                "rouge1": round(rouge_scores["rouge1"], 4),
                "rouge2": round(rouge_scores["rouge2"], 4),
                "rougeL": round(rouge_scores["rougeL"], 4),
                "rougeLSum": round(rouge_scores.get("rougeLsum", rouge_scores["rougeL"]), 4),
            }
        )
    except Exception as exc:
        logger.warning("ROUGE computation failed: %s", exc)
        results.update({"rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0, "rougeLSum": 0.0})

    # --- BERTScore ---
    try:
        from bert_score import score as bert_score_fn

        P, R, F1 = bert_score_fn(
            cands=list(predictions),
            refs=list(references),
            lang=lang,
            model_type=bertscore_model,
            device=device,
            verbose=False,
        )
        results.update(
            {
                "bertscore_precision": round(P.mean().item(), 4),
                "bertscore_recall": round(R.mean().item(), 4),
                "bertscore_f1": round(F1.mean().item(), 4),
            }
        )
    except Exception as exc:
        logger.warning("BERTScore computation failed: %s", exc)
        results.update(
            {
                "bertscore_precision": 0.0,
                "bertscore_recall": 0.0,
                "bertscore_f1": 0.0,
            }
        )

    return results


# ---------------------------------------------------------------------------
# Unified dispatcher
# ---------------------------------------------------------------------------


def compute_metrics(
    task_type: str,
    predictions: Union[Sequence[str], Sequence[Sequence[str]]],
    references: Union[Sequence[str], Sequence[Sequence[str]]],
    pairwise: bool = False,
    **kwargs,
) -> Dict[str, float]:
    """
    Unified metrics dispatcher.

    Parameters
    ----------
    task_type : "classification" | "seq2seq"
    predictions : strings or list-of-strings per example
    references  : strings or list-of-strings per example
    pairwise : for classification — whether to include pairwise EM metrics
    **kwargs  : forwarded to ``seq2seq_metrics`` (lang, device, …)

    Returns
    -------
    Dict[str, float]

    Example
    -------
    ::

        compute_metrics("classification", ["pos", "neg"], ["pos", "pos"])
        # {"exact_match": 0.5}

        compute_metrics(
            "classification",
            [["pos", "high"], ["neg", "low"]],
            [["pos", "low"], ["neg", "low"]],
            pairwise=True,
        )
        # {"pairwise_em_any": 1.0, "pairwise_em_all": 0.5, "pairwise_em_mean": 0.75}
    """
    if task_type == "classification":
        if pairwise:
            return pairwise_exact_match(
                predictions=predictions,  # type: ignore[arg-type]
                references=references,    # type: ignore[arg-type]
            )
        else:
            em = exact_match_accuracy(
                predictions=predictions,  # type: ignore[arg-type]
                references=references,    # type: ignore[arg-type]
            )
            return {"exact_match": round(em, 4)}

    elif task_type == "seq2seq":
        return seq2seq_metrics(
            predictions=predictions,  # type: ignore[arg-type]
            references=references,    # type: ignore[arg-type]
            **kwargs,
        )
    else:
        raise ValueError(f"Unknown task_type: {task_type!r}. Use 'classification' or 'seq2seq'.")


# ---------------------------------------------------------------------------
# HuggingFace-compatible compute_metrics wrapper
# ---------------------------------------------------------------------------


def make_hf_compute_metrics(
    task_type: str,
    tokenizer: Optional[Any] = None,
    pairwise: bool = False,
    id2label: Optional[Dict[int, str]] = None,
    **seq2seq_kwargs,
):
    """
    Return a function compatible with HuggingFace Trainer's ``compute_metrics``.

    Parameters
    ----------
    task_type : "classification" | "seq2seq"
    tokenizer : required for seq2seq decoding
    pairwise : enable pairwise EM for classification
    id2label : label index → string mapping for classification
    **seq2seq_kwargs : forwarded to seq2seq_metrics

    Returns
    -------
    Callable[[EvalPrediction], Dict[str, float]]
    """
    from typing import Any as AnyType

    def _fn(eval_pred: AnyType) -> Dict[str, float]:
        predictions, label_ids = eval_pred.predictions, eval_pred.label_ids

        if task_type == "classification":
            import numpy as np

            pred_ids = np.argmax(predictions, axis=-1)
            if id2label is not None:
                pred_strs = [id2label.get(int(p), str(p)) for p in pred_ids]
                ref_strs = [id2label.get(int(r), str(r)) for r in label_ids]
            else:
                pred_strs = [str(p) for p in pred_ids]
                ref_strs = [str(r) for r in label_ids]
            return compute_metrics(
                task_type="classification",
                predictions=pred_strs,
                references=ref_strs,
                pairwise=pairwise,
            )

        elif task_type == "seq2seq":
            if tokenizer is None:
                raise ValueError("tokenizer is required for seq2seq compute_metrics.")
            import numpy as np

            if isinstance(predictions, tuple):
                predictions = predictions[0]
            # Replace -100 pad in labels
            label_ids = np.where(label_ids != -100, label_ids, tokenizer.pad_token_id)
            decoded_preds = tokenizer.batch_decode(predictions, skip_special_tokens=True)
            decoded_labels = tokenizer.batch_decode(label_ids, skip_special_tokens=True)
            decoded_preds = [p.strip() for p in decoded_preds]
            decoded_labels = [r.strip() for r in decoded_labels]
            return compute_metrics(
                task_type="seq2seq",
                predictions=decoded_preds,
                references=decoded_labels,
                **seq2seq_kwargs,
            )
        else:
            raise ValueError(f"Unknown task_type: {task_type!r}")

    return _fn
