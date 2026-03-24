"""
Data utilities — collators and dataset wrappers.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import torch
from torch.utils.data import Dataset


# ---------------------------------------------------------------------------
# Collators
# ---------------------------------------------------------------------------


class ClassificationCollator:
    """
    Collates examples for classification tasks.

    Pads ``input_ids`` and ``attention_mask``; returns integer ``labels``.

    Parameters
    ----------
    tokenizer : PreTrainedTokenizer
    max_length : optional hard cap on sequence length
    """

    def __init__(self, tokenizer: Any, max_length: Optional[int] = None) -> None:
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        input_ids = [item["input_ids"] for item in batch]
        attention_masks = [item["attention_mask"] for item in batch]
        labels = [item["label"] for item in batch]

        # Pad sequences
        encoding = self.tokenizer.pad(
            {"input_ids": input_ids, "attention_mask": attention_masks},
            padding=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        encoding["labels"] = torch.tensor(labels, dtype=torch.long)
        return encoding


class Seq2SeqCollator:
    """
    Collates examples for seq2seq tasks.

    Pads source (``input_ids``) and target (``labels``).
    Replaces padding token in labels with ``-100`` so loss ignores them.

    Parameters
    ----------
    tokenizer : PreTrainedTokenizer
    max_source_length : optional cap for source sequences
    max_target_length : optional cap for target sequences
    """

    def __init__(
        self,
        tokenizer: Any,
        max_source_length: Optional[int] = None,
        max_target_length: Optional[int] = None,
    ) -> None:
        self.tokenizer = tokenizer
        self.max_source_length = max_source_length
        self.max_target_length = max_target_length

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        source_ids = [item["input_ids"] for item in batch]
        source_masks = [item["attention_mask"] for item in batch]
        target_ids = [item["labels"] for item in batch]

        # Pad sources
        src_enc = self.tokenizer.pad(
            {"input_ids": source_ids, "attention_mask": source_masks},
            padding=True,
            max_length=self.max_source_length,
            return_tensors="pt",
        )

        # Pad targets
        tgt_enc = self.tokenizer.pad(
            {"input_ids": target_ids},
            padding=True,
            max_length=self.max_target_length,
            return_tensors="pt",
        )
        labels = tgt_enc["input_ids"].clone()
        # Mask padding positions
        labels[labels == self.tokenizer.pad_token_id] = -100

        src_enc["labels"] = labels
        return src_enc


# ---------------------------------------------------------------------------
# Dataset wrapper
# ---------------------------------------------------------------------------


class ExperimentDataset(Dataset):
    """
    Thin wrapper over a HuggingFace ``datasets.Dataset`` that applies
    tokenization on the fly.

    Parameters
    ----------
    hf_dataset : datasets.Dataset
    tokenizer : PreTrainedTokenizer
    task_type : "classification" | "seq2seq"
    source_column : column name for input text
    target_column : column name for output text (seq2seq) or label string (unused)
    label_column : column name for integer label (classification)
    max_source_length : max tokens for source
    max_target_length : max tokens for target (seq2seq only)
    """

    def __init__(
        self,
        hf_dataset: Any,
        tokenizer: Any,
        task_type: str,
        source_column: str = "source",
        target_column: str = "target",
        label_column: str = "label",
        max_source_length: int = 512,
        max_target_length: int = 128,
    ) -> None:
        self._ds = hf_dataset
        self._tokenizer = tokenizer
        self._task_type = task_type
        self._src_col = source_column
        self._tgt_col = target_column
        self._lbl_col = label_column
        self._max_src = max_source_length
        self._max_tgt = max_target_length

    def __len__(self) -> int:
        return len(self._ds)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        row = self._ds[idx]
        source_text = str(row[self._src_col])

        encoding = self._tokenizer(
            source_text,
            max_length=self._max_src,
            truncation=True,
            padding=False,
        )

        item: Dict[str, Any] = {
            "input_ids": encoding["input_ids"],
            "attention_mask": encoding["attention_mask"],
        }

        if self._task_type == "classification":
            item["label"] = int(row[self._lbl_col])
        elif self._task_type == "seq2seq":
            target_text = str(row[self._tgt_col])
            with self._tokenizer.as_target_tokenizer():
                tgt_enc = self._tokenizer(
                    target_text,
                    max_length=self._max_tgt,
                    truncation=True,
                    padding=False,
                )
            item["labels"] = tgt_enc["input_ids"]
        return item

    @classmethod
    def from_config(
        cls,
        hf_dataset: Any,
        tokenizer: Any,
        task_type: str,
        data_config: Any,
    ) -> "ExperimentDataset":
        """Build from a DataConfig instance."""
        return cls(
            hf_dataset=hf_dataset,
            tokenizer=tokenizer,
            task_type=task_type,
            source_column=data_config.source_column,
            target_column=data_config.target_column,
            label_column=data_config.label_column,
            max_source_length=data_config.max_source_length,
            max_target_length=data_config.max_target_length,
        )
