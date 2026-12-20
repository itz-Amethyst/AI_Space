from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

DEFAULT_TOKENIZER = "google/siglip2-so400m-patch16-256"
PROMPT_TEMPLATE = "a photo of a {label}"


def load_tokenizer(
    name: str = DEFAULT_TOKENIZER,
    revision: str | None = None,
    *,
    local_files_only: bool = False,
):
    """Load only the tokenizer; no Google model weights are downloaded."""
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise ImportError(
            "The tokenizer requires transformers. Install project dependencies with "
            "`pip install -r requirements.txt`."
        ) from exc

    tokenizer = AutoTokenizer.from_pretrained(
        name, revision=revision, use_fast=True, local_files_only=local_files_only
    )
    if tokenizer.pad_token_id is None:
        raise RuntimeError(
            f"Tokenizer '{name}' has no PAD token; refusing to invent one."
        )
    return tokenizer


@dataclass
class CompactTokenizer:
    """Preserve HF tokenization while remapping used token IDs to a small table.

    Token IDs are remapped deterministically and the mapping is saved with the
    inference bundle. This is valid because the project trains a custom text
    embedding from scratch and uses a fixed set of class-name prompts.
    """

    base_tokenizer: Any
    original_to_compact: dict[int, int]
    unk_compact_id: int | None

    @property
    def pad_token_id(self) -> int:
        return self.original_to_compact[int(self.base_tokenizer.pad_token_id)]

    @property
    def vocab_size(self) -> int:
        return len(self.original_to_compact)

    @classmethod
    def build(
        cls, base_tokenizer: Any, texts: list[str], max_length: int
    ) -> "CompactTokenizer":
        if not texts:
            raise ValueError(
                "At least one prompt is required to build a compact tokenizer."
            )

        encoded = base_tokenizer(
            [text.lower() for text in texts],
            max_length=max_length,
            truncation=True,
            padding=False,
            add_special_tokens=True,
        )
        used_ids: set[int] = {int(base_tokenizer.pad_token_id)}
        for row in encoded["input_ids"]:
            used_ids.update(int(token_id) for token_id in row)

        for token_id in getattr(base_tokenizer, "all_special_ids", []) or []:
            if token_id is not None:
                used_ids.add(int(token_id))

        # Sorting original IDs makes the mapping reproducible for a fixed tokenizer.
        ordered_ids = sorted(used_ids)
        mapping = {
            original_id: compact_id
            for compact_id, original_id in enumerate(ordered_ids)
        }
        unk_original = getattr(base_tokenizer, "unk_token_id", None)
        unk_compact = (
            mapping.get(int(unk_original)) if unk_original is not None else None
        )
        return cls(base_tokenizer, mapping, unk_compact)

    @classmethod
    def from_state(
        cls, base_tokenizer: Any, state: dict[str, Any]
    ) -> "CompactTokenizer":
        mapping = {
            int(key): int(value) for key, value in state["original_to_compact"].items()
        }
        if not mapping:
            raise ValueError("Compact tokenizer mapping is empty")
        compact_ids = sorted(mapping.values())
        if compact_ids != list(range(len(compact_ids))):
            raise ValueError(
                "Compact tokenizer IDs must be unique and contiguous from zero"
            )
        pad_original = int(base_tokenizer.pad_token_id)
        if pad_original not in mapping:
            raise ValueError(
                "Saved compact tokenizer does not contain the base tokenizer PAD ID"
            )
        unk = state.get("unk_compact_id")
        unk = None if unk is None else int(unk)
        if unk is not None and unk not in compact_ids:
            raise ValueError("Saved UNK compact ID is outside the compact vocabulary")
        if int(state.get("vocab_size", len(mapping))) != len(mapping):
            raise ValueError(
                "Saved compact tokenizer vocab_size does not match its mapping"
            )
        return cls(base_tokenizer, mapping, unk)

    def to_state(self) -> dict[str, Any]:
        return {
            "original_to_compact": {
                str(k): int(v) for k, v in self.original_to_compact.items()
            },
            "unk_compact_id": self.unk_compact_id,
            "base_tokenizer_name": getattr(
                self.base_tokenizer, "name_or_path", DEFAULT_TOKENIZER
            ),
            "pad_token_original_id": int(self.base_tokenizer.pad_token_id),
            "vocab_size": self.vocab_size,
        }

    def __call__(self, text, **kwargs):
        if isinstance(text, str):
            texts = [text]
            single = True
        else:
            texts = list(text)
            single = False
        encoded = self.base_tokenizer([str(item).lower() for item in texts], **kwargs)
        raw_ids = encoded["input_ids"]
        is_tensor = torch.is_tensor(raw_ids)
        rows = raw_ids.tolist() if is_tensor else raw_ids
        remapped: list[list[int]] = []
        for row in rows:
            compact_row = []
            for raw in row:
                raw_id = int(raw)
                compact = self.original_to_compact.get(raw_id, self.unk_compact_id)
                if compact is None:
                    raise ValueError(
                        f"Tokenizer emitted token id {raw_id}, which is not in the compact "
                        "vocabulary. Use one of the training class prompts or rebuild the bundle."
                    )
                compact_row.append(compact)
            remapped.append(compact_row)

        if is_tensor:
            encoded["input_ids"] = torch.tensor(remapped, dtype=torch.long)
        else:
            encoded["input_ids"] = remapped
        if single and not kwargs.get("return_tensors"):
            encoded["input_ids"] = encoded["input_ids"][0]
        return encoded


def tokenize_texts(tokenizer, texts, max_length: int = 64):
    encoded = tokenizer(
        texts,
        max_length=max_length,
        padding="max_length",
        truncation=True,
        return_tensors="pt",
    )
    input_ids = encoded["input_ids"].long()
    attention_mask = encoded.get("attention_mask")
    if attention_mask is None:
        attention_mask = (input_ids != tokenizer.pad_token_id).long()
    else:
        attention_mask = attention_mask.long()
    if input_ids.numel() and int(input_ids.max()) >= tokenizer.vocab_size:
        raise RuntimeError(
            "Tokenizer produced an ID outside the compact embedding table."
        )
    return input_ids, attention_mask
