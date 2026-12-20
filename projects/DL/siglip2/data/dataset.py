from __future__ import annotations

import json
from pathlib import Path

from PIL import Image
import torch
from torch.utils.data import Dataset, Sampler
from torchvision.io import ImageReadMode, read_image
import random


class ClassAwareBatchSampler(Sampler[list[int]]):
    """Shuffle the complete split into full batches with diverse class labels.

    Unlike the previous one-image-per-class implementation, this sampler uses
    (almost) every dataset record exactly once per epoch. It supports physical
    batches larger than the number of classes; repeated labels are intentional
    and are treated as multi-positive pairs by SigLipLoss.
    """

    def __init__(self, dataset: "ImageCaptionDataset", batch_size: int, seed: int = 42):
        if batch_size < 2:
            raise ValueError("SigLIP requires a physical batch size of at least 2.")
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.epoch = 0
        self.labels = getattr(
            dataset,
            "label_ids",
            [str(sample["label"]) for sample in dataset.samples],
        )
        if len(self.labels) < self.batch_size:
            raise ValueError(
                f"Dataset has {len(self.labels)} samples, fewer than batch_size={self.batch_size}."
            )
        if len(set(self.labels)) < 2:
            raise ValueError(
                "Class-aware sampling requires at least two distinct dataset labels."
            )

    def __len__(self) -> int:
        # The remainder is dropped so each optimizer microbatch has a stable B.
        return len(self.labels) // self.batch_size

    def set_epoch(self, epoch: int) -> None:
        """Set the deterministic shuffle epoch, including when resuming a run."""
        epoch = int(epoch)
        if epoch < 0:
            raise ValueError("Sampler epoch must be non-negative")
        self.epoch = epoch

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        self.epoch += 1
        indices = list(range(len(self.labels)))
        rng.shuffle(indices)
        usable = len(indices) // self.batch_size * self.batch_size

        for start in range(0, usable, self.batch_size):
            batch = indices[start : start + self.batch_size]
            batch_labels = {self.labels[index] for index in batch}
            if len(batch_labels) < 2:
                target_label = self.labels[batch[0]]
                replacement_position = next(
                    (
                        position
                        for position in range(start + self.batch_size, len(indices))
                        if self.labels[indices[position]] != target_label
                    ),
                    None,
                )
                if replacement_position is None:
                    raise RuntimeError(
                        "Unable to construct a multi-class batch; check dataset class balance."
                    )
                indices[start + self.batch_size - 1], indices[replacement_position] = (
                    indices[replacement_position],
                    indices[start + self.batch_size - 1],
                )
                batch = indices[start : start + self.batch_size]
            yield batch


class ImageCaptionDataset(Dataset):
    def __init__(
        self,
        data_path: str,
        transform=None,
        tokenizer=None,
        max_length: int = 64,
        dataset_root: str | None = None,
        metadata_path: str | None = None,
        gpu_preprocess: bool = False,
    ):
        self.transform = transform
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.gpu_preprocess = bool(gpu_preprocess)

        if self.tokenizer is not None and self.max_length <= 0:
            raise ValueError("max_length must be greater than 0.")

        if metadata_path is not None:
            data_path = metadata_path

        self.data_path = Path(data_path)

        if dataset_root is not None:
            self.dataset_root = Path(dataset_root)
        else:
            self.dataset_root = self._infer_dataset_root(self.data_path)

        self.metadata_path = self._resolve_metadata_path(self.data_path)

        if not self.metadata_path.exists():
            raise FileNotFoundError(
                f"Metadata file does not exist:\n  {self.metadata_path}"
            )

        if not self.metadata_path.is_file():
            raise ValueError(f"Metadata path is not a file:\n  {self.metadata_path}")

        self.samples: list[dict[str, object]] = []

        self._load_metadata()

        if not self.samples:
            raise RuntimeError(f"No samples were loaded from:\n  {self.metadata_path}")

        self._validate_integrity()
        self.class_names = sorted({str(sample["label"]) for sample in self.samples})
        self.class_to_id = {name: index for index, name in enumerate(self.class_names)}
        self.label_ids = [
            self.class_to_id[str(sample["label"])] for sample in self.samples
        ]
        for sample, class_id in zip(self.samples, self.label_ids):
            sample["label_id"] = class_id

        self._tokens_by_class: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        if self.tokenizer is not None:
            for class_name, class_id in self.class_to_id.items():
                prompt = f"a photo of a {class_name}".lower()
                encoded = self.tokenizer(
                    prompt,
                    max_length=self.max_length,
                    padding="max_length",
                    truncation=True,
                    return_tensors="pt",
                )
                ids = encoded["input_ids"].squeeze(0).long().contiguous()
                mask = encoded.get("attention_mask")
                if mask is None:
                    pad_id = getattr(self.tokenizer, "pad_token_id", None)
                    mask = (
                        torch.ones_like(ids)
                        if pad_id is None
                        else (ids != pad_id).long()
                    )
                else:
                    mask = mask.squeeze(0).long().contiguous()
                if ids.shape != (self.max_length,) or mask.shape != (self.max_length,):
                    raise RuntimeError(
                        f"Cached token shape mismatch for class {class_name!r}"
                    )
                self._tokens_by_class[class_id] = (ids, mask)

        print(
            f"Loaded {len(self.samples):,} samples from {self.metadata_path}; "
            f"classes={len(self.class_names)}; tokenized_prompts={len(self._tokens_by_class)}"
        )

    # ==================================================================
    # Path resolution
    # ==================================================================

    @staticmethod
    def _infer_dataset_root(
        data_path: Path,
    ) -> Path:
        resolved = data_path.resolve()

        if resolved.parent.name == "metadata":
            return resolved.parent.parent

        return resolved.parent

    @staticmethod
    def _resolve_metadata_path(
        data_path: Path,
    ) -> Path:
        if data_path.is_file():
            return data_path

        if data_path.suffix.lower() in {
            ".jsonl",
            ".json",
        }:
            return data_path

        if data_path.is_dir():
            candidates = [
                data_path / "metadata.jsonl",
                data_path / "metadata.json",
                data_path / "train.jsonl",
                data_path / "val.jsonl",
            ]

            existing = [path for path in candidates if path.is_file()]

            if len(existing) == 1:
                return existing[0]

            if len(existing) > 1:
                preferred = data_path / "metadata.jsonl"

                if preferred.exists():
                    return preferred

                return existing[0]

        return data_path

    def _resolve_image_path(
        self,
        image_path: str,
    ) -> Path:
        path = Path(image_path)

        if path.is_absolute():
            return path

        candidates = [
            self.dataset_root / path,
            self.metadata_path.parent / path,
            Path.cwd() / path,
        ]

        for candidate in candidates:
            if candidate.exists():
                return candidate.resolve()

        return (self.dataset_root / path).resolve()

    # ==================================================================
    # Metadata
    # ==================================================================

    def _parse_metadata_line(
        self,
        line: str,
        line_number: int,
    ) -> tuple[str, str, str]:
        try:
            item = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Invalid JSON at line {line_number} in {self.metadata_path}"
            ) from exc

        if not isinstance(
            item,
            dict,
        ):
            raise ValueError(f"Metadata line {line_number} must contain a JSON object.")

        image_path = (
            item.get("image")
            or item.get("image_path")
            or item.get("file")
            or item.get("filename")
        )

        text = item.get("text") or item.get("caption") or item.get("description")

        label = item.get("label")

        if image_path is None:
            raise ValueError(f"No image path found at line {line_number}.")

        if text is None:
            raise ValueError(f"No caption/text found at line {line_number}.")

        if label is None:
            raise ValueError(f"No label found at line {line_number}.")

        image_path = str(image_path).strip()

        text = str(text).strip().lower()

        label = str(label).strip().lower()

        if not image_path:
            raise ValueError(f"Empty image path at line {line_number}.")

        if not text:
            raise ValueError(f"Empty caption/text at line {line_number}.")

        if not label:
            raise ValueError(f"Empty label at line {line_number}.")

        expected_text = f"a photo of a {label}"
        if text != expected_text:
            raise ValueError(
                f"Caption/label mismatch at line {line_number}: expected "
                f"{expected_text!r}, got {text!r}. Rebuild the dataset metadata."
            )

        return (
            image_path,
            text,
            label,
        )

    def _load_metadata(self) -> None:
        with self.metadata_path.open(
            "r",
            encoding="utf-8",
        ) as f:
            for line_number, line in enumerate(
                f,
                start=1,
            ):
                line = line.strip()

                if not line:
                    continue

                (
                    image_path,
                    text,
                    label,
                ) = self._parse_metadata_line(
                    line,
                    line_number,
                )

                resolved_image_path = self._resolve_image_path(image_path)

                if not resolved_image_path.exists():
                    raise FileNotFoundError(
                        "Image referenced by "
                        "metadata does not exist:\n"
                        f"  metadata: "
                        f"{self.metadata_path}\n"
                        f"  line: {line_number}\n"
                        f"  image: {image_path}\n"
                        f"  resolved: "
                        f"{resolved_image_path}"
                    )

                if not resolved_image_path.is_file():
                    raise ValueError(
                        "Image path referenced by "
                        "metadata is not a file:\n"
                        f"  line: {line_number}\n"
                        f"  path: "
                        f"{resolved_image_path}"
                    )

                self.samples.append(
                    {
                        "image": resolved_image_path,
                        "text": text,
                        "label": label,
                    }
                )

    # ==================================================================
    # Integrity
    # ==================================================================

    def _validate_integrity(self) -> None:
        image_paths = [str(sample["image"]) for sample in self.samples]

        unique_images = set(image_paths)

        if len(unique_images) != len(image_paths):
            duplicate_count = len(image_paths) - len(unique_images)

            raise RuntimeError(
                "Dataset contains duplicate "
                "image paths.\n"
                f"  samples: "
                f"{len(image_paths):,}\n"
                f"  unique images: "
                f"{len(unique_images):,}\n"
                f"  duplicates: "
                f"{duplicate_count:,}"
            )

        for index, sample in enumerate(self.samples):
            image_path = sample["image"]
            text = sample["text"]
            label = sample["label"]

            if not isinstance(
                image_path,
                Path,
            ):
                raise TypeError(f"Sample {index} has invalid image path.")

            if (
                not isinstance(
                    text,
                    str,
                )
                or not text.strip()
            ):
                raise RuntimeError(f"Sample {index} contains an empty caption.")

            if (
                not isinstance(
                    label,
                    str,
                )
                or not label.strip()
            ):
                raise RuntimeError(f"Sample {index} contains an empty label.")

        print(
            "Dataset integrity check passed: "
            f"{len(self.samples):,} unique "
            "image-caption-label pairs."
        )

    # ==================================================================
    # Tokenization
    # ==================================================================

    def _tokenize(
        self,
        text: str,
    ):
        if self.tokenizer is None:
            return None, None

        # SigLIP2 was trained with lowercased text.
        text = text.lower()

        encoded = self.tokenizer(
            text,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )

        input_ids = encoded["input_ids"].squeeze(0).long()

        if "attention_mask" in encoded:
            attention_mask = encoded["attention_mask"].squeeze(0).long()
        else:
            pad_token_id = self.tokenizer.pad_token_id

            if pad_token_id is None:
                attention_mask = torch.ones_like(
                    input_ids,
                    dtype=torch.long,
                )
            else:
                attention_mask = (input_ids != pad_token_id).long()

        if input_ids.ndim != 1:
            raise RuntimeError(
                f"Tokenizer returned input_ids with unexpected shape: {input_ids.shape}"
            )

        if attention_mask.ndim != 1:
            raise RuntimeError(
                "Tokenizer returned "
                "attention_mask with "
                "unexpected shape: "
                f"{attention_mask.shape}"
            )

        if input_ids.shape[0] != self.max_length:
            raise RuntimeError(
                "Unexpected token sequence "
                "length: "
                f"{input_ids.shape[0]} "
                f"(expected {self.max_length})"
            )

        if attention_mask.shape[0] != self.max_length:
            raise RuntimeError(
                "Unexpected attention-mask "
                "length: "
                f"{attention_mask.shape[0]} "
                f"(expected {self.max_length})"
            )

        return (
            input_ids,
            attention_mask,
        )

    # ==================================================================
    # Dataset
    # ==================================================================

    def __len__(self):
        return len(self.samples)

    def __getitem__(
        self,
        idx: int,
    ):
        sample = self.samples[idx]

        image_path = sample["image"]
        text = sample["text"]
        label = sample["label"]

        try:
            if self.gpu_preprocess:
                # Decode JPEG to uint8 with torchvision's C++ image backend.
                # Spatial/color augmentation is batched later on the GPU.
                image = read_image(str(image_path), mode=ImageReadMode.RGB)
            else:
                image = Image.open(image_path).convert("RGB")
                if self.transform is not None:
                    image = self.transform(image)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load image:\n  index: {idx}\n  path: {image_path}"
            ) from exc

        if self.tokenizer is None:
            return {"image": image, "text": text, "label": label}

        if not torch.is_tensor(image):
            raise RuntimeError("Image transform must return a torch.Tensor.")

        class_id = int(sample["label_id"])
        if self.tokenizer is not None:
            input_ids, attention_mask = self._tokens_by_class[class_id]
        else:
            input_ids, attention_mask = None, None

        return {
            "pixel_values": image,
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "text": text,
            "label": label,
            "label_id": class_id,
        }


class SyntheticDataset(Dataset):
    def __init__(
        self,
        num_samples: int = 64,
        image_size: int = 64,
        max_length: int = 32,
        vocab_size: int = 1000,
    ):
        self.num_samples = num_samples
        self.image_size = image_size
        self.max_length = max_length
        self.vocab_size = vocab_size

    def __len__(self):
        return self.num_samples

    def __getitem__(
        self,
        idx: int,
    ):
        pixel_values = torch.randn(
            3,
            self.image_size,
            self.image_size,
        )

        input_ids = torch.randint(
            low=0,
            high=self.vocab_size,
            size=(self.max_length,),
            dtype=torch.long,
        )

        attention_mask = torch.ones(
            self.max_length,
            dtype=torch.long,
        )

        return {
            "pixel_values": pixel_values,
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "text": f"synthetic caption {idx}",
            "label": str(idx),
        }
