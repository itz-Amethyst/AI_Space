from __future__ import annotations

import torch
import torch.nn.functional as F
from torchvision.transforms import InterpolationMode
from torchvision.transforms.functional import resize


class DataCollator:
    """Stack batches while bounding raw uint8 images before GPU transfer.

    GPU preprocessing uses a common batch canvas. Oversized RGB images are
    resized on the CPU with their aspect ratio preserved, then edge-padded.
    Already transformed floating-point images are stacked without modification.
    """

    def __init__(self, max_raw_image_side: int = 384):
        max_raw_image_side = int(max_raw_image_side)
        if max_raw_image_side < 256:
            raise ValueError("max_raw_image_side must be at least 256 for 256px training")
        self.max_raw_image_side = max_raw_image_side

    def _bound_image_size(self, image: torch.Tensor, index: int) -> torch.Tensor:
        if not torch.is_tensor(image):
            raise TypeError(f"Sample {index}: pixel_values must be a torch.Tensor")
        if image.ndim != 3:
            raise ValueError(f"Sample {index}: expected [C,H,W], got {tuple(image.shape)}")
        if image.shape[0] != 3:
            raise ValueError(f"Sample {index}: expected 3 RGB channels, got {image.shape[0]}")
        height, width = int(image.shape[-2]), int(image.shape[-1])
        if height < 1 or width < 1:
            raise ValueError(f"Sample {index}: image has empty dimensions {height}x{width}")
        if image.dtype != torch.uint8:
            return image
        longest_edge = max(height, width)
        if longest_edge <= self.max_raw_image_side:
            return image.contiguous()

        scale = self.max_raw_image_side / float(longest_edge)
        resized_height = max(1, min(self.max_raw_image_side, int(round(height * scale))))
        resized_width = max(1, min(self.max_raw_image_side, int(round(width * scale))))
        # Tensor resize preserves uint8, avoiding a full-resolution float32 copy.
        return resize(
            image,
            [resized_height, resized_width],
            interpolation=InterpolationMode.BICUBIC,
            antialias=True,
        ).contiguous()

    def _stack_pixel_values(self, batch: list[dict]) -> tuple[torch.Tensor, torch.Tensor]:
        images = [self._bound_image_size(sample["pixel_values"], i) for i, sample in enumerate(batch)]
        dtypes = {image.dtype for image in images}
        if len(dtypes) != 1:
            raise TypeError(f"A batch cannot mix pixel dtypes: {sorted(map(str, dtypes))}")

        # Capture true dimensions after max-side bounding but before padding.
        # GPUTrainAugment uses these to avoid sampling into the padded canvas.
        image_sizes = torch.tensor(
            [(int(image.shape[-2]), int(image.shape[-1])) for image in images],
            dtype=torch.int32,
        )
        shapes = {tuple(image.shape) for image in images}
        if len(shapes) == 1:
            return torch.stack(images).contiguous(), image_sizes

        if images[0].dtype != torch.uint8:
            raise ValueError(
                "Fixed-size floating-point CPU transforms produced different image shapes: "
                f"{sorted(shapes)}"
            )

        canvas_side = max(max(int(image.shape[-2]), int(image.shape[-1])) for image in images)
        padded = []
        for image in images:
            height, width = int(image.shape[-2]), int(image.shape[-1])
            pad = (0, canvas_side - width, 0, canvas_side - height)
            padded.append(F.pad(image, pad, mode="replicate") if any(pad) else image)
        return torch.stack(padded).contiguous(), image_sizes

    def __call__(self, batch: list[dict]) -> dict[str, torch.Tensor | list[str]]:
        if not batch:
            raise ValueError("DataCollator received an empty batch")
        labels = (
            torch.tensor([sample["label_id"] for sample in batch], dtype=torch.long)
            if all("label_id" in sample for sample in batch)
            else [sample["label"] for sample in batch]
        )
        pixel_values, image_sizes = self._stack_pixel_values(batch)
        return {
            "pixel_values": pixel_values,
            "image_sizes": image_sizes,
            "input_ids": torch.stack([sample["input_ids"] for sample in batch]),
            "attention_mask": torch.stack([sample["attention_mask"] for sample in batch]),
            "labels": labels,
        }
