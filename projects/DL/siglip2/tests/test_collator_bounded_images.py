from __future__ import annotations

import torch

from data.collator import DataCollator


def _sample(image, index):
    return {
        "pixel_values": image,
        "input_ids": torch.tensor([index, 0], dtype=torch.long),
        "attention_mask": torch.tensor([1, 0], dtype=torch.long),
        "label": f"class_{index}",
        "label_id": index,
    }


def test_uint8_oversized_images_are_resized_before_batch_stacking():
    collator = DataCollator(max_raw_image_side=384)
    batch = collator(
        [
            _sample(torch.randint(0, 256, (3, 347, 400), dtype=torch.uint8), 0),
            _sample(torch.randint(0, 256, (3, 375, 500), dtype=torch.uint8), 1),
            _sample(torch.randint(0, 256, (3, 3008, 3008), dtype=torch.uint8), 2),
        ]
    )
    assert batch["pixel_values"].shape == (3, 3, 384, 384)
    assert batch["pixel_values"].dtype == torch.uint8
    assert batch["image_sizes"].tolist() == [[333, 384], [288, 384], [384, 384]]
    assert batch["input_ids"].shape == (3, 2)
    assert batch["labels"].tolist() == [0, 1, 2]


def test_fixed_size_float_cpu_transform_path_is_unchanged():
    collator = DataCollator()
    images = [
        torch.rand(3, 256, 256, dtype=torch.float32),
        torch.rand(3, 256, 256, dtype=torch.float32),
    ]
    batch = collator([_sample(images[0], 0), _sample(images[1], 1)])
    assert batch["pixel_values"].shape == (2, 3, 256, 256)
    assert batch["pixel_values"].dtype == torch.float32
    assert batch["image_sizes"].tolist() == [[256, 256], [256, 256]]
    assert torch.equal(batch["pixel_values"][0], images[0])


def test_uint8_mixed_aspect_ratios_are_edge_padded_without_stretching():
    collator = DataCollator(max_raw_image_side=384)
    tall = torch.full((3, 384, 192), 17, dtype=torch.uint8)
    wide = torch.full((3, 192, 384), 29, dtype=torch.uint8)
    batch = collator([_sample(tall, 0), _sample(wide, 1)])
    assert batch["pixel_values"].shape == (2, 3, 384, 384)
    assert batch["image_sizes"].tolist() == [[384, 192], [192, 384]]
    assert torch.all(batch["pixel_values"][0, :, :, 200:] == 17)
    assert torch.all(batch["pixel_values"][1, :, 200:, :] == 29)
