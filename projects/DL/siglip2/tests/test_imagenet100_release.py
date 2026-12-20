from __future__ import annotations

import io
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from PIL import Image

import data.imagenet100 as imagenet100
from configs.imagenet100_a100 import get_config
from data.transforms import get_imagenet100_train_transforms
from data.dataset import ImageCaptionDataset


def _jpeg_bytes(color: tuple[int, int, int]) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (40, 32), color).save(buffer, format="JPEG", quality=90)
    return buffer.getvalue()


class _FakeBatch:
    def __init__(self, rows):
        self._rows = rows

    def to_pylist(self):
        return list(self._rows)


class _FakeParquetFile:
    def __init__(self, path: str | Path, rows_by_name, label_metadata):
        self.path = Path(path)
        self.rows_by_name = rows_by_name
        self.schema_arrow = SimpleNamespace(
            names=["image", "label"],
            metadata={b"huggingface": json.dumps(label_metadata).encode("utf-8")},
        )

    def iter_batches(self, columns=None, batch_size=256):
        assert columns == ["image", "label"]
        assert batch_size == 256
        yield _FakeBatch(self.rows_by_name[self.path.name])


class _FakeParquetAPI:
    def __init__(self, rows_by_name, label_metadata):
        self.rows_by_name = rows_by_name
        self.label_metadata = label_metadata

    def ParquetFile(self, path):
        return _FakeParquetFile(path, self.rows_by_name, self.label_metadata)


def test_release_config_is_six_hour_scratch_b16_profile():
    cfg = get_config()
    assert cfg.variant == "siglip2_inspired_vit_b16_imagenet100_scratch"
    assert (cfg.image_size, cfg.patch_size) == (224, 16)
    assert (cfg.hidden_size, cfg.intermediate_size, cfg.num_layers, cfg.num_heads) == (768, 3072, 12, 12)
    assert cfg.projection_size == 768
    assert cfg.per_device_batch_size == 256
    assert cfg.gradient_accumulation_steps == 1
    assert cfg.amp_dtype == "bfloat16" and not cfg.fp16
    assert cfg.epochs == 80
    assert cfg.max_training_seconds == 5 * 60 * 60 + 10 * 60
    assert not cfg.validate_during_training and not cfg.validate_at_end
    assert cfg.eval_every == 0
    assert cfg.val_data_path == ""
    assert cfg.gpu_augment is True
    assert cfg.gpu_augmentation_profile == "gpu_valid_crop_flip_color_erasing_v2"
    assert cfg.num_workers == 8
    assert cfg.loader_prefetch_factor == 2
    assert cfg.wandb_enabled
    assert cfg.phase2_per_device_batch_size == 128  # not used by the production Phase-1 run


def test_augmentation_order_and_output_are_valid():
    transform = get_imagenet100_train_transforms(224)
    names = [type(op).__name__ for op in transform.transforms]
    assert names == [
        "RandomResizedCrop",
        "RandomHorizontalFlip",
        "RandAugment",
        "ToTensor",
        "Normalize",
        "RandomErasing",
    ]
    crop, flip, randaugment, _to_tensor, normalize, erase = transform.transforms
    assert crop.size == (224, 224)
    assert crop.scale == (0.65, 1.0)
    assert flip.p == 0.5
    assert randaugment.num_ops == 2 and randaugment.magnitude == 7
    assert tuple(normalize.mean) == (0.5, 0.5, 0.5)
    assert tuple(normalize.std) == (0.5, 0.5, 0.5)
    assert erase.p == 0.15 and erase.value == 0.0

    output = transform(Image.new("RGB", (160, 213), (120, 80, 40)))
    assert output.shape == (3, 224, 224)
    assert output.dtype == torch.float32
    assert torch.isfinite(output).all()
    assert float(output.min()) >= -1.0 and float(output.max()) <= 1.0


def test_pinned_dataset_files_and_xet_download_contract():
    assert imagenet100.DATASET_ID == "clane9/imagenet-100"
    assert imagenet100.DATASET_REVISION == "dd6859fcd34d100536a604f715357462f829bcf5"
    assert len(imagenet100.TRAIN_FILES) == 17
    assert imagenet100.SOURCE_HF_VALIDATION_FILES == ("data/validation-00000-of-00001.parquet",)
    assert not hasattr(imagenet100, "VALIDATION_FILES")
    assert len(imagenet100.ALL_PARQUET_FILES) == 18

    project_root = Path(__file__).resolve().parents[1]
    modal_source = (project_root / "train_modal.py").read_text(encoding="utf-8")
    assert '"huggingface_hub==0.30.2"' in modal_source
    assert '"hf-xet>=1.7.0,<2.0"' in modal_source
    assert "cpu=0.125" in modal_source
    assert "memory=128" in modal_source
    assert '"HF_HUB_DISABLE_XET": "0"' in modal_source
    train_source = (project_root / "train.py").read_text(encoding="utf-8")
    assert "from huggingface_hub import snapshot_download" in train_source
    assert "revision=HF_DATASET_REVISION" in train_source
    assert "max_workers=8" in train_source


def test_stratified_train_test_split_is_deterministic_and_preserves_every_sample():
    rows = []
    for label in ("cat", "dog", "bird"):
        for index in range(20):
            rows.append({"image": f"images/{label}-{index}.jpg", "label": label, "text": f"a photo of a {label}"})
    train_a, test_a, train_counts_a, test_counts_a = imagenet100._stratified_train_test(
        rows, test_fraction=0.2, seed=42
    )
    train_b, test_b, train_counts_b, test_counts_b = imagenet100._stratified_train_test(
        rows, test_fraction=0.2, seed=42
    )
    assert train_a == train_b and test_a == test_b
    assert train_counts_a == train_counts_b == {"cat": 16, "dog": 16, "bird": 16}
    assert test_counts_a == test_counts_b == {"cat": 4, "dog": 4, "bird": 4}
    assert len(train_a) == 48 and len(test_a) == 12
    assert {row["label"] for row in test_a} == {"cat", "dog", "bird"}
    assert {row["image"] for row in train_a}.isdisjoint(
        {row["image"] for row in test_a}
    )
    assert len(train_a) + len(test_a) == len(rows)


def test_prepare_imagenet100_extracts_and_physically_separates_splits(tmp_path, monkeypatch):
    # Shrink the pinned source dimensions for a fast synthetic extraction test.
    monkeypatch.setattr(imagenet100, "EXPECTED_CLASSES", 2)
    monkeypatch.setattr(imagenet100, "EXPECTED_SOURCE_TRAIN", 10)
    monkeypatch.setattr(imagenet100, "EXPECTED_SOURCE_VALIDATION", 4)
    monkeypatch.setattr(imagenet100, "EXPECTED_SOURCE_TOTAL", 14)
    monkeypatch.setattr(imagenet100, "TRAIN_FILES", ("data/train-a.parquet", "data/train-b.parquet"))
    monkeypatch.setattr(imagenet100, "SOURCE_HF_VALIDATION_FILES", ("data/validation.parquet",))
    monkeypatch.setattr(
        imagenet100,
        "ALL_PARQUET_FILES",
        ("data/train-a.parquet", "data/train-b.parquet", "data/validation.parquet"),
    )
    monkeypatch.setattr(imagenet100, "MIN_PARQUET_SHARD_BYTES", 1)

    label_metadata = {
        "info": {
            "features": {
                "image": {"_type": "Image"},
                "label": {"_type": "ClassLabel", "names": ["cat, feline", "dog, canine"]},
            }
        }
    }
    rows_by_name = {
        "train-a.parquet": [
            {"image": {"bytes": _jpeg_bytes((255, 0, 0)), "path": None}, "label": 0},
            {"image": {"bytes": _jpeg_bytes((240, 10, 10)), "path": None}, "label": 0},
            {"image": {"bytes": _jpeg_bytes((225, 20, 20)), "path": None}, "label": 0},
            {"image": {"bytes": _jpeg_bytes((0, 255, 0)), "path": None}, "label": 1},
            {"image": {"bytes": _jpeg_bytes((10, 240, 10)), "path": None}, "label": 1},
        ],
        "train-b.parquet": [
            {"image": {"bytes": _jpeg_bytes((200, 30, 30)), "path": None}, "label": 0},
            {"image": {"bytes": _jpeg_bytes((0, 200, 0)), "path": None}, "label": 1},
            {"image": {"bytes": _jpeg_bytes((0, 180, 0)), "path": None}, "label": 1},
            {"image": {"bytes": _jpeg_bytes((0, 160, 0)), "path": None}, "label": 1},
            {"image": {"bytes": _jpeg_bytes((0, 140, 0)), "path": None}, "label": 1},
        ],
        "validation.parquet": [
            {"image": {"bytes": _jpeg_bytes((100, 0, 0)), "path": None}, "label": 0},
            {"image": {"bytes": _jpeg_bytes((110, 0, 0)), "path": None}, "label": 0},
            {"image": {"bytes": _jpeg_bytes((0, 100, 0)), "path": None}, "label": 1},
            {"image": {"bytes": _jpeg_bytes((0, 110, 0)), "path": None}, "label": 1},
        ],
    }
    parquet_root = tmp_path / "parquet"
    for relative in imagenet100.ALL_PARQUET_FILES:
        path = parquet_root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"mock-parquet")
    monkeypatch.setattr(
        imagenet100,
        "_get_parquet_api",
        lambda: _FakeParquetAPI(rows_by_name, label_metadata),
    )

    output_root = tmp_path / "prepared"
    # Simulate the prior three-way dataset living on the existing Modal Volume.
    for legacy_split in ("train", "val", "validation", "test"):
        legacy_dir = output_root / legacy_split
        legacy_dir.mkdir(parents=True, exist_ok=True)
        (legacy_dir / "stale.marker").write_text("old split", encoding="utf-8")
    manifest = imagenet100.prepare_imagenet100(
        parquet_root,
        output_root,
        clean=True,
        test_fraction=0.2,
        seed=42,
    )
    assert manifest["class_names"] == ["cat", "dog"]
    assert manifest["schema_version"] == 4
    assert manifest["source_sample_count"] == 14
    assert "validation" not in manifest
    assert manifest["train"]["samples"] == 11
    assert manifest["test"]["samples"] == 3
    assert manifest["source_partitions_merged_before_split"]["huggingface_train"]["per_class"] == {"cat": 4, "dog": 6}
    assert manifest["source_partitions_merged_before_split"]["huggingface_original_validation_merged_into_pool"]["per_class"] == {"cat": 2, "dog": 2}
    assert manifest["train"]["per_class"] == {"cat": 5, "dog": 6}
    assert manifest["test"]["per_class"] == {"cat": 1, "dog": 2}

    split_image_sets = {}
    for split, expected_count in (("train", 11), ("test", 3)):
        split_dir = output_root / split
        metadata_rows = [
            json.loads(line)
            for line in (split_dir / "metadata.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        images = list((split_dir / "images").glob("*.jpg"))
        assert len(metadata_rows) == expected_count
        assert len(images) == expected_count
        assert all((split_dir / row["image"]).is_file() for row in metadata_rows)
        assert {row["label"] for row in metadata_rows} == {"cat", "dog"}
        split_image_sets[split] = {path.read_bytes() for path in images}

        # Exercise the exact dataset loader/path resolver used by training and
        # final evaluation, not only the manifest's relative paths.
        loaded = ImageCaptionDataset(str(split_dir))
        assert len(loaded) == expected_count
        sample = loaded[0]
        assert isinstance(sample["image"], Image.Image)
        assert sample["image"].mode == "RGB"

    # The source HF validation partition was merged into the combined pool
    # before the only stratified split. No validation output role/directory exists.
    assert len(split_image_sets["train"].intersection(split_image_sets["test"])) == 0
    assert not (output_root / "val").exists()
    assert not (output_root / "validation").exists()
    assert not (output_root / ".source_staging").exists()
    assert len(list((output_root / "train" / "images").glob("*.jpg"))) == 11
    assert len(list((output_root / "test" / "images").glob("*.jpg"))) == 3
    assert imagenet100.expected_files_present(parquet_root)


def test_release_does_not_enable_mixup_or_cutmix_without_soft_siglip_targets():
    transform = get_imagenet100_train_transforms(224)
    names = [type(op).__name__ for op in transform.transforms]
    assert "MixUp" not in names and "CutMix" not in names


def test_training_prompt_vocabulary_is_derived_from_manifest_and_train_only(tmp_path, monkeypatch):
    import train as train_module
    from train import read_class_names
    monkeypatch.setattr(train_module, "EXPECTED_CLASSES", 2)

    dataset_root = tmp_path / "dataset"
    train_dir = dataset_root / "train"
    train_dir.mkdir(parents=True)
    (dataset_root / "dataset_info.json").write_text(json.dumps({
        "class_names": ["cat", "dog"],
        "train": {"samples": 3},
    }), encoding="utf-8")
    train_rows = [
        {"image": "images/a.jpg", "label": "cat", "text": "a photo of a cat"},
        {"image": "images/b.jpg", "label": "cat", "text": "a photo of a cat"},
        {"image": "images/c.jpg", "label": "dog", "text": "a photo of a dog"},
    ]
    (train_dir / "metadata.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in train_rows), encoding="utf-8"
    )
    # Deliberately do not create test metadata: constructing training prompts
    # must not read any final-test labels.
    class_names, train_counts = read_class_names(dataset_root)
    assert class_names == ["cat", "dog"]
    assert train_counts == {"cat": 2, "dog": 1}


def test_imagenet100_gpu_pipeline_and_text_dedup_are_enabled():
    from configs.imagenet100_a100 import get_config

    config = get_config()
    assert config.gpu_augment is True
    assert config.gpu_augmentation_profile == "gpu_valid_crop_flip_color_erasing_v2"
    assert config.deduplicate_class_prompt_text is True
    assert config.num_workers == 8
    assert config.loader_prefetch_factor == 2
    assert config.compile_model is False
