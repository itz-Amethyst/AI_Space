from __future__ import annotations

"""Pinned, deterministic two-way preparation for the CMC ImageNet-100 copy.

All 131,689 source examples are pooled (126,689 rows from the Hugging Face
source ``train`` partition plus 5,000 rows from its source ``validation``
partition). The combined pool is stratified once into exactly two experiment
roles: 80% model training and 20% final held-out testing. There is no validation
folder, validation loader, or validation-based checkpoint selection.

The source images have already been resized so their shorter side is 160px.
Training transforms resize/crop to the model's 224px input, but upsampling
cannot recover source detail that is not present in the mirror.
"""

import json
import random
import shutil
from collections import Counter, defaultdict
from io import BytesIO
from pathlib import Path
from typing import Iterable

from PIL import Image

DATASET_ID = "clane9/imagenet-100"
DATASET_REVISION = "dd6859fcd34d100536a604f715357462f829bcf5"
EXPECTED_SOURCE_TRAIN = 126_689
# This is an upstream Hugging Face partition count, not an experiment validation set.
EXPECTED_SOURCE_VALIDATION = 5_000
EXPECTED_SOURCE_TOTAL = EXPECTED_SOURCE_TRAIN + EXPECTED_SOURCE_VALIDATION
EXPECTED_CLASSES = 100
MIN_PARQUET_SHARD_BYTES = 1_000_000
TEST_FRACTION = 0.20
SPLIT_SEED = 42

TRAIN_FILES = tuple(f"data/train-{i:05d}-of-00017.parquet" for i in range(17))
SOURCE_HF_VALIDATION_FILES = ("data/validation-00000-of-00001.parquet",)
# The upstream shard is read only as source data and pooled before the
# experiment's train/test split. No VALIDATION_FILES output split is produced.
ALL_PARQUET_FILES = TRAIN_FILES + SOURCE_HF_VALIDATION_FILES


def canonical_class_name(value: object, class_label_names: list[str] | None = None) -> str:
    """Resolve ClassLabel integers and canonicalize aliases to the first English name."""
    if value is None:
        raise ValueError("ImageNet-100 row contains an empty label")
    if isinstance(value, bytes):
        value = value.decode("utf-8")
    if isinstance(value, int):
        if class_label_names is None or value < 0 or value >= len(class_label_names):
            raise ValueError(
                f"Numeric label {value} has no verified ClassLabel mapping; refusing to guess"
            )
        value = class_label_names[value]
    label = str(value).strip().lower()
    if not label:
        raise ValueError("ImageNet-100 row contains a blank label")
    label = label.split(",", 1)[0].strip().replace("_", " ")
    if not label:
        raise ValueError(f"Could not canonicalize class label: {value!r}")
    return label


def _get_parquet_api():
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise ImportError("ImageNet-100 preparation requires pyarrow==19.0.1") from exc
    return pq


def expected_files_present(parquet_root: str | Path) -> bool:
    root = Path(parquet_root)
    for filename in ALL_PARQUET_FILES:
        direct = root / filename
        flat = root / Path(filename).name
        candidate = direct if direct.is_file() else flat
        if not candidate.is_file() or candidate.stat().st_size < MIN_PARQUET_SHARD_BYTES:
            return False
    return True


def _locate_file(parquet_root: Path, relative: str) -> Path:
    direct = parquet_root / relative
    if direct.is_file():
        return direct
    flat = parquet_root / Path(relative).name
    if flat.is_file():
        return flat
    raise FileNotFoundError(f"Missing pinned ImageNet-100 parquet shard: {relative}")


def _schema_metadata(pq, file_path: Path) -> tuple[list[str], list[str]]:
    parquet = pq.ParquetFile(file_path)
    names = parquet.schema_arrow.names
    if not {"image", "label"}.issubset(names):
        raise RuntimeError(f"{file_path.name} must contain image and label columns; found {names}")
    from data.parquet_labels import class_names_from_huggingface_metadata

    label_names = class_names_from_huggingface_metadata(parquet.schema_arrow.metadata)
    if label_names is None:
        raise RuntimeError(
            f"{file_path.name} has no Hugging Face ClassLabel metadata. Refusing to infer the 100-class mapping."
        )
    if len(label_names) != EXPECTED_CLASSES:
        raise RuntimeError(
            f"{file_path.name} exposes {len(label_names)} ClassLabel names; expected {EXPECTED_CLASSES}."
        )
    return names, label_names


def _image_from_parquet(value: object) -> Image.Image:
    if isinstance(value, dict):
        raw = value.get("bytes")
        if raw is not None:
            with Image.open(BytesIO(raw)) as image:
                return image.convert("RGB")
        path = value.get("path")
        if path:
            with Image.open(path) as image:
                return image.convert("RGB")
    if isinstance(value, bytes):
        with Image.open(BytesIO(value)) as image:
            return image.convert("RGB")
    raise TypeError(f"Unsupported Parquet image representation: {type(value).__name__}")


def _write_jsonl(path: Path, rows: Iterable[dict]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
        handle.flush()
    temporary.replace(path)
    return count


def _clean_dataset_root(root: Path) -> None:
    # Explicitly delete the former three-way layout so no stale val/ folder can
    # survive a schema upgrade and accidentally be mistaken for an active split.
    for split in ("train", "val", "validation", "test", ".source_staging"):
        path = root / split
        if path.exists():
            shutil.rmtree(path)
    (root / "dataset_info.json").unlink(missing_ok=True)


def _extract_split(
    pq,
    parquet_files: list[Path],
    output_image_dir: Path,
    *,
    split_name: str,
    expected_rows: int,
    reference_label_names: list[str],
) -> tuple[list[dict], Counter]:
    output_image_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    counts: Counter = Counter()
    written = 0

    print(f"\nExtracting Hugging Face source partition {split_name}: {expected_rows:,} images")
    for shard_path in parquet_files:
        parquet = pq.ParquetFile(shard_path)
        from data.parquet_labels import class_names_from_huggingface_metadata

        shard_label_names = class_names_from_huggingface_metadata(parquet.schema_arrow.metadata)
        if shard_label_names != reference_label_names:
            raise RuntimeError(f"ClassLabel order mismatch in {shard_path.name}")
        for batch in parquet.iter_batches(columns=["image", "label"], batch_size=256):
            for record in batch.to_pylist():
                try:
                    label = canonical_class_name(record.get("label"), reference_label_names)
                    image = _image_from_parquet(record.get("image"))
                    if image.width < 1 or image.height < 1:
                        raise ValueError("zero-sized image")
                    filename = f"{written:07d}.jpg"
                    image.save(output_image_dir / filename, format="JPEG", quality=95, optimize=False)
                    rows.append({
                        "image": f"images/{filename}",
                        "label": label,
                        "text": f"a photo of a {label}",
                    })
                    counts[label] += 1
                    written += 1
                except Exception as exc:
                    raise RuntimeError(
                        f"Failed to extract {split_name} image {written + 1} from {shard_path.name}: {exc}"
                    ) from exc
    if written != expected_rows:
        raise RuntimeError(
            f"ImageNet-100 source {split_name} row count mismatch: wrote {written:,}, expected {expected_rows:,}"
        )
    expected_names = {canonical_class_name(x) for x in reference_label_names}
    if set(counts) != expected_names:
        missing = sorted(expected_names - set(counts))
        extra = sorted(set(counts) - expected_names)
        raise RuntimeError(f"Class coverage mismatch in source {split_name}: missing={missing}, extra={extra}")
    return rows, counts


def _stratified_train_test(
    source_rows: list[dict], *, test_fraction: float, seed: int
) -> tuple[list[dict], list[dict], dict[str, int], dict[str, int]]:
    """Make a deterministic per-class split without changing image paths."""
    if not 0.0 < test_fraction < 1.0:
        raise ValueError("test_fraction must be between 0 and 1")
    by_class: dict[str, list[dict]] = defaultdict(list)
    for row in source_rows:
        by_class[str(row["label"])].append(row)
    rng = random.Random(seed)
    train_rows: list[dict] = []
    test_rows: list[dict] = []
    per_class_train: dict[str, int] = {}
    per_class_test: dict[str, int] = {}
    for class_name in sorted(by_class):
        records = list(by_class[class_name])
        if len(records) < 2:
            raise RuntimeError(
                f"Class {class_name!r} has fewer than two images; cannot make train/test split"
            )
        rng.shuffle(records)
        test_count = max(1, int(round(len(records) * test_fraction)))
        if test_count >= len(records):
            raise RuntimeError(f"Not enough samples in class {class_name!r} for the requested split")
        selected_test = records[:test_count]
        selected_train = records[test_count:]
        test_rows.extend(selected_test)
        train_rows.extend(selected_train)
        per_class_train[class_name] = len(selected_train)
        per_class_test[class_name] = len(selected_test)
    rng.shuffle(train_rows)
    rng.shuffle(test_rows)
    return train_rows, test_rows, per_class_train, per_class_test


def _atomic_json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
        handle.flush()
    temporary.replace(path)


def _move_selected_rows(
    rows: list[dict], *, source_dir: Path, destination_dir: Path, split_name: str
) -> None:
    destination_dir.mkdir(parents=True, exist_ok=True)
    for row in rows:
        relative = Path(str(row["image"]))
        if relative.parts[:1] != ("images",) or len(relative.parts) != 2:
            raise RuntimeError(f"Unexpected {split_name} source path: {row['image']!r}")
        source_image = source_dir / relative.name
        destination_image = destination_dir / relative.name
        if not source_image.is_file() or destination_image.exists():
            raise RuntimeError(f"Could not isolate {split_name} image: {source_image} -> {destination_image}")
        source_image.replace(destination_image)
        row["image"] = f"images/{destination_image.name}"


def _merge_source_partition(
    rows: list[dict], *, source_dir: Path, destination_dir: Path, prefix: str
) -> list[dict]:
    """Move one source partition into the combined pool with collision-free names."""
    destination_dir.mkdir(parents=True, exist_ok=True)
    merged: list[dict] = []
    for row in rows:
        relative = Path(str(row["image"]))
        if relative.parts[:1] != ("images",) or len(relative.parts) != 2:
            raise RuntimeError(f"Unexpected source image path: {row['image']!r}")
        source_image = source_dir / relative.name
        destination_name = f"{prefix}_{relative.name}"
        destination_image = destination_dir / destination_name
        if not source_image.is_file() or destination_image.exists():
            raise RuntimeError(f"Could not merge source image: {source_image} -> {destination_image}")
        source_image.replace(destination_image)
        merged_row = dict(row)
        merged_row["image"] = f"images/{destination_name}"
        merged.append(merged_row)
    return merged


def prepare_imagenet100(
    parquet_root: str | Path,
    output_root: str | Path,
    *,
    clean: bool = False,
    test_fraction: float = TEST_FRACTION,
    seed: int = SPLIT_SEED,
) -> dict:
    """Extract both HF source partitions and produce only train/ and test/."""
    pq = _get_parquet_api()
    parquet_root = Path(parquet_root)
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    if not expected_files_present(parquet_root):
        missing = [item for item in ALL_PARQUET_FILES if not _locate_exists(parquet_root, item)]
        raise FileNotFoundError(f"ImageNet-100 Parquet download incomplete. Missing: {missing[:5]}")
    if not 0.0 < test_fraction < 1.0:
        raise ValueError("test_fraction must be between 0 and 1")
    existing_output = any((output_root / split).exists() for split in ("train", "val", "validation", "test", ".source_staging"))
    existing_manifest = (output_root / "dataset_info.json").exists()
    if clean:
        _clean_dataset_root(output_root)
    elif existing_output or existing_manifest:
        raise FileExistsError(
            f"Prepared dataset artifacts already exist under {output_root}. "
            "Pass clean=True only when intentionally rebuilding the dataset."
        )

    train_files = [_locate_file(parquet_root, item) for item in TRAIN_FILES]
    source_hf_validation_files = [_locate_file(parquet_root, item) for item in SOURCE_HF_VALIDATION_FILES]
    all_files = train_files + source_hf_validation_files
    maps = [_schema_metadata(pq, path)[1] for path in all_files]
    reference_names = maps[0]
    for path, names in zip(all_files[1:], maps[1:]):
        if names != reference_names:
            raise RuntimeError(f"ClassLabel ordering differs in {path.name}")
    canonical_names = [canonical_class_name(name) for name in reference_names]
    if len(set(canonical_names)) != EXPECTED_CLASSES:
        raise RuntimeError("The source's ClassLabel names do not map to 100 unique canonical class names")

    staging_root = output_root / ".source_staging"
    source_train_rows, source_train_counts = _extract_split(
        pq, train_files, staging_root / "source_train" / "images",
        split_name="train", expected_rows=EXPECTED_SOURCE_TRAIN,
        reference_label_names=reference_names,
    )
    source_hf_validation_rows, source_hf_validation_counts = _extract_split(
        pq, source_hf_validation_files, staging_root / "source_hf_validation" / "images",
        split_name="original validation (merged into the experiment pool)",
        expected_rows=EXPECTED_SOURCE_VALIDATION,
        reference_label_names=reference_names,
    )
    if EXPECTED_SOURCE_VALIDATION % EXPECTED_CLASSES != 0:
        raise RuntimeError("Pinned Hugging Face source-validation partition is expected to be class-balanced")
    expected_source_hf_validation_per_class = EXPECTED_SOURCE_VALIDATION // EXPECTED_CLASSES
    if any(source_hf_validation_counts[name] != expected_source_hf_validation_per_class for name in canonical_names):
        bad = {
            name: source_hf_validation_counts[name] for name in canonical_names
            if source_hf_validation_counts[name] != expected_source_hf_validation_per_class
        }
        raise RuntimeError(
            f"Expected exactly {expected_source_hf_validation_per_class} original source-validation images per class; got {bad}"
        )

    # Merge both Hugging Face partitions into one pool before making the only
    # train/test split. Prefixes prevent the two source partitions' local image
    # counters from generating colliding filenames.
    train_image_dir = output_root / "train" / "images"
    merged_train_rows = _merge_source_partition(
        source_train_rows,
        source_dir=staging_root / "source_train" / "images",
        destination_dir=train_image_dir,
        prefix="hftrain",
    )
    merged_hf_validation_rows = _merge_source_partition(
        source_hf_validation_rows,
        source_dir=staging_root / "source_hf_validation" / "images",
        destination_dir=train_image_dir,
        prefix="hfsourceval",
    )
    all_source_rows = merged_train_rows + merged_hf_validation_rows
    all_source_counts: Counter = Counter(source_train_counts)
    all_source_counts.update(source_hf_validation_counts)
    if len(all_source_rows) != EXPECTED_SOURCE_TOTAL or sum(all_source_counts.values()) != EXPECTED_SOURCE_TOTAL:
        raise RuntimeError("Combined source pool does not match the pinned 131,689-image total")

    train_rows, test_rows, per_class_train, per_class_test = _stratified_train_test(
        all_source_rows, test_fraction=test_fraction, seed=seed
    )
    for class_name in canonical_names:
        if per_class_train[class_name] + per_class_test[class_name] != all_source_counts[class_name]:
            raise RuntimeError(f"Train/test split count mismatch for class {class_name!r}")

    _move_selected_rows(
        test_rows,
        source_dir=train_image_dir,
        destination_dir=output_root / "test" / "images",
        split_name="test",
    )
    train_count = _write_jsonl(output_root / "train" / "metadata.jsonl", train_rows)
    test_count = _write_jsonl(output_root / "test" / "metadata.jsonl", test_rows)
    if train_count + test_count != EXPECTED_SOURCE_TOTAL:
        raise RuntimeError("Prepared train/test totals do not account for every source image")

    # Remove extraction staging directories before committing. Only train/ and
    # test/ remain as prepared dataset roles.
    shutil.rmtree(staging_root, ignore_errors=True)
    if (output_root / "val").exists() or (output_root / "validation").exists():
        raise RuntimeError("Unexpected validation directory remains in two-way dataset output")

    manifest = {
        "schema_version": 4,
        "dataset_type": "ImageNet-100",
        "dataset_id": DATASET_ID,
        "dataset_revision": DATASET_REVISION,
        "source_homepage": "https://github.com/HobbitLong/CMC",
        "source_sample_count": EXPECTED_SOURCE_TOTAL,
        "source_partitions_merged_before_split": {
            "huggingface_train": {
                "samples": EXPECTED_SOURCE_TRAIN,
                "per_class": dict(source_train_counts),
            },
            "huggingface_original_validation_merged_into_pool": {
                "samples": EXPECTED_SOURCE_VALIDATION,
                "per_class": dict(source_hf_validation_counts),
            },
        },
        "source_image_shorter_side_px": 160,
        "model_input_size_px": 224,
        "train_fraction_of_combined_source": 1.0 - test_fraction,
        "test_fraction_of_combined_source": test_fraction,
        "split_seed": seed,
        "class_count": EXPECTED_CLASSES,
        "class_names": sorted(canonical_names),
        "classlabel_names_in_source_order": reference_names,
        "class_to_id": {name: index for index, name in enumerate(sorted(canonical_names))},
        "combined_source_per_class": dict(all_source_counts),
        "train": {
            "samples": train_count,
            "selection_role": "optimization_only",
            "per_class": per_class_train,
        },
        "test": {
            "samples": test_count,
            "selection_role": "final_once_only_never_used_for_model_selection",
            "per_class": per_class_test,
        },
        "parquet_files": list(ALL_PARQUET_FILES),
        "caption_format": "a photo of a {class_name}",
        "metadata_format": "jsonl",
        "image_format": "JPEG quality 95",
        "label_format": "canonical first English ClassLabel alias",
    }
    _atomic_json(output_root / "dataset_info.json", manifest)
    print(
        f"ImageNet-100 ready | classes={EXPECTED_CLASSES} | combined_source={EXPECTED_SOURCE_TOTAL:,} | "
        f"train={train_count:,} ({1.0-test_fraction:.0%}) | test={test_count:,} ({test_fraction:.0%})"
    )
    return manifest


def _locate_exists(parquet_root: Path, relative: str) -> bool:
    return (parquet_root / relative).is_file() or (parquet_root / Path(relative).name).is_file()
