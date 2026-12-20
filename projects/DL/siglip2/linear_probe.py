from __future__ import annotations

"""linear-probe experiment: frozen SigLIP2 image features + a supervised linear probe.

The Phase 1 dual encoder is loaded exactly as saved and is never optimized or
written to. We cache deterministic train/test image features, train two small
100-way linear classifiers (projected and pre-projection features), and select
checkpoints using a stratified probe-only validation split from Phase 1's train
partition. The test split is used only for the final comparison.
"""

import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.dataset import ImageCaptionDataset
from data.tokenizer import PROMPT_TEMPLATE, tokenize_texts
from data.transforms import get_val_transforms
from inference import load_inference_bundle

FEATURE_CACHE_VERSION = 1
PROBE_CHECKPOINT_VERSION = 1
TRANSFORM_DESCRIPTION = (
    "Resize(shorter_side=image_size,bicubic);CenterCrop(image_size);"
    "ToTensor;Normalize(mean=(0.5,0.5,0.5),std=(0.5,0.5,0.5))"
)
FEATURE_TYPES = ("projected", "pooled")


def _sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(chunk_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def _sha256_json(value: object) -> str:
    payload = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _atomic_torch_save(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    try:
        torch.save(payload, temporary)
        # Flush the completed checkpoint before the atomic rename. Modal Volume
        # commit then persists the already-complete target file.
        with temporary.open("rb") as handle:
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        directory_fd = os.open(path.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        if temporary.exists():
            temporary.unlink(missing_ok=True)


def _atomic_json_save(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def resolve_phase1_checkpoint(phase1_dir: Path, explicit_path: str | Path | None = None) -> Path:
    """Find the Phase 1 weights without confusing a resume file with a probe head."""
    if explicit_path:
        candidate = Path(explicit_path).expanduser()
        if not candidate.is_file():
            raise FileNotFoundError(f"Requested Phase 1 checkpoint does not exist: {candidate}")
        return candidate.resolve()

    # This release has no validation split, so final.pt is the intended model
    # artifact. Older/alternate project runs may have best.pt or best.pth.
    candidates = (
        "final.pt",
        "best.pt",
        "best.pth",
        "final.pth",
        "checkpoint-final.pt",
    )
    for filename in candidates:
        path = phase1_dir / filename
        if path.is_file():
            return path.resolve()

    numbered = []
    for path in phase1_dir.glob("checkpoint-*.pt"):
        suffix = path.stem.removeprefix("checkpoint-")
        if suffix.isdigit() and path.is_file():
            numbered.append((int(suffix), path))
    if numbered:
        return max(numbered, key=lambda item: item[0])[1].resolve()

    raise FileNotFoundError(
        f"No Phase 1 checkpoint found under {phase1_dir}. Expected final.pt, best.pt/best.pth, "
        "checkpoint-final.pt or checkpoint-<step>.pt."
    )


def _checkpoint_model_state(checkpoint: object, path: Path) -> tuple[dict, int | None, str]:
    if not isinstance(checkpoint, dict):
        raise RuntimeError(f"Unsupported Phase 1 checkpoint type in {path}: {type(checkpoint).__name__}")

    step = checkpoint.get("step") if isinstance(checkpoint.get("step"), int) else None
    if "model" in checkpoint and isinstance(checkpoint["model"], dict):
        state = checkpoint["model"]
        artifact_type = str(checkpoint.get("artifact_type", "wrapped_model_state"))
    elif "state_dict" in checkpoint and isinstance(checkpoint["state_dict"], dict):
        state = checkpoint["state_dict"]
        artifact_type = "state_dict_wrapper"
    elif "model_state_dict" in checkpoint and isinstance(checkpoint["model_state_dict"], dict):
        state = checkpoint["model_state_dict"]
        artifact_type = "model_state_dict_wrapper"
    else:
        # Also accept a plain state_dict, but strict loading below still checks
        # every tensor name and shape against this project's model.
        state = checkpoint
        artifact_type = "raw_state_dict"

    if not state or not all(isinstance(key, str) and torch.is_tensor(value) for key, value in state.items()):
        raise RuntimeError(
            f"{path} does not contain a supported full SigLIP2 model state. "
            "Expected a 'model'/'state_dict' mapping or a raw tensor state_dict."
        )
    return state, step, artifact_type


def load_phase1_checkpoint(model, checkpoint_path: Path, device: torch.device) -> dict:
    """Load a Phase 1 state strictly; never resume or mutate its optimizer."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state, step, artifact_type = _checkpoint_model_state(checkpoint, checkpoint_path)
    incompatible = model.load_state_dict(state, strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(f"Phase 1 model state mismatch: {incompatible}")
    model.to(device).eval()
    return {
        "step": step,
        "artifact_type": artifact_type,
        "checkpoint_version": checkpoint.get("checkpoint_version") if isinstance(checkpoint, dict) else None,
    }


def stratified_probe_split(
    labels: torch.Tensor,
    num_classes: int,
    validation_fraction: float = 0.10,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return deterministic, class-balanced train/validation indices."""
    labels = torch.as_tensor(labels, dtype=torch.long, device="cpu").reshape(-1)
    if labels.numel() == 0:
        raise ValueError("Cannot split an empty feature-label set")
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be between 0 and 1")
    if int(labels.min()) < 0 or int(labels.max()) >= int(num_classes):
        raise ValueError("Feature labels contain a class index outside num_classes")

    rng = random.Random(int(seed))
    train_indices: list[int] = []
    validation_indices: list[int] = []
    for class_id in range(num_classes):
        class_indices = torch.where(labels == class_id)[0].tolist()
        if len(class_indices) < 2:
            raise ValueError(
                f"Class {class_id} has {len(class_indices)} examples; at least two are required "
                "for a stratified probe validation split."
            )
        rng.shuffle(class_indices)
        validation_count = max(1, int(round(len(class_indices) * validation_fraction)))
        validation_count = min(validation_count, len(class_indices) - 1)
        validation_indices.extend(class_indices[:validation_count])
        train_indices.extend(class_indices[validation_count:])

    rng.shuffle(train_indices)
    rng.shuffle(validation_indices)
    train_tensor = torch.tensor(train_indices, dtype=torch.long)
    validation_tensor = torch.tensor(validation_indices, dtype=torch.long)
    if train_tensor.numel() + validation_tensor.numel() != labels.numel():
        raise RuntimeError("Probe split lost examples")
    if torch.isin(train_tensor, validation_tensor).any():
        raise RuntimeError("Probe train/validation split contains overlapping indices")
    return train_tensor, validation_tensor


def _feature_collate(samples: list[dict]):
    return torch.stack([sample["image"] for sample in samples]), [str(sample["label"]) for sample in samples]


def _feature_cache_metadata(
    *,
    split: str,
    source_checkpoint_sha256: str,
    dataset_manifest_sha256: str,
    split_metadata_sha256: str,
    class_names: list[str],
    image_size: int,
) -> dict:
    return {
        "format_version": FEATURE_CACHE_VERSION,
        "split": split,
        "source_checkpoint_sha256": source_checkpoint_sha256,
        "dataset_manifest_sha256": dataset_manifest_sha256,
        "split_metadata_sha256": split_metadata_sha256,
        "class_names_sha256": _sha256_json(class_names),
        "class_names": class_names,
        "image_size": int(image_size),
        "transform": TRANSFORM_DESCRIPTION,
        "feature_names": list(FEATURE_TYPES),
        "feature_dim": 768,
        "dtype": "float16",
    }


def _load_feature_cache(path: Path, expected_metadata: dict) -> dict | None:
    if not path.is_file():
        return None
    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if not isinstance(payload, dict) or payload.get("metadata") != expected_metadata:
            return None
        projected = payload.get("projected_features")
        pooled = payload.get("pooled_features")
        labels = payload.get("labels")
        paths = payload.get("sample_paths")
        if (
            not torch.is_tensor(projected)
            or not torch.is_tensor(pooled)
            or not torch.is_tensor(labels)
            or projected.ndim != 2
            or pooled.shape != projected.shape
            or projected.shape[1] != 768
            or labels.shape != (projected.shape[0],)
            or labels.dtype != torch.long
            or not isinstance(paths, list)
            or len(paths) != projected.shape[0]
            or projected.dtype != torch.float16
            or pooled.dtype != torch.float16
            or not torch.isfinite(projected).all()
            or not torch.isfinite(pooled).all()
        ):
            return None
        return payload
    except Exception as exc:
        print(f"Feature cache is unreadable and will be rebuilt: {path} ({exc})")
        return None


def extract_split_features(
    *,
    model,
    dataset_root: Path,
    split: str,
    class_names: list[str],
    image_size: int,
    source_checkpoint_sha256: str,
    dataset_manifest_sha256: str,
    output_path: Path,
    batch_size: int = 128,
    num_workers: int = 8,
    commit_callback: Callable[[], None] | None = None,
    force_recache: bool = False,
) -> dict:
    split_dir = dataset_root / split
    metadata_path = split_dir / "metadata.jsonl"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"ImageNet-100 {split} metadata is missing: {metadata_path}")
    expected_metadata = _feature_cache_metadata(
        split=split,
        source_checkpoint_sha256=source_checkpoint_sha256,
        dataset_manifest_sha256=dataset_manifest_sha256,
        split_metadata_sha256=_sha256_file(metadata_path),
        class_names=class_names,
        image_size=image_size,
    )
    if not force_recache:
        cached = _load_feature_cache(output_path, expected_metadata)
        if cached is not None:
            cached["cache_reused"] = True
            print(
                f"Reusing cached {split} features: {cached['labels'].numel():,} images | "
                f"{output_path}"
            )
            return cached

    dataset = ImageCaptionDataset(
        str(split_dir),
        transform=get_val_transforms(image_size),
        tokenizer=None,
        dataset_root=str(dataset_root),
    )
    if dataset.class_names != class_names:
        raise RuntimeError(
            f"ImageNet-100 {split} class mapping differs from the Phase 1 inference bundle."
        )
    class_to_id = {name: index for index, name in enumerate(class_names)}
    loader_kwargs = {
        "batch_size": int(batch_size),
        "shuffle": False,
        "drop_last": False,
        "num_workers": int(num_workers),
        "pin_memory": next(model.parameters()).device.type == "cuda",
        "collate_fn": _feature_collate,
        "persistent_workers": int(num_workers) > 0,
    }
    if int(num_workers) > 0:
        loader_kwargs["prefetch_factor"] = 2
    loader = DataLoader(dataset, **loader_kwargs)

    projected_chunks: list[torch.Tensor] = []
    pooled_chunks: list[torch.Tensor] = []
    labels_out: list[torch.Tensor] = []
    seen = 0
    model.eval()
    model_device = next(model.parameters()).device
    print(
        f"Extracting deterministic {split} image features: {len(dataset):,} examples | "
        f"batch={batch_size} | workers={num_workers}"
    )
    try:
        with torch.inference_mode():
            for images, labels in loader:
                images = images.to(model_device, non_blocking=True)
                pooled = model.image_map(model.vision(images))
                projected = F.normalize(model.image_proj(pooled), dim=-1)
                projected = projected.float()
                pooled = pooled.float()
                label_ids = [class_to_id[label] for label in labels]
                projected_chunks.append(projected.cpu().to(torch.float16))
                pooled_chunks.append(pooled.cpu().to(torch.float16))
                labels_out.append(torch.tensor(label_ids, dtype=torch.long))
                seen += len(labels)
                if seen % 5000 < len(labels) or seen == len(dataset):
                    print(f"Feature extraction {split}: {seen:,}/{len(dataset):,}")
    finally:
        del loader

    if seen != len(dataset):
        raise RuntimeError(f"Feature extraction returned {seen} rows, expected {len(dataset)}")
    projected_features = torch.cat(projected_chunks, dim=0).contiguous()
    pooled_features = torch.cat(pooled_chunks, dim=0).contiguous()
    labels_tensor = torch.cat(labels_out, dim=0).long().contiguous()
    if projected_features.shape != (seen, 768) or pooled_features.shape != (seen, 768):
        raise RuntimeError(
            f"Unexpected feature dimensions: projected={tuple(projected_features.shape)}, "
            f"pooled={tuple(pooled_features.shape)}"
        )
    if not torch.isfinite(projected_features).all() or not torch.isfinite(pooled_features).all():
        raise FloatingPointError(f"Non-finite {split} feature values detected")

    payload = {
        "metadata": expected_metadata,
        "projected_features": projected_features,
        "pooled_features": pooled_features,
        "labels": labels_tensor,
        "sample_paths": [str(sample["image"]) for sample in dataset.samples],
        "cache_reused": False,
    }
    _atomic_torch_save(payload, output_path)
    # The cache is large enough that it should be durable before starting the
    # next part of the job. A stopped Modal container can then reuse it.
    if commit_callback is not None:
        commit_callback()
    print(f"Saved {split} feature cache: {output_path} ({output_path.stat().st_size / (1024 ** 2):.1f} MiB)")
    return payload


def _head_eval(
    head: nn.Module,
    features: torch.Tensor,
    labels: torch.Tensor,
    indices: torch.Tensor,
    *,
    batch_size: int = 8192,
) -> dict:
    head.eval()
    total_loss = 0.0
    total = 0
    correct_top1 = 0
    correct_top5 = 0
    device = features.device
    with torch.inference_mode():
        for start in range(0, indices.numel(), batch_size):
            selected = indices[start : start + batch_size].to(device, non_blocking=True)
            logits = head(features.index_select(0, selected))
            targets = labels.index_select(0, selected)
            total_loss += float(F.cross_entropy(logits, targets, reduction="sum").item())
            top5 = logits.topk(min(5, logits.shape[1]), dim=1).indices
            correct_top1 += int(top5[:, 0].eq(targets).sum().item())
            correct_top5 += int(top5.eq(targets[:, None]).any(dim=1).sum().item())
            total += targets.numel()
    if total == 0:
        raise RuntimeError("Cannot evaluate a linear probe on an empty split")
    return {
        "loss": total_loss / total,
        "top1_accuracy": correct_top1 / total,
        "top5_accuracy": correct_top5 / total,
        "num_examples": total,
    }


def _save_probe_checkpoint(
    path: Path,
    *,
    head: nn.Linear,
    mean: torch.Tensor,
    std: torch.Tensor,
    feature_type: str,
    class_names: list[str],
    source_checkpoint: Path,
    source_checkpoint_sha256: str,
    source_step: int | None,
    dataset_manifest_sha256: str,
    probe_train_indices_sha256: str,
    probe_validation_indices_sha256: str,
    epoch: int,
    validation_metrics: dict,
    hyperparameters: dict,
) -> None:
    _atomic_torch_save(
        {
            "checkpoint_version": PROBE_CHECKPOINT_VERSION,
            "artifact_type": "siglip2_imagenet100_linear_probe",
            "feature_type": feature_type,
            "feature_dim": int(head.in_features),
            "num_classes": int(head.out_features),
            "class_names": list(class_names),
            "head": {key: value.detach().cpu().contiguous() for key, value in head.state_dict().items()},
            "normalization": {"mean": mean.detach().cpu(), "std": std.detach().cpu()},
            "source_checkpoint": str(source_checkpoint),
            "source_checkpoint_sha256": source_checkpoint_sha256,
            "source_training_step": source_step,
            "dataset_manifest_sha256": dataset_manifest_sha256,
            "probe_train_indices_sha256": probe_train_indices_sha256,
            "probe_validation_indices_sha256": probe_validation_indices_sha256,
            "epoch": int(epoch),
            "validation_metrics": dict(validation_metrics),
            "checkpoint_selection": "highest_probe_validation_top1_then_lowest_probe_validation_loss",
            "hyperparameters": dict(hyperparameters),
        },
        path,
    )


def train_linear_probe(
    *,
    features_cpu: torch.Tensor,
    labels_cpu: torch.Tensor,
    class_names: list[str],
    feature_type: str,
    output_dir: Path,
    source_checkpoint: Path,
    source_checkpoint_sha256: str,
    source_step: int | None,
    dataset_manifest_sha256: str,
    device: torch.device,
    epochs: int = 50,
    batch_size: int = 2048,
    learning_rate: float = 1e-2,
    weight_decay: float = 1e-2,
    validation_fraction: float = 0.10,
    patience: int = 12,
    seed: int = 42,
    commit_callback: Callable[[], None] | None = None,
) -> dict:
    if feature_type not in FEATURE_TYPES:
        raise ValueError(f"feature_type must be one of {FEATURE_TYPES}")
    if epochs < 1 or batch_size < 1 or patience < 1:
        raise ValueError("epochs, batch_size and patience must be positive")
    if learning_rate <= 0 or weight_decay < 0:
        raise ValueError("learning_rate must be positive and weight_decay non-negative")
    if len(class_names) < 2:
        raise ValueError("A linear probe requires at least two classes")

    labels = torch.as_tensor(labels_cpu, dtype=torch.long, device="cpu").reshape(-1)
    features = torch.as_tensor(features_cpu, dtype=torch.float16, device="cpu")
    if features.ndim != 2 or features.shape != (labels.numel(), 768):
        raise ValueError(f"Expected features [N,768] and labels [N], got {tuple(features.shape)} / {tuple(labels.shape)}")
    if int(labels.min()) < 0 or int(labels.max()) >= len(class_names):
        raise ValueError("Linear-probe labels are outside the class vocabulary")
    if not torch.isfinite(features).all():
        raise FloatingPointError("Linear-probe feature cache contains non-finite values")

    train_indices, validation_indices = stratified_probe_split(
        labels, len(class_names), validation_fraction=validation_fraction, seed=seed
    )
    features = features.to(device=device, dtype=torch.float32, non_blocking=True)
    labels_device = labels.to(device=device, dtype=torch.long, non_blocking=True)
    train_device = train_indices.to(device)
    mean = features.index_select(0, train_device).mean(dim=0)
    std = features.index_select(0, train_device).std(dim=0, unbiased=False).clamp_min(1e-4)
    features.sub_(mean).div_(std)
    if not torch.isfinite(features).all():
        raise FloatingPointError("Feature normalization produced non-finite values")

    head = nn.Linear(features.shape[1], len(class_names)).to(device)
    optimizer = torch.optim.AdamW(
        [
            {"params": [head.weight], "weight_decay": float(weight_decay)},
            {"params": [head.bias], "weight_decay": 0.0},
        ],
        lr=float(learning_rate),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, epochs), eta_min=float(learning_rate) * 0.02
    )

    train_indices_hash = _sha256_json(train_indices.tolist())
    validation_indices_hash = _sha256_json(validation_indices.tolist())
    hyperparameters = {
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "learning_rate": float(learning_rate),
        "weight_decay": float(weight_decay),
        "validation_fraction": float(validation_fraction),
        "early_stopping_patience": int(patience),
        "seed": int(seed),
        "optimizer": "AdamW",
        "loss": "cross_entropy",
        "feature_normalization": "per-dimension mean/std fitted on probe-train subset only",
    }
    best_accuracy = -1.0
    best_loss = math.inf
    best_epoch = 0
    epochs_without_improvement = 0
    best_path = output_dir / f"best_{feature_type}_linear_probe.pt"
    history_path = output_dir / f"{feature_type}_training_metrics.jsonl"
    history_path.parent.mkdir(parents=True, exist_ok=True)
    history_path.write_text("", encoding="utf-8")
    rng = torch.Generator(device="cpu")
    rng.manual_seed(int(seed))

    print(
        f"Training {feature_type} linear probe: train={train_indices.numel():,}, "
        f"probe-validation={validation_indices.numel():,}, classes={len(class_names)}, "
        f"parameters={head.weight.numel() + head.bias.numel():,}"
    )
    started = time.perf_counter()
    for epoch in range(1, epochs + 1):
        head.train()
        order = train_indices[torch.randperm(train_indices.numel(), generator=rng)]
        total_loss = 0.0
        seen = 0
        for start in range(0, order.numel(), batch_size):
            selected = order[start : start + batch_size].to(device, non_blocking=True)
            batch_features = features.index_select(0, selected)
            batch_labels = labels_device.index_select(0, selected)
            optimizer.zero_grad(set_to_none=True)
            logits = head(batch_features)
            loss = F.cross_entropy(logits, batch_labels)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite {feature_type} probe loss at epoch {epoch}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), max_norm=5.0)
            optimizer.step()
            total_loss += float(loss.detach().item()) * batch_labels.numel()
            seen += batch_labels.numel()

        validation_metrics = _head_eval(head, features, labels_device, validation_indices)
        train_loss = total_loss / max(1, seen)
        current_lr = float(optimizer.param_groups[0]["lr"])
        improved = (
            validation_metrics["top1_accuracy"] > best_accuracy + 1e-12
            or (
                abs(validation_metrics["top1_accuracy"] - best_accuracy) <= 1e-12
                and validation_metrics["loss"] < best_loss - 1e-12
            )
        )
        if improved:
            best_accuracy = float(validation_metrics["top1_accuracy"])
            best_loss = float(validation_metrics["loss"])
            best_epoch = epoch
            epochs_without_improvement = 0
            _save_probe_checkpoint(
                best_path,
                head=head,
                mean=mean,
                std=std,
                feature_type=feature_type,
                class_names=class_names,
                source_checkpoint=source_checkpoint,
                source_checkpoint_sha256=source_checkpoint_sha256,
                source_step=source_step,
                dataset_manifest_sha256=dataset_manifest_sha256,
                probe_train_indices_sha256=train_indices_hash,
                probe_validation_indices_sha256=validation_indices_hash,
                epoch=epoch,
                validation_metrics=validation_metrics,
                hyperparameters=hyperparameters,
            )
            if commit_callback is not None:
                commit_callback()
        else:
            epochs_without_improvement += 1

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "validation_loss": float(validation_metrics["loss"]),
            "validation_top1": float(validation_metrics["top1_accuracy"]),
            "validation_top5": float(validation_metrics["top5_accuracy"]),
            "learning_rate": current_lr,
            "best_epoch": best_epoch,
            "best_validation_top1": best_accuracy,
            "improved": bool(improved),
        }
        with history_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()
        print(
            f"[{feature_type}] epoch {epoch:03d}/{epochs} | train loss={train_loss:.5f} | "
            f"val loss={validation_metrics['loss']:.5f} | "
            f"val Top-1={validation_metrics['top1_accuracy']:.4%} | "
            f"val Top-5={validation_metrics['top5_accuracy']:.4%} | "
            f"best={best_accuracy:.4%}@{best_epoch}"
        )
        scheduler.step()
        if epochs_without_improvement >= patience:
            print(f"Early stopping {feature_type} probe after {epoch} epochs; best epoch={best_epoch}.")
            break

    if not best_path.is_file():
        raise RuntimeError(f"No validation-selected {feature_type} checkpoint was saved")
    best_state = torch.load(best_path, map_location="cpu", weights_only=False)
    if best_state.get("artifact_type") != "siglip2_imagenet100_linear_probe":
        raise RuntimeError(f"Saved checkpoint has the wrong artifact type: {best_path}")
    if int(best_state.get("epoch", -1)) != best_epoch:
        raise RuntimeError("Best checkpoint epoch does not match the recorded validation-selected epoch")
    head.load_state_dict(best_state["head"], strict=True)
    elapsed = time.perf_counter() - started
    return {
        "feature_type": feature_type,
        "best_checkpoint": str(best_path),
        "best_epoch": best_epoch,
        "validation": dict(best_state["validation_metrics"]),
        "epochs_completed": epoch,
        "training_seconds": elapsed,
        "hyperparameters": hyperparameters,
        "head": head,
        "mean": best_state["normalization"]["mean"].to(device),
        "std": best_state["normalization"]["std"].to(device),
    }


def classification_metrics(
    logits: torch.Tensor,
    labels: torch.Tensor,
    class_names: list[str],
    *,
    sample_paths: list[str] | None = None,
    predictions_path: Path | None = None,
) -> dict:
    logits = torch.as_tensor(logits, dtype=torch.float32, device="cpu")
    labels = torch.as_tensor(labels, dtype=torch.long, device="cpu").reshape(-1)
    if logits.ndim != 2 or logits.shape != (labels.numel(), len(class_names)):
        raise ValueError(f"Expected logits [N,{len(class_names)}], got {tuple(logits.shape)}")
    if labels.numel() == 0:
        raise ValueError("Cannot calculate metrics for an empty evaluation set")
    if int(labels.min()) < 0 or int(labels.max()) >= len(class_names):
        raise ValueError("Evaluation labels are outside the class vocabulary")
    if sample_paths is not None and len(sample_paths) != labels.numel():
        raise ValueError("sample_paths length does not match the number of predictions")

    top_values, top_indices = logits.topk(min(5, len(class_names)), dim=1)
    correct_top1 = top_indices[:, 0].eq(labels)
    correct_top5 = top_indices.eq(labels[:, None]).any(dim=1)
    confusion = torch.zeros(len(class_names), len(class_names), dtype=torch.long)
    per_class_total = torch.bincount(labels, minlength=len(class_names))
    per_class_correct = torch.zeros(len(class_names), dtype=torch.long)
    confusion.index_put_((labels, top_indices[:, 0]), torch.ones_like(labels), accumulate=True)
    for class_id in range(len(class_names)):
        per_class_correct[class_id] = correct_top1[labels == class_id].sum()

    per_class = {}
    for class_id, class_name in enumerate(class_names):
        total = int(per_class_total[class_id])
        correct = int(per_class_correct[class_id])
        per_class[class_name] = {
            "correct": correct,
            "total": total,
            "accuracy": (correct / total) if total else None,
        }

    most_common_confusions = {}
    for class_id, class_name in enumerate(class_names):
        row = confusion[class_id].clone()
        row[class_id] = 0
        wrong_total = int(row.sum())
        if wrong_total:
            target_id = int(row.argmax())
            most_common_confusions[class_name] = {
                "predicted_as": class_names[target_id],
                "count": int(row[target_id]),
                "all_wrong_predictions": wrong_total,
            }

    if predictions_path is not None:
        predictions_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = predictions_path.with_suffix(predictions_path.suffix + ".tmp")
        try:
            with temporary.open("w", encoding="utf-8") as handle:
                for index in range(labels.numel()):
                    prediction_list = [
                        {"rank": rank + 1, "class": class_names[int(class_id)], "score": float(score)}
                        for rank, (class_id, score) in enumerate(zip(top_indices[index], top_values[index]))
                    ]
                    handle.write(
                        json.dumps(
                            {
                                "index": index,
                                "image": sample_paths[index] if sample_paths is not None else f"sample_{index:06d}",
                                "ground_truth": class_names[int(labels[index])],
                                "top1_correct": bool(correct_top1[index]),
                                "top5_correct": bool(correct_top5[index]),
                                "top_predictions": prediction_list,
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, predictions_path)
        finally:
            temporary.unlink(missing_ok=True)

    return {
        "num_examples": int(labels.numel()),
        "num_classes": len(class_names),
        "class_coverage": int((per_class_total > 0).sum()),
        "top1_accuracy": float(correct_top1.float().mean()),
        "top5_accuracy": float(correct_top5.float().mean()),
        "per_class": per_class,
        "confusion_matrix": confusion.tolist(),
        "most_common_confusions": most_common_confusions,
    }


def _probe_test_logits(result: dict, features_cpu: torch.Tensor, device: torch.device) -> torch.Tensor:
    features = features_cpu.to(device=device, dtype=torch.float32, non_blocking=True)
    features.sub_(result["mean"]).div_(result["std"])
    logits = result["head"](features)
    return logits.detach().float().cpu()


def run_linear_probe(
    *,
    run_name: str,
    volume_root: str | Path = "/mnt/siglip2",
    phase1_checkpoint: str | Path | None = None,
    feature_batch_size: int = 128,
    feature_workers: int = 8,
    probe_epochs: int = 50,
    probe_batch_size: int = 2048,
    probe_learning_rate: float = 1e-2,
    probe_weight_decay: float = 1e-2,
    validation_fraction: float = 0.10,
    early_stopping_patience: int = 12,
    seed: int = 42,
    force_recache: bool = False,
    device: str = "cuda",
    commit_callback: Callable[[], None] | None = None,
) -> Path:
    if not run_name or any(character not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-" for character in run_name):
        raise ValueError("run_name must contain only letters, digits, '.', '_' or '-'")
    if feature_batch_size < 1 or feature_workers < 0 or probe_batch_size < 1:
        raise ValueError("Batch sizes must be positive and feature_workers must be non-negative")
    if probe_epochs < 1 or early_stopping_patience < 1:
        raise ValueError("probe_epochs and early_stopping_patience must be positive")

    selected_device = torch.device(device)
    if selected_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested for linear-probe experiment, but torch.cuda.is_available() is False")
    if selected_device.type == "cuda":
        torch.set_num_threads(1)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass
        if not torch.cuda.is_bf16_supported():
            print("A100 BF16 is unavailable; linear-probe experiment still uses FP32 feature extraction and head training.")

    volume_root = Path(volume_root).expanduser().resolve()
    dataset_root = volume_root / "dataset"
    run_output_root = volume_root / "outputs" / run_name
    phase1_dir = run_output_root / "phase1"
    linear_probe_dir = run_output_root / "linear_probe"
    cache_dir = linear_probe_dir / "feature_cache"
    linear_probe_dir.mkdir(parents=True, exist_ok=True)

    if not dataset_root.is_dir():
        raise FileNotFoundError(f"Prepared ImageNet-100 dataset is missing: {dataset_root}")
    dataset_info_path = dataset_root / "dataset_info.json"
    if not dataset_info_path.is_file():
        raise FileNotFoundError(f"Dataset manifest is missing: {dataset_info_path}")
    dataset_info = json.loads(dataset_info_path.read_text(encoding="utf-8"))
    if (
        dataset_info.get("schema_version") != 4
        or dataset_info.get("dataset_id") != "clane9/imagenet-100"
        or dataset_info.get("dataset_revision") != "dd6859fcd34d100536a604f715357462f829bcf5"
        or dataset_info.get("class_count") != 100
        or set(key for key in dataset_info if key in {"train", "test", "val", "validation"}) != {"train", "test"}
        or (dataset_root / "val").exists()
        or (dataset_root / "validation").exists()
    ):
        raise RuntimeError("linear-probe experiment requires the verified schema-v4 ImageNet-100 train/test-only dataset")

    inference_dir = phase1_dir / "inference"
    if not inference_dir.is_dir():
        raise FileNotFoundError(
            f"Phase 1 inference bundle is missing: {inference_dir}. "
            "The Phase 1 run must have completed its final export before linear-probe experiment can start."
        )
    checkpoint_path = resolve_phase1_checkpoint(phase1_dir, phase1_checkpoint)
    checkpoint_sha256 = _sha256_file(checkpoint_path)
    dataset_manifest_sha256 = _sha256_file(dataset_info_path)
    print("=" * 78)
    print("SIGLIP2 IMAGENET-100 — FROZEN-FEATURE LINEAR PROBE")
    print(f"Phase 1 checkpoint: {checkpoint_path}")
    print(f"Phase 1 SHA-256: {checkpoint_sha256}")
    print(f"Output (separate from Phase 1): {linear_probe_dir}")
    print("The Phase 1 checkpoint and Phase 1 inference bundle will not be modified.")
    print("=" * 78)

    model, tokenizer, class_names, config, inference_metadata = load_inference_bundle(inference_dir, selected_device)
    if len(class_names) != 100:
        raise RuntimeError(f"Expected 100 Phase 1 classes, found {len(class_names)}")
    checkpoint_metadata = load_phase1_checkpoint(model, checkpoint_path, selected_device)
    saved_inference_step = inference_metadata.get("training_step")
    if (
        checkpoint_metadata["step"] is not None
        and saved_inference_step is not None
        and int(checkpoint_metadata["step"]) != int(saved_inference_step)
    ):
        raise RuntimeError(
            "The Phase 1 checkpoint and inference bundle refer to different training steps: "
            f"checkpoint={checkpoint_metadata['step']}, inference bundle={saved_inference_step}. "
            "Refusing to extract features from an ambiguous model state."
        )
    source_step = checkpoint_metadata["step"] if checkpoint_metadata["step"] is not None else saved_inference_step
    if source_step is not None:
        source_step = int(source_step)
    print(
        f"Loaded Phase 1 model strictly: artifact={checkpoint_metadata['artifact_type']}, "
        f"step={source_step}, feature dimension=768"
    )

    class_to_index = {name: index for index, name in enumerate(class_names)}
    dataset_manifest_classes = list(dataset_info.get("class_names", []))
    if dataset_manifest_classes != class_names:
        raise RuntimeError("ImageNet-100 dataset class order does not match the Phase 1 inference bundle")

    feature_cache_settings = {
        "source_checkpoint_sha256": checkpoint_sha256,
        "dataset_manifest_sha256": dataset_manifest_sha256,
        "image_size": int(config.image_size),
        "transform": TRANSFORM_DESCRIPTION,
        "feature_cache_version": FEATURE_CACHE_VERSION,
    }
    manifest_path = linear_probe_dir / "linear_probe_manifest.json"
    _atomic_json_save(
        {
            "phase": "1.5",
            "method": "frozen_visual_features_plus_supervised_linear_probe",
            "created_or_updated_at_unix": int(time.time()),
            "run_name": run_name,
            "source_checkpoint": str(checkpoint_path),
            "source_checkpoint_sha256": checkpoint_sha256,
            "source_training_step": source_step,
            "source_inference_bundle": str(inference_dir),
            "dataset_id": dataset_info["dataset_id"],
            "dataset_revision": dataset_info["dataset_revision"],
            "dataset_manifest_sha256": dataset_manifest_sha256,
            "dataset_counts": {
                "train": int(dataset_info["train"]["samples"]),
                "test": int(dataset_info["test"]["samples"]),
            },
            "class_names": class_names,
            "image_size": int(config.image_size),
            "feature_cache": feature_cache_settings,
            "probe": {
                "features": list(FEATURE_TYPES),
                "validation_fraction_of_phase1_train": validation_fraction,
                "split_seed": seed,
                "epochs": probe_epochs,
                "batch_size": probe_batch_size,
                "learning_rate": probe_learning_rate,
                "weight_decay": probe_weight_decay,
                "early_stopping_patience": early_stopping_patience,
            },
            "validation_interpretation": (
                "The 90/10 probe split is drawn from Phase 1's training partition. The Phase 1 encoder has already "
                "seen those images; this validation set is held out from the new linear head, not an independent "
                "end-to-end validation set for the complete training pipeline."
            ),
            "test_usage": "Test features are not used for head training, hyperparameter selection, or checkpoint selection.",
        },
        manifest_path,
    )

    cache_dir.mkdir(parents=True, exist_ok=True)
    feature_caches = {}
    for split in ("train", "test"):
        feature_caches[split] = extract_split_features(
            model=model,
            dataset_root=dataset_root,
            split=split,
            class_names=class_names,
            image_size=int(config.image_size),
            source_checkpoint_sha256=checkpoint_sha256,
            dataset_manifest_sha256=dataset_manifest_sha256,
            output_path=cache_dir / f"{split}_features.pt",
            batch_size=feature_batch_size,
            num_workers=feature_workers,
            commit_callback=commit_callback,
            force_recache=force_recache,
        )

    train_cache = feature_caches["train"]
    test_cache = feature_caches["test"]
    train_labels = train_cache["labels"]
    test_labels = test_cache["labels"]
    if train_cache["metadata"]["class_names"] != class_names or test_cache["metadata"]["class_names"] != class_names:
        raise RuntimeError("Feature cache class mapping is inconsistent")

    # Baseline scores use exactly the same deterministic test crops and model
    # checkpoint as the new feature representations.
    prompts = [PROMPT_TEMPLATE.format(label=name) for name in class_names]
    class_input_ids, class_attention_mask = tokenize_texts(tokenizer, prompts, int(config.max_length))
    class_input_ids = class_input_ids.to(selected_device)
    class_attention_mask = class_attention_mask.to(selected_device)
    model.eval()
    with torch.inference_mode():
        class_text_features = model.encode_text(class_input_ids, class_attention_mask).float()
    baseline_features = test_cache["projected_features"].to(selected_device, dtype=torch.float32)
    baseline_logits = baseline_features @ class_text_features.T
    baseline_predictions_path = linear_probe_dir / "baseline_zero_shot_predictions.jsonl"
    baseline_metrics = classification_metrics(
        baseline_logits.cpu(),
        test_labels,
        class_names,
        sample_paths=test_cache["sample_paths"],
        predictions_path=baseline_predictions_path,
    )
    del baseline_logits, baseline_features
    phase1_recorded_metrics = None
    phase1_report_path = phase1_dir / "evaluation" / "test_metrics.json"
    if phase1_report_path.is_file():
        phase1_report = json.loads(phase1_report_path.read_text(encoding="utf-8"))
        saved = phase1_report.get("metrics", {})
        saved_step = phase1_report.get("training_step")
        if (
            phase1_report.get("dataset_split") == "test"
            and phase1_report.get("class_names") == class_names
            and int(saved.get("num_examples", -1)) == int(test_labels.numel())
            and (saved_step is None or source_step is None or int(saved_step) == int(source_step))
        ):
            phase1_recorded_metrics = {
                "top1_accuracy": float(saved["top1_accuracy"]),
                "top5_accuracy": float(saved["top5_accuracy"]),
                "num_examples": int(saved["num_examples"]),
                "training_step": saved_step,
                "source_report": str(phase1_report_path),
            }
        else:
            print(
                "The existing Phase 1 test report does not match the current checkpoint/test manifest; "
                "it will not be used in the comparison. The script's same-checkpoint baseline recheck remains authoritative."
            )
    print(
        f"Phase 1 zero-shot recheck: Top-1={baseline_metrics['top1_accuracy']:.4%}, "
        f"Top-5={baseline_metrics['top5_accuracy']:.4%}, examples={baseline_metrics['num_examples']:,}"
    )

    probe_results = {}
    for feature_type in FEATURE_TYPES:
        probe_results[feature_type] = train_linear_probe(
            features_cpu=train_cache[f"{feature_type}_features"],
            labels_cpu=train_labels,
            class_names=class_names,
            feature_type=feature_type,
            output_dir=linear_probe_dir,
            source_checkpoint=checkpoint_path,
            source_checkpoint_sha256=checkpoint_sha256,
            source_step=source_step,
            dataset_manifest_sha256=dataset_manifest_sha256,
            device=selected_device,
            epochs=probe_epochs,
            batch_size=probe_batch_size,
            learning_rate=probe_learning_rate,
            weight_decay=probe_weight_decay,
            validation_fraction=validation_fraction,
            patience=early_stopping_patience,
            seed=seed,
            commit_callback=commit_callback,
        )

    def validation_rank(item: tuple[str, dict]) -> tuple[float, float]:
        metrics = item[1]["validation"]
        return float(metrics["top1_accuracy"]), -float(metrics["loss"])

    selected_feature_type, selected_result = max(probe_results.items(), key=validation_rank)
    selected_source = linear_probe_dir / f"best_{selected_feature_type}_linear_probe.pt"
    selected_payload = torch.load(selected_source, map_location="cpu", weights_only=False)
    selected_payload["selected_by"] = "probe_validation_top1_then_probe_validation_loss"
    selected_payload["selected_feature_type"] = selected_feature_type
    _atomic_torch_save(selected_payload, linear_probe_dir / "best_linear_probe.pt")
    if commit_callback is not None:
        commit_callback()

    test_probe_metrics = {}
    for feature_type, result in probe_results.items():
        test_logits = _probe_test_logits(
            result,
            test_cache[f"{feature_type}_features"],
            selected_device,
        )
        test_probe_metrics[feature_type] = classification_metrics(
            test_logits,
            test_labels,
            class_names,
            sample_paths=test_cache["sample_paths"],
            predictions_path=linear_probe_dir / f"{feature_type}_probe_test_predictions.jsonl",
        )
        print(
            f"{feature_type} linear probe test: Top-1={test_probe_metrics[feature_type]['top1_accuracy']:.4%}, "
            f"Top-5={test_probe_metrics[feature_type]['top5_accuracy']:.4%}"
        )
        del test_logits

    selected_test_metrics = test_probe_metrics[selected_feature_type]
    top1_delta_pp = 100.0 * (selected_test_metrics["top1_accuracy"] - baseline_metrics["top1_accuracy"])
    top5_delta_pp = 100.0 * (selected_test_metrics["top5_accuracy"] - baseline_metrics["top5_accuracy"])
    report = {
        "phase": "1.5",
        "run_name": run_name,
        "source_checkpoint": str(checkpoint_path),
        "source_checkpoint_sha256": checkpoint_sha256,
        "source_training_step": source_step,
        "dataset_manifest_sha256": dataset_manifest_sha256,
        "dataset_split": "existing stratified 80/20 train/test split",
        "feature_cache_reused": {
            split: bool(feature_caches[split].get("cache_reused", False)) for split in ("train", "test")
        },
        "probe_validation": {
            "method": "deterministic stratified 90/10 split from Phase 1 training partition",
            "seed": seed,
            "fraction": validation_fraction,
            "class_count": len(class_names),
            "selection_policy": "highest validation Top-1, tie-break lowest validation cross-entropy",
            "important_limitation": (
                "The Phase 1 encoder was trained on all images in this parent training split. "
                "The validation subset is independent of the new classifier head's gradient updates, "
                "but it is not an independent validation set for the full encoder-plus-head pipeline."
            ),
        },
        "baseline_zero_shot_test": baseline_metrics,
        "phase1_original_saved_test_report": phase1_recorded_metrics,
        "linear_probe_test": test_probe_metrics,
        "selected_linear_probe": {
            "feature_type": selected_feature_type,
            "checkpoint": str(linear_probe_dir / "best_linear_probe.pt"),
            "best_epoch": selected_result["best_epoch"],
            "validation": selected_result["validation"],
            "test": selected_test_metrics,
        },
        "comparison_percentage_points": {
            "top1": top1_delta_pp,
            "top5": top5_delta_pp,
        },
        "test_set_status": (
            "Exploratory comparison: this existing test set was already inspected during prior error analysis. "
            "Do not present it as a never-before-seen final benchmark."
        ),
        "phase1_preserved": True,
        "phase1_checkpoint_modified": False,
    }
    _atomic_json_save(report, linear_probe_dir / "results.json")
    comparison = {
        "phase1_zero_shot_top1": baseline_metrics["top1_accuracy"],
        "phase1_zero_shot_top5": baseline_metrics["top5_accuracy"],
        "phase1_original_saved_top1": (
            None if phase1_recorded_metrics is None else phase1_recorded_metrics["top1_accuracy"]
        ),
        "phase1_original_saved_top5": (
            None if phase1_recorded_metrics is None else phase1_recorded_metrics["top5_accuracy"]
        ),
        "linear_probe_selected_probe_top1": selected_test_metrics["top1_accuracy"],
        "linear_probe_selected_probe_top5": selected_test_metrics["top5_accuracy"],
        "top1_improvement_percentage_points": top1_delta_pp,
        "top5_improvement_percentage_points": top5_delta_pp,
        "selected_feature_type": selected_feature_type,
        "selected_probe_checkpoint": str(linear_probe_dir / "best_linear_probe.pt"),
        "phase1_fallback": str(inference_dir),
        "recommendation": (
            "Keep Phase 1 as the default. The probe did not improve Top-1 on the exploratory test comparison."
            if top1_delta_pp <= 0
            else "The supervised probe improved Top-1 on this exploratory comparison. Keep Phase 1 intact; "
            "use the linear-probe experiment head only for the closed-set 100-class classification path after reviewing the report."
        ),
        "test_set_caveat": report["test_set_status"],
    }
    _atomic_json_save(comparison, linear_probe_dir / "comparison.json")
    if commit_callback is not None:
        commit_callback()

    print("=" * 78)
    print("LINEAR PROBE COMPLETE")
    print(f"Phase 1 zero-shot Top-1/Top-5: {baseline_metrics['top1_accuracy']:.4%} / {baseline_metrics['top5_accuracy']:.4%}")
    print(f"linear-probe experiment selected probe: {selected_feature_type} | Top-1/Top-5: "
          f"{selected_test_metrics['top1_accuracy']:.4%} / {selected_test_metrics['top5_accuracy']:.4%}")
    print(f"Top-1 change: {top1_delta_pp:+.2f} percentage points")
    print(f"Best validation-selected checkpoint: {linear_probe_dir / 'best_linear_probe.pt'}")
    print(f"Full report: {linear_probe_dir / 'results.json'}")
    print(f"Comparison: {linear_probe_dir / 'comparison.json'}")
    print(f"Phase 1 fallback remains untouched: {inference_dir}")
    print("=" * 78)
    return linear_probe_dir


def parse_args():
    parser = argparse.ArgumentParser(description="Run linear-probe experiment frozen-feature linear probing on ImageNet-100.")
    parser.add_argument("--run-name", default="siglip2-imagenet100-train-test-80-20-main")
    parser.add_argument("--volume-root", type=Path, default=Path("/mnt/siglip2"))
    parser.add_argument("--phase1-checkpoint", type=Path)
    parser.add_argument("--feature-batch-size", type=int, default=128)
    parser.add_argument("--feature-workers", type=int, default=8)
    parser.add_argument("--probe-epochs", type=int, default=50)
    parser.add_argument("--probe-batch-size", type=int, default=2048)
    parser.add_argument("--probe-learning-rate", type=float, default=1e-2)
    parser.add_argument("--probe-weight-decay", type=float, default=1e-2)
    parser.add_argument("--validation-fraction", type=float, default=0.10)
    parser.add_argument("--early-stopping-patience", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force-recache", action="store_true")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_linear_probe(
        run_name=args.run_name,
        volume_root=args.volume_root,
        phase1_checkpoint=args.phase1_checkpoint,
        feature_batch_size=args.feature_batch_size,
        feature_workers=args.feature_workers,
        probe_epochs=args.probe_epochs,
        probe_batch_size=args.probe_batch_size,
        probe_learning_rate=args.probe_learning_rate,
        probe_weight_decay=args.probe_weight_decay,
        validation_fraction=args.validation_fraction,
        early_stopping_patience=args.early_stopping_patience,
        seed=args.seed,
        force_recache=args.force_recache,
        device=args.device,
    )


if __name__ == "__main__":
    main()
