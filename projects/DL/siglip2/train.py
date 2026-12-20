from __future__ import annotations

import argparse
import json
from collections import Counter
import math
import os
import random
import re
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.debug_small import get_config as get_debug_config
from configs.so400m import get_config as get_a10_config
from configs.so400m_a100 import get_config as get_a100_config
from configs.imagenet100_a100 import get_config as get_imagenet100_config
from configs.so400m_local import get_config as get_local_config
from data.collator import DataCollator
from data.dataset import ClassAwareBatchSampler, ImageCaptionDataset
from data.tokenizer import CompactTokenizer, PROMPT_TEMPLATE, load_tokenizer, tokenize_texts
from data.transforms import get_imagenet100_train_transforms, get_train_transforms, get_val_transforms
from models.siglip2 import SigLIP2
from training.checkpoint import load_weights_checkpoint, make_checkpoint_snapshot
from training.trainer import Trainer, build_adamw_optimizer
from training.scheduler import get_cosine_schedule_with_warmup

from data.imagenet100 import (
    ALL_PARQUET_FILES, DATASET_ID as HF_DATASET, DATASET_REVISION as HF_DATASET_REVISION,
    EXPECTED_CLASSES, EXPECTED_SOURCE_TRAIN, EXPECTED_SOURCE_VALIDATION, TEST_FRACTION,
    expected_files_present, prepare_imagenet100,
)
CHECKPOINT_RE = re.compile(r"^checkpoint-(\d+)\.pt$")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the custom from-scratch SigLIP2-inspired dual encoder on ImageNet-100."
    )
    parser.add_argument("--config", choices=("local", "a10", "a100", "imagenet100", "debug"), default="local")
    parser.add_argument("--phase", type=int, choices=(1, 2), default=1)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--grad-accum", type=int)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--dataset-root", type=Path)
    parser.add_argument("--parquet-root", type=Path)
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--eval-every", type=int, help="Override validation interval in optimizer steps.")
    parser.add_argument("--save-every", type=int, help="Override full-resume checkpoint interval in optimizer steps.")
    parser.add_argument("--log-every", type=int, help="Override metrics logging interval in optimizer steps.")
    parser.add_argument("--profile-steps", type=int, help="Capture a short CPU/CUDA PyTorch profiler trace for this many optimizer steps.")
    parser.add_argument("--compile-model", action="store_true", help="Opt in to torch.compile(mode='reduce-overhead') for the main dual-encoder forward.")
    parser.add_argument("--prepare-data", action="store_true", help="Rebuild dataset metadata/images from downloaded parquet shards.")
    parser.add_argument("--skip-data-prep", action="store_true", help="Do not download; require prepared dataset files.")
    parser.add_argument("--no-resume", action="store_true", help="Start optimizer state from scratch; existing output files are preserved/updated.")
    parser.add_argument("--resume-from", type=Path)
    parser.add_argument("--fresh", action="store_true", help="For Phase 2, initialize from Phase-1 best weights and reset optimizer/scheduler/step.")
    parser.add_argument("--phase2-init-from", type=Path, help="Optional Phase-1 weights-only final.pt path for Phase 2.")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu", "mps"), default="auto")
    parser.add_argument("--wandb", action="store_true", help="Enable optional Weights & Biases logging.")
    parser.add_argument("--no-wandb", action="store_true", help="Disable W&B regardless of config.")
    parser.add_argument("--wandb-project", type=str, help="W&B project name (defaults to config/WANDB_PROJECT).")
    parser.add_argument("--wandb-entity", type=str, help="W&B username or team (defaults to WANDB_ENTITY).")
    parser.add_argument("--wandb-run-name", type=str, help="Explicit W&B run display name.")
    parser.add_argument("--wandb-group", type=str, help="Group related W&B runs, e.g. Phase 1 and Phase 2.")
    return parser.parse_args()


def get_config(name: str):
    return {"local": get_local_config, "a10": get_a10_config, "a100": get_a100_config, "imagenet100": get_imagenet100_config, "debug": get_debug_config}[name]()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def dataset_is_prepared(dataset_root: Path, *, verify_all_images: bool = True) -> bool:
    """Verify schema-v4 provenance and the experiment's only two split roles."""
    try:
        info_path = dataset_root / "dataset_info.json"
        if not info_path.is_file():
            return False
        try:
            info = json.loads(info_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return False
        if (
            info.get("schema_version") != 4
            or info.get("dataset_id") != HF_DATASET
            or info.get("dataset_revision") != HF_DATASET_REVISION
            or info.get("class_count") != EXPECTED_CLASSES
            or info.get("source_sample_count") != EXPECTED_SOURCE_TRAIN + EXPECTED_SOURCE_VALIDATION
            or info.get("test_fraction_of_combined_source") != TEST_FRACTION
            or info.get("train_fraction_of_combined_source") != 1.0 - TEST_FRACTION
            or info.get("split_seed") != 42
            or any(key in info for key in ("validation", "val"))
        ):
            return False
        # A previous three-way preparation must never be silently accepted.
        if (dataset_root / "val").exists() or (dataset_root / "validation").exists():
            return False

        classes = info.get("class_names")
        if not isinstance(classes, list) or len(classes) != EXPECTED_CLASSES or len(set(classes)) != EXPECTED_CLASSES:
            return False

        expected_splits = ("train", "test")
        split_class_counts: dict[str, dict[str, int]] = {}
        for directory in expected_splits:
            metadata = dataset_root / directory / "metadata.jsonl"
            image_dir = dataset_root / directory / "images"
            try:
                split_info = info[directory]
                expected_count = int(split_info["samples"])
                with metadata.open("r", encoding="utf-8") as handle:
                    rows = [json.loads(line) for line in handle if line.strip()]
            except (KeyError, TypeError, ValueError, OSError, json.JSONDecodeError):
                return False
            if expected_count <= 0 or len(rows) != expected_count or not image_dir.is_dir():
                return False
            if len(list(image_dir.glob("*.jpg"))) != expected_count:
                return False
            label_counts = Counter(str(row.get("label", "")).strip().lower() for row in rows)
            if set(label_counts) != set(classes) or any(count <= 0 for count in label_counts.values()):
                return False
            declared_counts = split_info.get("per_class")
            if not isinstance(declared_counts, dict) or declared_counts != dict(label_counts):
                return False
            split_class_counts[directory] = dict(label_counts)
            paths = [str(row.get("image", "")).strip() for row in rows]
            if any(
                not value
                or Path(value).is_absolute()
                or len(Path(value).parts) != 2
                or Path(value).parts[0] != "images"
                or Path(value).suffix.lower() != ".jpg"
                for value in paths
            ) or len(set(paths)) != len(paths):
                return False
            if verify_all_images:
                for relative in paths:
                    candidate = (metadata.parent / relative).resolve()
                    if candidate.parent != image_dir.resolve() or not candidate.is_file() or candidate.stat().st_size <= 0:
                        return False
            else:
                for relative in (paths[0], paths[-1]):
                    candidate = metadata.parent / relative
                    if not candidate.is_file() or candidate.stat().st_size <= 0:
                        return False

        train_count = int(info["train"]["samples"])
        test_count = int(info["test"]["samples"])
        source_partitions = info.get("source_partitions_merged_before_split")
        if not isinstance(source_partitions, dict):
            return False
        source_train = source_partitions.get("huggingface_train")
        source_hf_validation = source_partitions.get("huggingface_original_validation_merged_into_pool")
        if not isinstance(source_train, dict) or not isinstance(source_hf_validation, dict):
            return False
        if int(source_train.get("samples", -1)) != EXPECTED_SOURCE_TRAIN:
            return False
        if int(source_hf_validation.get("samples", -1)) != EXPECTED_SOURCE_VALIDATION:
            return False
        if train_count + test_count != EXPECTED_SOURCE_TRAIN + EXPECTED_SOURCE_VALIDATION:
            return False

        source_train_counts = source_train.get("per_class")
        source_hf_validation_counts = source_hf_validation.get("per_class")
        combined_source_counts = info.get("combined_source_per_class")
        if not all(isinstance(value, dict) for value in (
            source_train_counts, source_hf_validation_counts, combined_source_counts
        )):
            return False
        if any(set(value) != set(classes) for value in (
            source_train_counts, source_hf_validation_counts, combined_source_counts
        )):
            return False
        if EXPECTED_SOURCE_VALIDATION % EXPECTED_CLASSES != 0:
            return False
        expected_source_hf_validation_per_class = EXPECTED_SOURCE_VALIDATION // EXPECTED_CLASSES
        for class_name in classes:
            try:
                original_train_count = int(source_train_counts[class_name])
                original_hf_validation_count = int(source_hf_validation_counts[class_name])
                combined_count = int(combined_source_counts[class_name])
                train_class_count = int(split_class_counts["train"][class_name])
                test_class_count = int(split_class_counts["test"][class_name])
            except (KeyError, TypeError, ValueError):
                return False
            if original_hf_validation_count != expected_source_hf_validation_per_class:
                return False
            if combined_count != original_train_count + original_hf_validation_count:
                return False
            if combined_count != train_class_count + test_class_count:
                return False
            if test_class_count != max(1, int(round(combined_count * TEST_FRACTION))):
                return False
        if sum(int(value) for value in source_train_counts.values()) != EXPECTED_SOURCE_TRAIN:
            return False
        if sum(int(value) for value in source_hf_validation_counts.values()) != EXPECTED_SOURCE_VALIDATION:
            return False
        if sum(int(value) for value in combined_source_counts.values()) != EXPECTED_SOURCE_TRAIN + EXPECTED_SOURCE_VALIDATION:
            return False
        if info.get("source_image_shorter_side_px") != 160 or info.get("model_input_size_px") != 224:
            return False
        return True
    except (AttributeError, KeyError, TypeError, ValueError, OSError, json.JSONDecodeError, OverflowError):
        return False

def parquet_ready(parquet_root: Path) -> bool:
    return expected_files_present(parquet_root)


def download_parquet(parquet_root: Path) -> None:
    """Download the pinned ImageNet-100 parquet shards via Hugging Face Xet."""
    try:
        import hf_xet  # noqa: F401 - explicitly verify the Xet transport is installed
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise ImportError(
            "ImageNet-100 download requires huggingface_hub==0.30.2 and hf-xet. "
            "The Modal image installs both; do not disable Xet."
        ) from exc

    if os.environ.get("HF_HUB_DISABLE_XET", "0").strip().lower() in {"1", "true", "yes", "on"}:
        raise RuntimeError("HF_HUB_DISABLE_XET disables the requested hf-xet transfer path")
    parquet_root.mkdir(parents=True, exist_ok=True)
    print(
        f"Downloading {HF_DATASET}@{HF_DATASET_REVISION} with hf-xet "
        f"({len(ALL_PARQUET_FILES)} selected Parquet shards; concurrent snapshot download)"
    )
    snapshot_download(
        repo_id=HF_DATASET,
        repo_type="dataset",
        revision=HF_DATASET_REVISION,
        allow_patterns=list(ALL_PARQUET_FILES),
        local_dir=str(parquet_root),
        max_workers=8,
    )
    if not parquet_ready(parquet_root):
        missing = [filename for filename in ALL_PARQUET_FILES if not (parquet_root / filename).is_file()]
        raise RuntimeError(f"Pinned ImageNet-100 parquet download is incomplete. Missing: {missing[:3]}")


def prepare_dataset_if_needed(dataset_root: Path, parquet_root: Path, force: bool = False) -> None:
    if dataset_is_prepared(dataset_root) and not force:
        print(f"Verified ImageNet-100 dataset found: {dataset_root}")
        return
    if not parquet_ready(parquet_root):
        download_parquet(parquet_root)
    try:
        manifest = prepare_imagenet100(parquet_root, dataset_root, clean=True)
    except ImportError as exc:
        raise ImportError("ImageNet-100 extraction requires pyarrow and Pillow") from exc
    if not dataset_is_prepared(dataset_root):
        raise RuntimeError(f"ImageNet-100 preparation failed manifest/integrity checks at {dataset_root}")
    print(
        "Dataset manifest verified: "
        f"train={manifest['train']['samples']:,}, "
        f"test={manifest['test']['samples']:,}, classes={manifest['class_count']}"
    )


def read_class_names(dataset_root: Path) -> tuple[list[str], dict[str, int]]:
    """Build the known class vocabulary from the manifest and training labels only.

    The final test metadata is not consulted to construct prompts or class IDs.
    Test labels are consumed by the evaluator after training has completed.
    """
    info_path = dataset_root / "dataset_info.json"
    info = json.loads(info_path.read_text(encoding="utf-8"))
    class_names = [str(name).strip().lower() for name in info.get("class_names", [])]
    if len(class_names) != EXPECTED_CLASSES or len(set(class_names)) != EXPECTED_CLASSES:
        raise ValueError(
            f"Manifest must define exactly {EXPECTED_CLASSES} unique class names; found {len(class_names)}"
        )
    train_metadata = dataset_root / "train" / "metadata.jsonl"
    class_name_set = set(class_names)
    train_counts: dict[str, int] = {}
    with train_metadata.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            item = json.loads(line)
            label = str(item.get("label", "")).strip().lower()
            text = str(item.get("text", "")).strip().lower()
            if label not in class_name_set:
                raise ValueError(f"Unknown training class label in {train_metadata}:{line_number}: {label!r}")
            expected = PROMPT_TEMPLATE.format(label=label)
            if text != expected:
                raise ValueError(
                    f"Caption mismatch in {train_metadata}:{line_number}; expected {expected!r}, got {text!r}. "
                    "Regenerate ImageNet-100 with data/imagenet100.py."
                )
            train_counts[label] = train_counts.get(label, 0) + 1
    if set(train_counts) != set(class_names):
        raise ValueError(
            "Training split does not contain every manifest class: "
            f"missing={sorted(set(class_names) - set(train_counts))[:5]}"
        )
    expected_train_count = int(info.get("train", {}).get("samples", -1))
    if sum(train_counts.values()) != expected_train_count:
        raise ValueError(
            f"Training metadata count mismatch: read {sum(train_counts.values()):,}, "
            f"manifest declares {expected_train_count:,}"
        )
    print(
        f"ImageNet-100 class vocabulary loaded from manifest/training data: "
        f"{len(class_names)} classes | train={sum(train_counts.values()):,}. "
        "The test split is not used to construct training prompts."
    )
    return class_names, train_counts

def find_latest_checkpoint(output_dir: Path) -> Path | None:
    # A stale checkpoint-final.pt from an earlier run must not override a newer
    # periodic checkpoint produced by a later interrupted run. Atomic saves make
    # the modification time a reliable recency signal within this output folder.
    candidates = []
    final = output_dir / "checkpoint-final.pt"
    if final.is_file():
        candidates.append(final)
    for path in output_dir.glob("checkpoint-*.pt"):
        if CHECKPOINT_RE.match(path.name):
            candidates.append(path)
    if not candidates:
        return None
    return max(candidates, key=lambda path: path.stat().st_mtime_ns)


def choose_device(requested: str) -> torch.device:
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda was requested, but CUDA is unavailable")
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("--device mps was requested, but MPS is unavailable")
    return device



def _probe_adamw_and_checkpoint_snapshot(model, config, device) -> float:
    """Run one fused AdamW update and clone the same resume snapshot as training.

    This is deliberately a temporary, reversible probe. It catches optimizer
    moment allocation and the extra device memory required by asynchronous
    checkpoint snapshots before the long training run begins.
    """
    device = torch.device(device)
    original_state = {
        key: value.detach().cpu().clone()
        for key, value in model.state_dict().items()
    }
    optimizer = build_adamw_optimizer(model, config, device)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        int(float(config.warmup_ratio) * int(config.max_steps)),
        int(config.max_steps),
    )
    snapshot = None
    try:
        torch.nn.utils.clip_grad_norm_(
            model.parameters(), float(config.gradient_clip_norm)
        )
        optimizer.step()
        scheduler.step()
        if not optimizer.state:
            raise RuntimeError(
                "AdamW completed the preflight step without allocating optimizer state; "
                "cannot validate the production checkpoint memory path."
            )
        snapshot = make_checkpoint_snapshot(
            model,
            optimizer,
            scheduler,
            step=1,
            config=config,
            scaler=None,
            best_val_loss=None,
            best_val_accuracy=None,
        )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            peak_gib = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
        else:
            peak_gib = 0.0
        return peak_gib
    finally:
        # Do not let the probe's optimizer update leak into the actual run.
        model.load_state_dict(original_state, strict=True)
        model.zero_grad(set_to_none=True)
        if snapshot is not None:
            del snapshot
        optimizer.state.clear()
        del scheduler, optimizer
        if device.type == "cuda":
            torch.cuda.empty_cache()


def run_a100_preflight(model, train_loader, class_input_ids, class_attention_mask, config, device) -> None:
    """Exercise B=256 BF16 forward/backward, fused AdamW and checkpoint cloning."""
    if device.type != "cuda" or not bool(getattr(config, "preflight_enabled", False)):
        return
    device_name = torch.cuda.get_device_name(device)
    if "A100" not in device_name.upper():
        raise RuntimeError(f"This release profile requires an NVIDIA A100; detected {device_name!r}")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError(f"The assigned GPU does not report BF16 support: {device_name}")
    if int(config.per_device_batch_size) != 256 or int(config.image_size) != 224:
        raise RuntimeError("The ImageNet-100 production profile requires batch_size=256 and image_size=224")
    if bool(getattr(config, "deduplicate_class_prompt_text", False)) and float(
        getattr(config, "attention_dropout", 0.0)
    ) != 0.0:
        raise RuntimeError("Unique class-prompt encoding requires zero text attention dropout")

    python_state = random.getstate()
    torch_state = torch.get_rng_state()
    cuda_state = torch.cuda.get_rng_state_all()
    try:
        try:
            import numpy as np
            numpy_state = np.random.get_state()
        except ImportError:
            np = None
            numpy_state = None

        # Use a standalone zero-worker loader for the dry batch. This avoids
        # spawning/advancing the persistent workers used by the real trainer.
        probe_loader = DataLoader(
            train_loader.dataset,
            batch_sampler=train_loader.batch_sampler,
            collate_fn=train_loader.collate_fn,
            num_workers=0,
            pin_memory=False,
        )
        batch = next(iter(probe_loader))
        if int(batch["pixel_values"].shape[0]) != int(config.per_device_batch_size):
            raise RuntimeError("A100 preflight did not receive a full physical batch of 256 images")
        pixels = batch["pixel_values"].to(device, non_blocking=True)
        image_sizes = batch.get("image_sizes")
        if pixels.dtype == torch.uint8:
            if not bool(getattr(config, "gpu_augment", False)):
                raise RuntimeError("A100 preflight received raw uint8 images while GPU augmentation is disabled")
            from data.transforms import GPUTrainAugment
            gpu_augmenter = GPUTrainAugment(int(config.image_size)).to(device)
            gpu_augmenter.train()
            image_sizes = image_sizes.to(device, non_blocking=True) if image_sizes is not None else None
            pixels = gpu_augmenter(pixels, image_sizes=image_sizes)
        pixels = pixels.contiguous(memory_format=torch.channels_last)
        targets_cpu = batch["labels"].to(dtype=torch.long)
        if bool(getattr(config, "deduplicate_class_prompt_text", False)):
            expected_ids = class_input_ids.index_select(0, targets_cpu)
            expected_mask = class_attention_mask.index_select(0, targets_cpu)
            if not torch.equal(batch["input_ids"], expected_ids) or not torch.equal(
                batch["attention_mask"], expected_mask
            ):
                raise RuntimeError(
                    "Per-image text tokens do not exactly match the indexed class prompts; "
                    "cannot use unique-class text encoding safely."
                )
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        targets = targets_cpu.to(device, non_blocking=True, dtype=torch.long)
        extra_ids = class_input_ids.to(device, non_blocking=True)
        extra_mask = class_attention_mask.to(device, non_blocking=True)
        from losses.siglip import SigLipLoss
        import torch.nn.functional as F

        was_training = model.training
        model.train()
        model.zero_grad(set_to_none=True)
        torch.cuda.reset_peak_memory_stats(device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            if bool(getattr(config, "deduplicate_class_prompt_text", False)):
                outputs = model.forward_class_prompts(
                    pixel_values=pixels,
                    class_input_ids=extra_ids,
                    class_attention_mask=extra_mask,
                    sample_class_indices=targets,
                )
            else:
                outputs = model(
                    pixel_values=pixels,
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    extra_text_input_ids=extra_ids,
                    extra_text_attention_mask=extra_mask,
                )
            loss_siglip = SigLipLoss()(outputs["logits"], targets)
            scale = model.logit_scale.float().clamp(max=math.log(100.0)).exp()
            class_logits = scale * (outputs["image_embeds"].float() @ outputs["class_embeds"].float().T) + model.logit_bias.float()
            loss_class = F.cross_entropy(class_logits, targets)
            total_loss = loss_siglip + float(config.class_loss_weight) * loss_class
        if not bool(torch.isfinite(total_loss).item()):
            raise FloatingPointError(f"A100 preflight loss is non-finite: {total_loss.detach().cpu().item()}")
        total_loss.backward()
        grad_tensors = [parameter.grad for parameter in model.parameters() if parameter.grad is not None]
        if not grad_tensors:
            raise RuntimeError("A100 preflight produced no parameter gradients")
        if any(not bool(torch.isfinite(grad).all().item()) for grad in grad_tensors):
            raise FloatingPointError("A100 preflight produced non-finite gradients")

        update_checkpoint_peak = _probe_adamw_and_checkpoint_snapshot(model, config, device)
        peak_gib = max(
            torch.cuda.max_memory_allocated(device) / (1024 ** 3),
            update_checkpoint_peak,
        )
        print(
            f"A100 preflight passed | batch=256 | resolution=224 | BF16 | "
            f"loss={total_loss.detach().float().item():.5f} | "
            f"optimizer+checkpoint peak_allocated={peak_gib:.2f} GiB"
        )
        model.zero_grad(set_to_none=True)
        model.train(was_training)
        del outputs, total_loss, loss_siglip, loss_class, class_logits
        del pixels, image_sizes, input_ids, attention_mask, targets, extra_ids, extra_mask, batch, probe_loader
        if "gpu_augmenter" in locals():
            del gpu_augmenter
        torch.cuda.empty_cache()
    except torch.cuda.OutOfMemoryError as exc:
        model.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        raise RuntimeError(
            "The exact batch-256 / 224px BF16 forward/backward, fused AdamW first step, "
            "or resume-checkpoint snapshot preflight ran out of A100 memory. Training "
            "was not started; do not retry by silently reducing the batch size."
        ) from exc
    finally:
        # Reset the sampler and random sources so the actual first training epoch
        # is not affected by the one-batch dry run.
        try:
            train_loader.batch_sampler.epoch = 0
        except Exception:
            pass
        random.setstate(python_state)
        torch.set_rng_state(torch_state)
        torch.cuda.set_rng_state_all(cuda_state)
        if numpy_state is not None:
            np.random.set_state(numpy_state)


def run_training(args: argparse.Namespace, checkpoint_callback=None) -> Path:
    config = get_config(args.config)
    config.phase = int(args.phase)
    if args.max_steps is not None:
        config.max_steps = int(args.max_steps)
    if args.batch_size is not None:
        config.per_device_batch_size = int(args.batch_size)
    if args.grad_accum is not None:
        config.gradient_accumulation_steps = int(args.grad_accum)
    if args.num_workers is not None:
        config.num_workers = int(args.num_workers)
    if getattr(args, "eval_every", None) is not None:
        config.eval_every = int(args.eval_every)
    if getattr(args, "save_every", None) is not None:
        config.save_every = int(args.save_every)
    if getattr(args, "log_every", None) is not None:
        config.log_every = int(args.log_every)
    if getattr(args, "profile_steps", None) is not None:
        config.profile_steps = int(args.profile_steps)
    if getattr(args, "compile_model", False):
        config.compile_model = True
    if config.phase >= 2:
        # Phase 2 carries EMA, masked-patch and local/global graphs. Use the
        # architecture-specific lower batch and checkpointing defaults unless
        # the caller explicitly overrides the physical batch.
        if args.batch_size is None:
            config.per_device_batch_size = int(
                getattr(config, "phase2_per_device_batch_size", config.per_device_batch_size)
            )
        if hasattr(config, "phase2_max_steps") and args.max_steps is None:
            config.max_steps = int(config.phase2_max_steps)
        if bool(getattr(config, "phase2_gradient_checkpointing", False)):
            config.gradient_checkpointing = True
        if getattr(args, "save_every", None) is None:
            config.save_every = int(getattr(config, "phase2_save_every", config.save_every))
        if bool(getattr(config, "phase2_validate_during_training", False)):
            config.validate_during_training = True
            if getattr(args, "eval_every", None) is None:
                config.eval_every = int(getattr(config, "phase2_eval_every", config.eval_every))
        if bool(getattr(config, "phase2_validate_at_end", False)):
            config.validate_at_end = True
    if config.per_device_batch_size < 2:
        raise ValueError("--batch-size must be >=2. Gradient accumulation does not increase SigLIP negatives.")
    if config.gradient_accumulation_steps < 1:
        raise ValueError("--grad-accum must be positive")

    if config.phase >= 2:
        config.learning_rate = float(config.phase2_learning_rate)
    if args.wandb and not args.no_wandb:
        config.wandb_enabled = True
    if args.no_wandb:
        config.wandb_enabled = False
    if getattr(args, "wandb_project", None):
        config.wandb_project = args.wandb_project
    if getattr(args, "wandb_entity", None):
        config.wandb_entity = args.wandb_entity
    if getattr(args, "wandb_run_name", None):
        config.wandb_run_name = args.wandb_run_name
    if getattr(args, "wandb_group", None):
        config.wandb_group = args.wandb_group

    seed_everything(int(config.seed))
    dataset_root = (args.dataset_root or Path(config.dataset_root)).expanduser().resolve()
    parquet_root = (args.parquet_root or dataset_root.parent / "parquet").expanduser().resolve()
    output_root = (args.output_dir or Path(config.output_dir)).expanduser().resolve()
    phase_dir = output_root / f"phase{config.phase}"
    config.dataset_root = str(dataset_root)
    config.train_data_path = str(dataset_root / "train")
    config.test_data_path = str(dataset_root / "test")
    config.output_dir = str(phase_dir)
    config.inference_output_dir = str(phase_dir / "inference")

    if args.no_resume or args.fresh:
        existing = [phase_dir / "metrics.jsonl", phase_dir / "best.pt", phase_dir / "final.pt", phase_dir / "checkpoint-final.pt"]
        existing = [path for path in existing if path.exists()]
        if existing:
            print(
                "WARNING: fresh optimizer state requested but prior run artifacts exist. "
                "They will not be deleted; use a new --output-dir for a fully isolated fresh run. "
                f"Existing examples: {[str(path) for path in existing]}"
            )

    if args.skip_data_prep:
        if not dataset_is_prepared(dataset_root):
            raise FileNotFoundError(f"Prepared dataset files are missing under {dataset_root}")
    else:
        prepare_dataset_if_needed(dataset_root, parquet_root, force=bool(args.prepare_data))

    class_names, class_counts = read_class_names(dataset_root)
    train_prompts = [PROMPT_TEMPLATE.format(label=name) for name in class_names]
    base_tokenizer = load_tokenizer(config.tokenizer_name, revision=config.tokenizer_revision)
    tokenizer = CompactTokenizer.build(base_tokenizer, train_prompts, config.max_length)
    config.vocab_size = tokenizer.vocab_size
    config.compact_tokenizer_state = tokenizer.to_state()
    config.class_names = class_names
    class_input_ids, class_attention_mask = tokenize_texts(tokenizer, train_prompts, config.max_length)
    print(
        f"Compact text vocabulary: {tokenizer.vocab_size:,} used tokens "
        f"(instead of {len(base_tokenizer):,} tokenizer entries)"
    )

    device = choose_device(args.device)
    gpu_preprocess = device.type == "cuda" and bool(getattr(config, "gpu_augment", True))
    if gpu_preprocess:
        # Raw uint8 decode + padding-aware GPU augment is the production A100 path.
        # Keep the PIL implementation only as a CPU/local fallback.
        cpu_train_transform = None
    elif getattr(config, "augmentation_profile", "") == "imagenet100_randaugment_erasing_v1":
        cpu_train_transform = get_imagenet100_train_transforms(config.image_size)
    else:
        cpu_train_transform = get_train_transforms(config.image_size)
    train_dataset = ImageCaptionDataset(
        config.train_data_path,
        transform=None if gpu_preprocess else cpu_train_transform,
        tokenizer=tokenizer,
        max_length=config.max_length,
        gpu_preprocess=gpu_preprocess,
    )
    if train_dataset.class_names != class_names:
        raise RuntimeError("Training dataset class-ID mapping differs from the prompt mapping")

    imagenet100_release = getattr(config, "augmentation_profile", "") == "imagenet100_randaugment_erasing_v1"
    if imagenet100_release:
        # The ImageNet-100 release is intentionally a strict two-way experiment.
        # Do not construct a validation Dataset/Loader or select checkpoints
        # using either the final test split or any upstream source split.
        config.validate_during_training = False
        config.validate_at_end = False
        config.early_stopping = False
        config.eval_every = 0
        validation_enabled = False
    else:
        validation_enabled = bool(getattr(config, "validate_during_training", False)) or bool(
            getattr(config, "validate_at_end", False)
        )

    val_dataset = None
    if validation_enabled:
        val_data_path = getattr(config, "val_data_path", None)
        if not val_data_path:
            raise ValueError("Validation is enabled but config.val_data_path is not configured")
        val_dataset = ImageCaptionDataset(
            val_data_path,
            transform=get_val_transforms(config.image_size),
            tokenizer=tokenizer,
            max_length=config.max_length,
        )
        if val_dataset.class_names != class_names:
            raise RuntimeError("Validation dataset class-ID mapping differs from the training prompt mapping")

    if len(train_dataset) < config.per_device_batch_size:
        raise ValueError("Training split must contain at least one complete physical batch")
    if val_dataset is not None and len(val_dataset) < config.per_device_batch_size:
        raise ValueError("Validation split must contain at least one complete physical batch")

    batch_sampler = ClassAwareBatchSampler(train_dataset, config.per_device_batch_size, config.seed)
    steps_per_epoch = len(batch_sampler)
    if steps_per_epoch < 1:
        raise RuntimeError("ImageNet-100 has no complete batches at the configured physical batch size")
    if imagenet100_release:
        if len(class_names) != EXPECTED_CLASSES or config.phase != 1:
            raise RuntimeError("The ImageNet-100 scratch release requires exactly 100 classes and Phase 1")
        if args.max_steps is None:
            config.max_steps = int(config.epochs) * steps_per_epoch
        if args.eval_every not in (None, 0):
            raise ValueError("The two-way ImageNet-100 release has no validation interval; omit --eval-every")
        config.eval_every = 0
        if args.save_every is None:
            # Five-epoch checkpoint cadence limits lost work on a preempted GPU
            # without snapshotting the multi-GB AdamW state too frequently.
            config.save_every = 5 * steps_per_epoch
    if config.max_steps < 1:
        raise ValueError("--max-steps must be positive")
    print(
        f"Training schedule: {steps_per_epoch:,} optimizer steps/epoch × "
        f"{config.max_steps / steps_per_epoch:.2f} epochs = {config.max_steps:,} steps; "
        f"in-training evaluation={'enabled' if validation_enabled else 'disabled'}; "
        f"resume checkpoint every {config.save_every:,} steps."
    )
    estimated_examples = config.max_steps * config.per_device_batch_size * config.gradient_accumulation_steps
    if estimated_examples:
        print(f"Planned image presentations: {estimated_examples:,}")
    common = {
        "num_workers": config.num_workers,
        "collate_fn": DataCollator(),
        "pin_memory": device.type == "cuda",
        "persistent_workers": config.num_workers > 0,
    }
    if config.num_workers > 0:
        common["prefetch_factor"] = max(1, int(getattr(config, "loader_prefetch_factor", 4)))
        common["in_order"] = bool(getattr(config, "loader_in_order", False))
    train_loader = DataLoader(train_dataset, batch_sampler=batch_sampler, **common)
    val_loader = None
    if val_dataset is not None:
        val_num_workers = max(0, int(getattr(config, "eval_num_workers", config.num_workers)))
        val_common = {
            "num_workers": val_num_workers,
            "collate_fn": DataCollator(),
            "pin_memory": device.type == "cuda",
            "persistent_workers": val_num_workers > 0,
        }
        if val_num_workers > 0:
            val_common["prefetch_factor"] = max(1, int(getattr(config, "loader_prefetch_factor", 4)))
            val_common["in_order"] = True
        val_loader = DataLoader(
            val_dataset,
            batch_size=config.per_device_batch_size,
            shuffle=False,
            drop_last=False,
            **val_common,
        )

    model = SigLIP2(config)
    model.to(device)

    resume_checkpoint = None
    if args.resume_from is not None:
        resume_checkpoint = args.resume_from.expanduser().resolve()
        if not resume_checkpoint.is_file():
            raise FileNotFoundError(resume_checkpoint)
    elif not args.no_resume and not args.fresh:
        resume_checkpoint = find_latest_checkpoint(phase_dir)

    if args.fresh:
        if config.phase != 2:
            # For Phase 1 --fresh simply means no optimizer/checkpoint resume.
            resume_checkpoint = None
        else:
            if args.resume_from is not None:
                raise ValueError("--fresh and --resume-from are mutually exclusive")
            phase1_best = args.phase2_init_from or (output_root / "phase1" / "final.pt")
            phase1_best = phase1_best.expanduser().resolve()
            if not phase1_best.is_file():
                raise FileNotFoundError(
                    f"Phase-2 --fresh needs Phase-1 final weights at {phase1_best}. "
                    "Train Phase 1 first or pass --phase2-init-from with final.pt."
                )
            state = load_weights_checkpoint(phase1_best, model, device=device)
            print(f"Initialized Phase 2 from Phase-1 weights at step {state.get('step')}; optimizer/step reset")
            resume_checkpoint = None

    print("=" * 72)
    print(f"Model: custom SigLIP2-inspired dual encoder (random initialization), profile={config.variant}")
    test_description = "reserved for one post-training evaluation" if imagenet100_release else "configured separately"
    print(
        f"Device: {device}; train={len(train_dataset):,}; final test={test_description}; "
        f"classes={len(class_names)}"
    )
    print(f"Image size={config.image_size}; hidden={config.hidden_size}; layers/tower={config.num_layers}; compact_vocab={config.vocab_size}")
    print(f"Physical batch={config.per_device_batch_size}; accumulation={config.gradient_accumulation_steps}; objective=SigLIP + {config.class_loss_weight:g}*class-CE")
    print(
        f"GPU JPEG decode/augment={gpu_preprocess}; workers={config.num_workers}; "
        f"prefetch_factor={getattr(config, 'loader_prefetch_factor', 2)}; "
        f"GPU prefetch={getattr(config, 'cuda_prefetch', False)}; "
        f"compile={getattr(config, 'compile_model', False)}; "
        f"in-training evaluation={validation_enabled}"
    )
    print(f"Output directory: {phase_dir}")
    print("=" * 72)

    if getattr(config, "augmentation_profile", "") == "imagenet100_randaugment_erasing_v1":
        run_manifest = {
            "project": "custom_from_scratch_siglip2_inspired_dual_encoder",
            "initialization": "random_encoder_and_projection_weights; pretrained_tokenizer_only",
            "dataset_id": HF_DATASET,
            "dataset_revision": HF_DATASET_REVISION,
            "dataset_info": json.loads((dataset_root / "dataset_info.json").read_text(encoding="utf-8")),
            "architecture": {
                "vision_family": "ViT-B/16-style",
                "image_size": config.image_size,
                "patch_size": config.patch_size,
                "hidden_size": config.hidden_size,
                "layers_per_tower": config.num_layers,
                "heads": config.num_heads,
                "projection_size": config.projection_size,
                "text_tower": "custom, randomly initialized, 12-layer transformer",
            },
            "objective": "class-aware multi-positive sigmoid contrastive loss + 0.25 * class-prompt cross entropy",
            "checkpoint_selection": "final_training_state_no_validation; held-out test is never used for selection",
            "split_policy": "stratified_80_20_over_combined_131689_huggingface_source_examples",
            "training": {
                "epochs_target": config.epochs,
                "steps_per_epoch": steps_per_epoch,
                "max_steps": config.max_steps,
                "batch_size": config.per_device_batch_size,
                "learning_rate": config.learning_rate,
                "warmup_ratio": config.warmup_ratio,
                "weight_decay": config.weight_decay,
                "precision": config.amp_dtype,
                "cpu_fallback_augmentation_profile": config.augmentation_profile,
                "active_gpu_augmentation_profile": getattr(config, "gpu_augmentation_profile", None),
                "gpu_augment": bool(getattr(config, "gpu_augment", False)),
                "deduplicate_class_prompt_text": bool(
                    getattr(config, "deduplicate_class_prompt_text", False)
                ),
                "loader_num_workers": int(config.num_workers),
                "loader_prefetch_factor": int(getattr(config, "loader_prefetch_factor", 2)),
                "loader_in_order": bool(getattr(config, "loader_in_order", True)),
                "max_training_seconds": config.max_training_seconds,
            },
            "wandb_project": config.wandb_project,
        }
        manifest_path = phase_dir / "run_manifest.json"
        manifest_path.write_text(json.dumps(run_manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        run_a100_preflight(model, train_loader, class_input_ids, class_attention_mask, config, device)

    trainer = Trainer(
        model=model,
        config=config,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        resume_checkpoint=resume_checkpoint,
        class_names=class_names,
        class_input_ids=class_input_ids,
        class_attention_mask=class_attention_mask,
        checkpoint_callback=checkpoint_callback,
    )
    trainer.train()

    selected_weights_path = phase_dir / ("best.pt" if validation_enabled else "final.pt")
    if not selected_weights_path.is_file():
        raise RuntimeError(
            f"Training finished without its expected weights-only checkpoint at {selected_weights_path}. "
            "Inspect the final checkpoint and metrics.jsonl before evaluating."
        )
    selected_checkpoint = load_weights_checkpoint(selected_weights_path, model, ema=trainer.ema, device=device)
    selected_step = int(selected_checkpoint.get("step", trainer.step))
    if selected_step != trainer.step:
        print(
            f"Exporting selected model from optimizer step {selected_step:,}; "
            f"training finished at step {trainer.step:,}."
        )
    from inference import export_inference_bundle
    export_inference_bundle(
        output_dir=Path(config.inference_output_dir),
        model=model,
        config=config,
        class_names=class_names,
        tokenizer_state=tokenizer.to_state(),
        step=selected_step,
        best_val_loss=trainer.best_val_loss if validation_enabled else None,
        best_val_accuracy=trainer.best_val_accuracy if validation_enabled and trainer.best_val_accuracy >= 0 else None,
        checkpoint_selection_policy=(
            "validation_top1_then_loss" if validation_enabled else "final_training_state_no_validation"
        ),
        base_tokenizer=base_tokenizer,
    )
    inference_weights = Path(config.inference_output_dir) / "model.safetensors"
    size_mib = inference_weights.stat().st_size / (1024 ** 2)
    print(f"Compact inference bundle saved to: {config.inference_output_dir} ({size_mib:.1f} MiB weights-only)")
    return Path(config.inference_output_dir)


def main() -> None:
    args = parse_args()
    run_training(args)


if __name__ == "__main__":
    main()
