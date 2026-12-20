from __future__ import annotations

import json
import math
import os
import random
import queue
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.amp import GradScaler, autocast
from torch import nn

try:  # Package import (e.g. siglip2.training.trainer)
    from ..losses.local_global import LocalGlobalLoss
    from ..losses.masked_patch import MaskedPatchLoss
    from ..losses.siglip import SigLipLoss
    from ..models.emamodel import EMAModel
except ImportError:  # Flat extracted project launched with `python train.py`
    from losses.local_global import LocalGlobalLoss
    from losses.masked_patch import MaskedPatchLoss
    from losses.siglip import SigLipLoss
    from models.emamodel import EMAModel

from .checkpoint import (
    load_checkpoint,
    load_weights_checkpoint,
    make_checkpoint_snapshot,
    save_checkpoint_snapshot,
    save_weights_checkpoint,
)
from .scheduler import get_cosine_schedule_with_warmup
from .wandb_utils import flatten_wandb_metrics, resolve_wandb_run_id
try:
    from ..data.transforms import GPUTrainAugment
except ImportError:
    from data.transforms import GPUTrainAugment


class CUDAPrefetcher:
    """Overlap DataLoader work and H2D copies with current CUDA computation.

    A dedicated host thread advances the DataLoader and immediately enqueues
    non-blocking device copies on ``copy_stream``. The next batch is prepared
    while the training thread launches the current batch's forward/backward
    work. The compute stream waits only on the copy-stream dependency when the
    prefetched batch is consumed; it does not synchronize the CPU with CUDA.

    DataLoader iterators are created on the training thread (not from the
    producer thread) because worker creation/forking from a background thread
    can be unsafe on Linux.
    """

    _END_OF_EPOCH = object()

    def __init__(self, loader, device: torch.device, device_keys=None):
        self.loader = loader
        self.iterator = iter(loader)
        self.device = torch.device(device)
        self.device_keys = None if device_keys is None else frozenset(device_keys)
        self.copy_stream = torch.cuda.Stream(device=self.device)
        self.host_executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="siglip-batch-prefetch"
        )
        self.pending_batch_future = self.host_executor.submit(self._read_and_transfer)
        try:
            self.next_batch = self._resolve_pending_batch()
        except BaseException:
            self.close()
            raise

    def _read_and_transfer(self):
        """Fetch one CPU batch and enqueue its H2D transfer on the copy stream."""
        try:
            batch = next(self.iterator)
        except StopIteration:
            return self._END_OF_EPOCH

        with torch.cuda.device(self.device):
            with torch.cuda.stream(self.copy_stream):
                moved = {
                    key: value.to(self.device, non_blocking=True)
                    if torch.is_tensor(value)
                    and (self.device_keys is None or key in self.device_keys)
                    else value
                    for key, value in batch.items()
                }
        return moved

    def _resolve_pending_batch(self):
        future = self.pending_batch_future
        self.pending_batch_future = None
        batch = future.result()
        if batch is self._END_OF_EPOCH:
            # Keep DataLoader worker construction on the main/training thread.
            self.iterator = iter(self.loader)
            self.pending_batch_future = self.host_executor.submit(self._read_and_transfer)
            batch = self.pending_batch_future.result()
            self.pending_batch_future = None
            if batch is self._END_OF_EPOCH:
                raise RuntimeError("Training DataLoader yielded no batches in a new epoch")
        return batch

    def next(self, prefetch_next: bool = True):
        if self.next_batch is None:
            if self.pending_batch_future is None:
                self.pending_batch_future = self.host_executor.submit(self._read_and_transfer)
            self.next_batch = self._resolve_pending_batch()

        current_stream = torch.cuda.current_stream(self.device)
        # This inserts a device-side dependency; it does not block the host
        # thread waiting for all CUDA work to finish.
        current_stream.wait_stream(self.copy_stream)
        batch = self.next_batch
        for value in batch.values():
            value_device = getattr(value, "device", None)
            if torch.is_tensor(value) and value_device is not None and value_device.type == "cuda":
                value.record_stream(current_stream)
        self.next_batch = None

        # Fetch AND enqueue H2D for the following batch immediately. The
        # producer thread works concurrently with the caller's GPU step. The
        # caller suppresses this final prefetch when it knows the optimizer
        # update about to be computed will reach max_steps.
        if prefetch_next:
            self.pending_batch_future = self.host_executor.submit(self._read_and_transfer)
        return batch

    def close(self):
        executor = getattr(self, "host_executor", None)
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=True)
            self.host_executor = None


class AsyncMetricLogger:
    """Copy scalar metrics and write JSONL/W&B from a background thread.

    CUDA scalar copies use a dedicated stream and pinned host buffers. The
    training thread never calls cuda.synchronize() or tensor.item() to log.
    """

    def __init__(self, metrics_path: Path, wandb_run=None, device=None):
        self.metrics_path = Path(metrics_path)
        self.metrics_path.parent.mkdir(parents=True, exist_ok=True)
        self.wandb_run = wandb_run
        self.device = torch.device(device) if device is not None else torch.device("cpu")
        self.cuda_stream = (torch.cuda.Stream(device=self.device)
                            if self.device.type == "cuda" else None)
        self.tasks: queue.Queue = queue.Queue()
        self.error: BaseException | None = None
        self.thread = threading.Thread(target=self._worker, name="siglip-metric-writer", daemon=True)
        self.thread.start()

    def submit(self, metrics: dict, step: int, gpu_events=None):
        scalar_payload = {"step": int(step)}
        host_copies = {}
        ready_event = None
        if self.cuda_stream is not None:
            producer_event = torch.cuda.Event()
            producer_event.record(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(self.cuda_stream):
                self.cuda_stream.wait_event(producer_event)
                for key, value in metrics.items():
                    if torch.is_tensor(value):
                        if value.numel() != 1:
                            continue
                        host = torch.empty((), dtype=value.dtype, device="cpu", pin_memory=True)
                        host.copy_(value.detach().reshape(()), non_blocking=True)
                        host_copies[key] = host
                    elif isinstance(value, (int, float, bool)):
                        scalar_payload[key] = value.item() if isinstance(value, bool) else value
                ready_event = torch.cuda.Event()
                ready_event.record(self.cuda_stream)
        else:
            for key, value in metrics.items():
                if torch.is_tensor(value):
                    if value.numel() == 1:
                        scalar_payload[key] = value.detach().item()
                elif isinstance(value, (int, float, bool)):
                    scalar_payload[key] = int(value) if isinstance(value, bool) else value
        self.tasks.put((scalar_payload, host_copies, ready_event, gpu_events))

    def _worker(self):
        while True:
            task = self.tasks.get()
            try:
                if task is None:
                    return
                payload, host_copies, ready_event, gpu_events = task
                if ready_event is not None:
                    ready_event.synchronize()
                    for key, host in host_copies.items():
                        payload[key] = host.item()
                if gpu_events is not None:
                    start_event, end_event = gpu_events
                    end_event.synchronize()
                    gpu_seconds = max(start_event.elapsed_time(end_event) / 1000.0, 1e-9)
                    payload["train/gpu_window_seconds"] = gpu_seconds
                    payload["train/gpu_steps_per_second"] = float(
                        payload.get("train/window_steps", 0)
                    ) / gpu_seconds
                    payload["train/gpu_samples_per_second"] = float(
                        payload.get("train/window_samples", 0)
                    ) / gpu_seconds
                with self.metrics_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
                if self.wandb_run is not None:
                    wandb_payload = flatten_wandb_metrics(payload)
                    if wandb_payload:
                        self.wandb_run.log(wandb_payload)
            except BaseException as exc:
                # Telemetry is not allowed to terminate or stall optimization.
                self.error = exc
                print(f"Background metric logging error (training continues): {exc}")
            finally:
                self.tasks.task_done()

    def close(self):
        self.tasks.join()
        self.tasks.put(None)
        self.tasks.join()
        self.thread.join(timeout=10.0)
        if self.error is not None:
            print(f"One or more background metric writes failed: {self.error}")


def build_adamw_optimizer(model, config, device=None):
    """Build the exact AdamW parameter groups shared by training and preflight."""
    if device is None:
        try:
            device = next(model.parameters()).device
        except StopIteration as exc:
            raise ValueError("Cannot build AdamW for a model without parameters") from exc
    device = torch.device(device)
    decay_params, no_decay_params = [], []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        lowered = name.lower()
        if (
            parameter.ndim <= 1
            or lowered.endswith("bias")
            or "norm" in lowered
            or "probe" in lowered
            or "token_embed" in lowered
            or "pos_embed" in lowered
        ):
            no_decay_params.append(parameter)
        else:
            decay_params.append(parameter)
    optimizer_groups = []
    weight_decay = float(getattr(config, "weight_decay", 0.05))
    if decay_params:
        optimizer_groups.append({"params": decay_params, "weight_decay": weight_decay})
    if no_decay_params:
        optimizer_groups.append({"params": no_decay_params, "weight_decay": 0.0})
    if not optimizer_groups:
        raise ValueError("AdamW requires at least one trainable model parameter")
    return torch.optim.AdamW(
        optimizer_groups,
        lr=float(config.learning_rate),
        betas=(0.9, 0.95),
        fused=(device.type == "cuda"),
    )


class Trainer:
    """Custom SigLIP-style dual-encoder trainer with optional Phase 2 objectives."""

    def __init__(
        self,
        model,
        config,
        train_loader,
        val_loader=None,
        device=None,
        amp_device=None,
        resume_checkpoint=None,
        checkpoint_callback=None,
        class_names: list[str] | None = None,
        class_input_ids: torch.Tensor | None = None,
        class_attention_mask: torch.Tensor | None = None,
    ):
        self.model = model
        self.config = config
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.class_names = list(class_names or [])
        self.class_to_index = {name: index for index, name in enumerate(self.class_names)}
        self.checkpoint_callback = checkpoint_callback
        self.checkpoint_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="siglip-checkpoint")
        self.pending_checkpoint = None
        self.pending_checkpoint_path: Path | None = None

        if device is None:
            device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
        self.device = torch.device(device)
        self.amp_device = amp_device or self.device.type
        configured_amp = str(
            getattr(config, "amp_dtype", "float16" if getattr(config, "fp16", False) else "none")
        ).lower()
        if configured_amp not in {"none", "float16", "bfloat16"}:
            raise ValueError("amp_dtype must be one of: none, float16, bfloat16")
        self.amp_dtype = {
            "none": None,
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
        }[configured_amp]
        self.use_amp = self.amp_dtype is not None and self.device.type == "cuda"
        self.use_grad_scaler = self.use_amp and self.amp_dtype == torch.float16

        if self.device.type == "cuda":
            torch.set_float32_matmul_precision("high")
            torch.backends.cudnn.benchmark = True

        self.model.to(self.device)
        self.gpu_augment = None
        if self.device.type == "cuda" and bool(getattr(config, "gpu_augment", True)):
            self.gpu_augment = GPUTrainAugment(int(config.image_size)).to(self.device)
            self.gpu_augment.train()
        if self.device.type == "cuda":
            # Patch embedding is the model's only Conv2d; channels_last is
            # beneficial there while Transformer token tensors remain [B,N,C].
            self.model.to(memory_format=torch.channels_last)
        self.class_input_ids = class_input_ids.to(self.device) if class_input_ids is not None else None
        self.class_attention_mask = class_attention_mask.to(self.device) if class_attention_mask is not None else None
        self.class_loss_weight = float(getattr(config, "class_loss_weight", 0.0))
        if bool(getattr(config, "deduplicate_class_prompt_text", False)) and float(
            getattr(config, "attention_dropout", 0.0)
        ) != 0.0:
            raise ValueError(
                "Unique class-prompt encoding is mathematically equivalent only with zero text attention dropout"
            )
        if self.class_loss_weight > 0:
            if not self.class_names or self.class_input_ids is None or self.class_attention_mask is None:
                raise ValueError("class_loss_weight > 0 requires class names and tokenized class prompts")
            if self.class_input_ids.shape[0] != len(self.class_names):
                raise ValueError("Class prompt token count does not match class_names")

        self.optimizer_beta1 = 0.9
        self.optimizer_beta2 = 0.95
        self.optimizer_weight_decay = float(getattr(config, "weight_decay", 0.05))
        self.optimizer = build_adamw_optimizer(self.model, config, self.device)
        warmup_steps = int(float(config.warmup_ratio) * int(config.max_steps))
        self.scheduler = get_cosine_schedule_with_warmup(self.optimizer, warmup_steps, int(config.max_steps))
        self.scaler = GradScaler("cuda", enabled=self.use_grad_scaler)

        self.siglip_loss = SigLipLoss()
        self.class_loss = nn.CrossEntropyLoss()
        self.local_global_loss = LocalGlobalLoss()
        self.masked_loss = MaskedPatchLoss()

        self.ema_source = None
        self.ema = None
        if int(getattr(config, "phase", 1)) >= 2:
            # EMA covers the complete image representation path, not just the ViT.
            self.ema_source = nn.ModuleDict({
                "vision": self.model.vision,
                "image_map": self.model.image_map,
                "image_proj": self.model.image_proj,
            })
            self.ema = EMAModel(self.ema_source, decay=float(config.ema_decay))

        self.step = 0
        self.skipped_optimizer_steps = 0
        self.samples_seen = 0
        self.microbatches_seen = 0
        self.best_val_loss = float("inf")
        self.best_val_accuracy = -1.0
        self.validation_bad_steps = 0
        self.validation_count = 0
        self._last_validation_artifacts = None
        self.validation_visualization_every = max(1, int(getattr(config, "validation_visualization_every", 5)))
        self.wall_clock_limit_reached = False
        self.early_stopping_enabled = bool(getattr(config, "early_stopping", False))
        self.early_stopping_patience = int(getattr(config, "early_stopping_patience", 8))
        self.early_stopping_min_delta = float(getattr(config, "early_stopping_min_delta", 1e-4))
        self.metrics_dir = Path(config.output_dir)
        self.metrics_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_path = self.metrics_dir / "metrics.jsonl"
        self.best_path = self.metrics_dir / "best.pt"  # validation-selected path for profiles that use validation
        self.final_weights_path = self.metrics_dir / "final.pt"  # weights-only terminal state for train/test-only runs
        self.training_start_time = time.perf_counter()
        self.train_elapsed_seconds = 0.0

        self.wandb_enabled = bool(getattr(config, "wandb_enabled", False))
        self.wandb_run = None
        if self.wandb_enabled:
            try:
                import wandb
            except ImportError as exc:
                raise ImportError("W&B is enabled; install the pinned wandb dependency or disable W&B") from exc

            wandb_project = (
                getattr(config, "wandb_project", None)
                or os.environ.get("WANDB_PROJECT")
                or "siglip-mini-imagenet"
            )
            wandb_entity = getattr(config, "wandb_entity", None) or os.environ.get("WANDB_ENTITY") or None
            wandb_name = getattr(config, "wandb_run_name", None)
            wandb_group = getattr(config, "wandb_group", None)
            wandb_run_id, reused_wandb_run = resolve_wandb_run_id(
                self.metrics_dir,
                resume_existing=resume_checkpoint is not None,
                project=wandb_project,
                entity=wandb_entity,
                name=wandb_name,
                group=wandb_group,
                phase=int(getattr(config, "phase", 1)),
            )
            # On Modal this also commits wandb_run.json to the persistent Volume
            # before a later container restart can occur.
            if self.checkpoint_callback is not None:
                self.checkpoint_callback()

            self.wandb_run = wandb.init(
                project=wandb_project,
                entity=wandb_entity,
                name=wandb_name,
                group=wandb_group,
                job_type=f"phase{int(getattr(config, 'phase', 1))}",
                id=wandb_run_id,
                resume="allow",
                mode="online",
                settings=wandb.Settings(init_timeout=120),
                config=self._wandb_config(),
            )
            if self.wandb_run is None:
                raise RuntimeError("wandb.init returned no run while online logging was requested")
            print(
                f"W&B online logging enabled | project={wandb_project} | "
                f"run={wandb_name or wandb_run_id} | "
                f"run_id={'resumed' if reused_wandb_run else 'created'}"
            )
            print(f"W&B dashboard URL: {self.wandb_run.url}")
            self.wandb_run.define_metric("step")
            self.wandb_run.define_metric("train/*", step_metric="step")
            self.wandb_run.define_metric("loss/*", step_metric="step")
            if self.val_loader is not None:
                self.wandb_run.define_metric("val/*", step_metric="step")
            self.wandb_run.define_metric("system/*", step_metric="step")
            # Create a visible dashboard entry immediately, not only after the
            # first scheduled training log interval.
            self.wandb_run.log({"step": int(self.step), "system/run_started": 1})

        if resume_checkpoint is not None:
            self.step, best_loss, best_accuracy = load_checkpoint(
                resume_checkpoint,
                self.model,
                optimizer=self.optimizer,
                scheduler=self.scheduler,
                ema=self.ema,
                scaler=self.scaler,
                device=self.device,
            )
            if best_loss is not None:
                self.best_val_loss = float(best_loss)
            if best_accuracy is not None:
                self.best_val_accuracy = float(best_accuracy)
            print(f"Resumed full training state from step {self.step:,}: {resume_checkpoint}")

            # The ImageNet-100 release checkpoints only at complete five-epoch
            # boundaries. Restore the deterministic class-aware sampler epoch
            # from the optimizer step so a resumed run continues with the next
            # epoch's shuffle instead of replaying the seed-42 first epoch.
            if bool(getattr(config, "resume_sampler_epoch_from_step", False)):
                sampler = getattr(self.train_loader, "batch_sampler", None)
                set_epoch = getattr(sampler, "set_epoch", None)
                if not callable(set_epoch):
                    raise RuntimeError(
                        "This run requires an epoch-aware batch sampler to resume safely, "
                        "but train_loader.batch_sampler.set_epoch is unavailable."
                    )
                steps_per_epoch = len(sampler)
                if steps_per_epoch < 1 or self.step % steps_per_epoch != 0:
                    raise RuntimeError(
                        f"Checkpoint step {self.step:,} is not aligned to a complete epoch "
                        f"({steps_per_epoch:,} steps/epoch). Refusing to resume with an "
                        "ambiguous sample-order position."
                    )
                restored_epoch = self.step // steps_per_epoch
                set_epoch(restored_epoch)
                print(
                    f"Restored class-aware sampler epoch {restored_epoch:,} "
                    f"({steps_per_epoch:,} steps/epoch)."
                )

        self.forward_model = self.model
        self.compile_model = bool(getattr(config, "compile_model", False))
        if self.compile_model:
            if not hasattr(torch, "compile"):
                raise RuntimeError("--compile-model requires a PyTorch build with torch.compile")
            if self.device.type != "cuda":
                raise RuntimeError("--compile-model is supported only for CUDA training in this project")
            print("Enabling torch.compile(mode='reduce-overhead'); the first iterations include compile warm-up.")
            self.forward_model = torch.compile(self.model, mode="reduce-overhead", fullgraph=False)

        self.metric_logger = AsyncMetricLogger(self.metrics_path, self.wandb_run, self.device)

        print(
            f"Trainer ready | device={self.device} | amp={self.use_amp} | "
            f"physical_batch={config.per_device_batch_size} | "
            f"gradient_accumulation={config.gradient_accumulation_steps} | "
            f"trainable_params={sum(p.numel() for p in self.model.parameters() if p.requires_grad):,}"
        )

    def _wandb_config(self):
        fields = (
            "variant", "phase", "image_size", "patch_size", "hidden_size", "num_layers",
            "num_heads", "max_length", "vocab_size", "projection_size", "per_device_batch_size",
            "gradient_accumulation_steps", "learning_rate", "weight_decay", "max_steps",
            "warmup_ratio", "gradient_clip_norm", "class_loss_weight", "ema_decay",
            "local_global_weight", "masked_patch_weight", "mask_ratio", "seed",
            "amp_dtype", "gradient_checkpointing", "compile_model", "profile_steps",
            "num_workers", "eval_num_workers", "log_every", "eval_every", "save_every",
            "validate_during_training", "validate_at_end", "epochs", "augmentation_profile",
            "gpu_augment", "gpu_augmentation_profile", "deduplicate_class_prompt_text",
            "loader_prefetch_factor", "loader_in_order",
            "max_training_seconds", "validation_visualization_every",
        )
        return {key: getattr(self.config, key) for key in fields if hasattr(self.config, key)}

    @staticmethod
    def _validate_batch(batch, require_distinct_classes: bool = True) -> int:
        required = {"pixel_values", "input_ids", "attention_mask", "labels"}
        missing = required.difference(batch)
        if missing:
            raise RuntimeError(f"Batch missing fields: {sorted(missing)}")
        pixel_values, input_ids, attention_mask, labels = (
            batch["pixel_values"], batch["input_ids"], batch["attention_mask"], batch["labels"]
        )
        if not all(torch.is_tensor(value) for value in (pixel_values, input_ids, attention_mask)):
            raise TypeError("pixel_values, input_ids and attention_mask must be tensors")
        if pixel_values.ndim != 4 or pixel_values.shape[1] != 3 or input_ids.ndim != 2 or attention_mask.shape != input_ids.shape:
            raise ValueError("Expected pixel_values [B,3,H,W] and input_ids/attention_mask [B,L]")
        batch_size = int(pixel_values.shape[0])
        label_count = labels.numel() if torch.is_tensor(labels) else len(labels)
        if batch_size < 1 or input_ids.shape[0] != batch_size or label_count != batch_size:
            raise ValueError("Image, text, attention-mask and label batch sizes must match and be non-empty")
        if torch.is_tensor(labels):
            if labels.ndim != 1 or labels.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
                raise TypeError("Tensor labels must be a one-dimensional integer tensor")
            # The class-aware batch sampler verifies diversity while labels are
            # still on CPU. Never call unique()/bool() on CUDA in this hot path.
            if require_distinct_classes and labels.device.type == "cpu" and labels.unique().numel() < 2:
                raise ValueError("Training batch contains no different-class negatives; use class-aware batches")
        else:
            if not all(isinstance(label, str) and label.strip() for label in labels):
                raise ValueError("Every batch label must be a non-empty string")
            if require_distinct_classes and len(set(labels)) < 2:
                raise ValueError("Training batch contains no different-class negatives; use class-aware batches")
        if require_distinct_classes and batch_size < 2:
            raise ValueError("Physical training batch size must be >=2; accumulation does not create negatives")
        return batch_size

    def _autocast(self):
        return (
            autocast(device_type="cuda", dtype=self.amp_dtype, enabled=True)
            if self.use_amp else nullcontext()
        )

    def _class_targets(self, labels) -> torch.Tensor:
        if torch.is_tensor(labels):
            return labels.to(device=self.device, dtype=torch.long, non_blocking=True)
        unknown = sorted(set(labels).difference(self.class_to_index))
        if unknown:
            raise ValueError(f"Batch labels absent from class prompt list: {unknown[:5]}")
        return torch.tensor([self.class_to_index[label] for label in labels], dtype=torch.long, device=self.device)

    def _class_embeddings(self):
        return self.model.encode_text(self.class_input_ids, self.class_attention_mask)

    def _log_metrics(self, metrics: dict, step: int | None = None):
        payload = {"step": int(self.step if step is None else step), **metrics}
        with self.metrics_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
        if self.wandb_run is not None:
            wandb_payload = flatten_wandb_metrics(payload)
            if wandb_payload:
                self.wandb_run.log(wandb_payload)

    def _poll_async_checkpoint(self, wait: bool = False):
        future = self.pending_checkpoint
        if future is None:
            return False
        if not wait and not future.done():
            return False
        # The writer thread only serializes an immutable cloned snapshot. The
        # training loop does not wait unless the preceding snapshot has not
        # finished by the next durability boundary or training is ending.
        future.result()
        if self.pending_checkpoint_path is not None:
            print(f"Asynchronous checkpoint committed: {self.pending_checkpoint_path}")
        self.pending_checkpoint = None
        self.pending_checkpoint_path = None
        return True

    def _save_regular_checkpoint(self):
        # If the previous snapshot is still being serialized, only wait at this
        # infrequent checkpoint boundary (normally the previous write has long
        # since completed). The optimizer loop itself performs no serialization.
        self._poll_async_checkpoint(wait=True)
        path = self.metrics_dir / f"checkpoint-{self.step}.pt"
        state = make_checkpoint_snapshot(
            self.model, self.optimizer, self.scheduler, self.step, self.config,
            self.ema, scaler=self.scaler,
            best_val_loss=None if math.isinf(self.best_val_loss) else self.best_val_loss,
            best_val_accuracy=None if self.best_val_accuracy < 0 else self.best_val_accuracy,
        )
        ready_event = None
        if self.device.type == "cuda":
            ready_event = torch.cuda.Event()
            ready_event.record(torch.cuda.current_stream(self.device))
        self.pending_checkpoint_path = path
        self.pending_checkpoint = self.checkpoint_executor.submit(
            save_checkpoint_snapshot, path, state, ready_event,
            self._prune_old_checkpoints, self.checkpoint_callback
        )
        print(f"Queued asynchronous resumable checkpoint snapshot and volume commit: {path}")

    def _save_best_checkpoint(self, val_loss: float, val_accuracy: float | None = None):
        self.best_val_loss = float(val_loss)
        if val_accuracy is not None:
            self.best_val_accuracy = float(val_accuracy)
        # `best.pt` is for model selection and inference, not optimizer resume.
        # The EMA teacher is kept only in full resume checkpoints.
        save_weights_checkpoint(
            self.best_path, self.model, self.config, self.step, self.best_val_loss,
            best_val_accuracy=self.best_val_accuracy if self.best_val_accuracy >= 0 else None,
        )
        # Do not commit the entire Modal Volume for every best-model update.
        # The next scheduled full-resume checkpoint commits this file together
        # with optimizer state; the final Volume commit persists the final best.
        # This avoids repeated hundreds-of-MiB Volume commits at every validation.
        if self.wandb_run is not None:
            self.wandb_run.summary["best_val_top1"] = self.best_val_accuracy
            self.wandb_run.summary["best_val_loss"] = self.best_val_loss
            self.wandb_run.summary["best_checkpoint_step"] = int(self.step)
        print(
            f"New best model: val/top1={self.best_val_accuracy:.4%}; "
            f"val/loss={self.best_val_loss:.6f}; weights-only file={self.best_path}"
        )

    def _prune_old_checkpoints(self):
        keep = max(1, int(getattr(self.config, "keep_last_checkpoints", 2)))
        paths = []
        for path in self.metrics_dir.glob("checkpoint-*.pt"):
            try:
                paths.append((int(path.stem.split("-")[-1]), path))
            except ValueError:
                continue
        for _, old_path in sorted(paths, reverse=True)[keep:]:
            old_path.unlink(missing_ok=True)

    def _create_mask(self, batch_size: int, num_patches: int, mask_ratio: float):
        if not 0.0 <= mask_ratio < 1.0:
            raise ValueError("mask_ratio must be in [0,1)")
        num_mask = max(1, int(num_patches * mask_ratio)) if mask_ratio > 0 else 0
        mask = torch.zeros(batch_size, num_patches, device=self.device)
        if num_mask:
            noise = torch.rand(batch_size, num_patches, device=self.device)
            mask.scatter_(1, noise.argsort(dim=1)[:, :num_mask], 1.0)
        return mask

    def _get_local_views(self, pixel_values: torch.Tensor, num_views: int):
        """Create true half-resolution crops with one batched grid_sample per view.

        VisionTransformer interpolates positional embeddings for this smaller
        grid. This keeps local/global consistency training while cutting the
        local-view token count to one quarter of a full-resolution view.
        """
        batch_size, channels, height, width = pixel_values.shape
        crop_h = max(1, (height // 2 // self.model.vision.patch_size) * self.model.vision.patch_size)
        crop_w = max(1, (width // 2 // self.model.vision.patch_size) * self.model.vision.patch_size)
        scale_y = crop_h / height
        scale_x = crop_w / width
        output_size = (batch_size, channels, crop_h, crop_w)
        translation_x = 1.0 - scale_x
        translation_y = 1.0 - scale_y
        views = []
        for _ in range(num_views):
            theta = torch.zeros(batch_size, 2, 3, device=pixel_values.device, dtype=torch.float32)
            theta[:, 0, 0] = scale_x
            theta[:, 1, 1] = scale_y
            theta[:, 0, 2] = (torch.rand(batch_size, device=pixel_values.device) * 2.0 - 1.0) * translation_x
            theta[:, 1, 2] = (torch.rand(batch_size, device=pixel_values.device) * 2.0 - 1.0) * translation_y
            grid = F.affine_grid(theta, output_size, align_corners=False)
            view = F.grid_sample(
                pixel_values,
                grid,
                mode="bilinear",
                padding_mode="border",
                align_corners=False,
            )
            views.append(view)
        return views

    def train_step(self, batch):
        batch_size = self._validate_batch(batch)
        pixel_values = batch["pixel_values"].to(self.device, non_blocking=True)
        if pixel_values.dtype == torch.uint8 and self.gpu_augment is not None:
            image_sizes = batch.get("image_sizes")
            pixel_values = self.gpu_augment(pixel_values, image_sizes=image_sizes)
        elif pixel_values.dtype == torch.uint8:
            raise RuntimeError(
                "The DataLoader returned raw uint8 images but GPU augmentation is disabled. "
                "Enable gpu_augment or configure a CPU tensor transform."
            )
        if self.device.type == "cuda":
            pixel_values = pixel_values.contiguous(memory_format=torch.channels_last)
        labels = batch["labels"]
        deduplicate_text = bool(getattr(self.config, "deduplicate_class_prompt_text", False))
        if not deduplicate_text:
            input_ids = batch["input_ids"].to(self.device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(self.device, non_blocking=True)
        else:
            input_ids = attention_mask = None
        class_targets = self._class_targets(labels) if self.class_to_index or torch.is_tensor(labels) else None
        # Training mode is set once before the optimizer loop. Recursively
        # calling Module.train() for every microbatch only adds Python overhead.
        extra_ids = self.class_input_ids if self.class_loss_weight > 0 else None
        extra_mask = self.class_attention_mask if self.class_loss_weight > 0 else None
        with self._autocast():
            if bool(getattr(self.config, "deduplicate_class_prompt_text", False)):
                if self.class_input_ids is None or self.class_attention_mask is None or class_targets is None:
                    raise RuntimeError(
                        "deduplicate_class_prompt_text requires cached class prompts and integer class targets"
                    )
                # ImageNet-100 sample captions are exactly the matching class
                # prompts. Encode 100 unique strings, not B repeated captions
                # plus those same 100 prompts (B=256 in the production profile).
                # The gathered embeddings retain the original BxB SigLIP logits.
                outputs = self.model.forward_class_prompts(
                    pixel_values=pixel_values,
                    class_input_ids=self.class_input_ids,
                    class_attention_mask=self.class_attention_mask,
                    sample_class_indices=class_targets,
                )
            else:
                outputs = self.forward_model(
                    pixel_values=pixel_values,
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    return_tokens=int(self.config.phase) >= 2,
                    extra_text_input_ids=extra_ids,
                    extra_text_attention_mask=extra_mask,
                )
            loss_siglip = self.siglip_loss(
                outputs["logits"], class_targets if class_targets is not None else labels
            )
            total_loss = loss_siglip
            # Keep detached scalar tensors on device until the optimizer/logging
            # boundary. float(tensor) here would synchronize CUDA on every
            # microbatch and leave the GPU idle while Python waits.
            loss_dict = {"loss/siglip": loss_siglip.detach()}

            if self.class_loss_weight > 0:
                class_embeddings = outputs["class_embeds"]
                scale = self.model.logit_scale.float().clamp(max=math.log(100.0)).exp()
                class_logits = scale * (outputs["image_embeds"].float() @ class_embeddings.float().T) + self.model.logit_bias.float()
                if class_targets is None:
                    class_targets = self._class_targets(labels)
                loss_class = self.class_loss(class_logits, class_targets)
                total_loss = total_loss + self.class_loss_weight * loss_class
                loss_dict["loss/class"] = loss_class.detach()

            if int(self.config.phase) >= 2 and self.ema is not None:
                num_patches = self.model.vision.get_num_patches()
                mask = self._create_mask(batch_size, num_patches, float(self.config.mask_ratio))
                with torch.no_grad():
                    teacher_tokens = self.ema.teacher["vision"](pixel_values)
                    teacher_pooled = self.ema.teacher["image_map"](teacher_tokens)
                    teacher_global = F.normalize(self.ema.teacher["image_proj"](teacher_pooled), dim=-1)
                student_tokens = self.model.get_vision_tokens(pixel_values, mask=mask)
                student_masked = self.model.masked_proj(student_tokens)
                loss_masked = self.masked_loss(student_masked, teacher_tokens, mask)
                total_loss = total_loss + float(self.config.masked_patch_weight) * loss_masked
                loss_dict["loss/masked"] = loss_masked.detach()

                local_views = self._get_local_views(pixel_values, int(self.config.student_local_views))
                local_batch = torch.cat(local_views, dim=0)
                if self.device.type == "cuda":
                    local_batch = local_batch.contiguous(memory_format=torch.channels_last)
                local_batch_embeddings = self.model.local_proj(self.model.encode_image(local_batch))
                local_embeddings = local_batch_embeddings.reshape(
                    len(local_views), batch_size, -1
                ).transpose(0, 1).contiguous()
                loss_local_global = self.local_global_loss(local_embeddings, teacher_global)
                total_loss = total_loss + float(self.config.local_global_weight) * loss_local_global
                loss_dict["loss/local_global"] = loss_local_global.detach()

            scaled_loss = total_loss / int(self.config.gradient_accumulation_steps)

        self.scaler.scale(scaled_loss).backward()
        self.samples_seen += batch_size
        self.microbatches_seen += 1
        loss_dict["loss/total"] = total_loss.detach()
        return total_loss.detach(), loss_dict

    def optimizer_step(self, accumulated_loss: float | torch.Tensor):
        if torch.is_tensor(accumulated_loss):
            # Keep the loss on-device. Converting it to float() on every update
            # synchronizes CUDA and stalls the host launch pipeline.
            loss_value = accumulated_loss.detach().float()
            if loss_value.device.type != "cuda" and not bool(torch.isfinite(loss_value)):
                raise FloatingPointError("Non-finite accumulated training loss")
        else:
            loss_value = float(accumulated_loss)
            if not math.isfinite(loss_value):
                raise FloatingPointError(f"Non-finite accumulated training loss: {loss_value}")

        self.scaler.unscale_(self.optimizer)
        max_grad_norm = float(self.config.gradient_clip_norm)
        grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_grad_norm)
        clip_scale = (max_grad_norm / (grad_norm.detach() + 1e-6)).clamp(max=1.0)
        grad_norm_after_clip = grad_norm.detach() * clip_scale
        old_scale = self.scaler.get_scale()
        self.scaler.step(self.optimizer)
        self.scaler.update()
        new_scale = self.scaler.get_scale()
        skipped = bool(self.use_grad_scaler and new_scale < old_scale)
        if skipped:
            self.skipped_optimizer_steps += 1
        else:
            self.scheduler.step()
            if self.ema is not None:
                self.ema.update(self.ema_source)
            self.step += 1
        self.optimizer.zero_grad(set_to_none=True)
        elapsed = max(self.train_elapsed_seconds, 1e-8)
        metrics = {
            "train/loss": loss_value,
            "train/lr": float(self.optimizer.param_groups[0]["lr"]),
            "train/grad_norm": grad_norm.detach(),
            "train/grad_norm_after_clip": grad_norm_after_clip,
            "train/amp_scale": float(new_scale),
            "train/optimizer_step_skipped": int(skipped),
            "train/skipped_optimizer_steps": self.skipped_optimizer_steps,
            "train/samples_seen": self.samples_seen,
            "train/microbatches_seen": self.microbatches_seen,
            "train/samples_per_second": self.samples_seen / elapsed,
            "train/physical_batch_size": int(self.config.per_device_batch_size),
            "train/gradient_accumulation": int(self.config.gradient_accumulation_steps),
        }
        if self.device.type == "cuda":
            metrics.update({
                "system/gpu_memory_allocated_gb": torch.cuda.memory_allocated(self.device) / 1024**3,
                "system/gpu_memory_reserved_gb": torch.cuda.memory_reserved(self.device) / 1024**3,
                "system/gpu_memory_max_allocated_gb": torch.cuda.max_memory_allocated(self.device) / 1024**3,
            })
        return metrics

    @torch.no_grad()
    def validate(self):
        if self.val_loader is None:
            return {}
        was_training = self.model.training
        self.model.eval()
        class_embeddings = self._class_embeddings() if self.class_names else None
        num_classes = len(self.class_names)
        scalar_totals = torch.zeros(7, dtype=torch.float64, device=self.device)
        per_class_correct = torch.zeros(num_classes, dtype=torch.long, device=self.device)
        per_class_total = torch.zeros(num_classes, dtype=torch.long, device=self.device)
        prediction_chunks = []
        target_chunks = []
        qualitative_examples = []
        batches = 0

        try:
            for batch in self.val_loader:
                batch_size = self._validate_batch(batch, require_distinct_classes=False)
                pixels = batch["pixel_values"].to(self.device, non_blocking=True)
                if self.device.type == "cuda":
                    pixels = pixels.contiguous(memory_format=torch.channels_last)
                ids = batch["input_ids"].to(self.device, non_blocking=True)
                mask = batch["attention_mask"].to(self.device, non_blocking=True)
                raw_labels = batch["labels"]
                if torch.is_tensor(raw_labels):
                    targets = raw_labels.to(device=self.device, dtype=torch.long, non_blocking=True)
                    loss_labels = targets
                else:
                    labels = list(raw_labels)
                    targets = self._class_targets(labels) if self.class_names else None
                    loss_labels = targets if targets is not None else labels
                with self._autocast():
                    outputs = self.forward_model(pixels, ids, mask)
                    batch_loss = (
                        self.siglip_loss(outputs["logits"], loss_labels)
                        if batch_size >= 2 else None
                    )
                    if class_embeddings is not None:
                        scale = self.model.logit_scale.float().clamp(max=math.log(100.0)).exp()
                        scores = scale * (outputs["image_embeds"].float() @ class_embeddings.float().T) + self.model.logit_bias.float()
                    else:
                        scores = None
                if batch_loss is not None:
                    scalar_totals[0] += batch_loss.double() * batch_size
                    scalar_totals[1] += batch_size
                scalar_totals[2] += batch_size
                batches += 1
                if scores is not None and targets is not None:
                    topk = scores.topk(min(5, num_classes), dim=-1).indices
                    predicted = topk[:, 0]
                    scalar_totals[3] += (predicted == targets).sum()
                    scalar_totals[4] += (topk == targets[:, None]).any(dim=1).sum()
                    true_scores = scores.gather(1, targets[:, None])
                    negative_mask = torch.ones_like(scores, dtype=torch.bool)
                    negative_mask.scatter_(1, targets[:, None], False)
                    scalar_totals[5] += ((true_scores > scores) & negative_mask).sum()
                    scalar_totals[6] += negative_mask.sum()
                    per_class_total.index_add_(0, targets, torch.ones_like(targets, dtype=torch.long))
                    per_class_correct.index_add_(0, targets, (predicted == targets).long())
                    prediction_chunks.append(predicted.detach())
                    target_chunks.append(targets.detach())
                    if len(qualitative_examples) < 12:
                        needed = 12 - len(qualitative_examples)
                        take = min(needed, batch_size)
                        # Keep a small, CPU-side sample only for W&B visualization.
                        example_pixels = pixels[:take].detach().float().cpu()
                        example_targets = targets[:take].detach().cpu().tolist()
                        example_predictions = predicted[:take].detach().cpu().tolist()
                        for image, truth, guess in zip(example_pixels, example_targets, example_predictions):
                            qualitative_examples.append((image, int(truth), int(guess)))

            # One explicit synchronization after the complete validation set.
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            values = scalar_totals.cpu().tolist()
            loss_examples = int(values[1])
            examples = max(int(values[2]), 1)
            result = {
                "val/loss": values[0] / max(loss_examples, 1),
                "val/loss_examples": loss_examples,
                "val/examples": int(values[2]),
                "val/batches": batches,
            }
            if num_classes:
                class_correct = per_class_correct.cpu().tolist()
                class_total = per_class_total.cpu().tolist()
                result.update({
                    "val/top1": values[3] / examples,
                    "val/top5": values[4] / examples,
                    "val/pair": values[5] / max(values[6], 1),
                    "val/pair_comparisons": int(values[6]),
                    "val/per_class_accuracy": {
                        name: (class_correct[i] / class_total[i] if class_total[i] else None)
                        for i, name in enumerate(self.class_names)
                    },
                })
                if prediction_chunks and target_chunks:
                    self._last_validation_artifacts = {
                        "predictions": torch.cat(prediction_chunks).cpu().tolist(),
                        "targets": torch.cat(target_chunks).cpu().tolist(),
                        "examples": qualitative_examples,
                    }
            return result
        finally:
            self.model.train(was_training)

    def _log_validation_visualizations(self, step: int | None = None):
        """Log confusion matrix and a compact image table to W&B periodically."""
        if self.wandb_run is None or not self._last_validation_artifacts or not self.class_names:
            return
        self.validation_count += 1
        should_log = (
            self.validation_count == 1
            or self.validation_count % self.validation_visualization_every == 0
        )
        if not should_log:
            return
        try:
            import numpy as np
            import wandb

            artifacts = self._last_validation_artifacts
            payload = {}
            payload["val/confusion_matrix"] = wandb.plot.confusion_matrix(
                y_true=artifacts["targets"],
                preds=artifacts["predictions"],
                class_names=self.class_names,
            )
            table = wandb.Table(columns=["image", "ground_truth", "prediction", "correct"])
            for image, truth, guess in artifacts["examples"]:
                pixels = ((image * 0.5 + 0.5).clamp(0, 1).permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
                table.add_data(
                    wandb.Image(pixels, caption=f"Ground truth: {self.class_names[truth]} | Prediction: {self.class_names[guess]}"),
                    self.class_names[truth],
                    self.class_names[guess],
                    bool(truth == guess),
                )
            payload["val/qualitative_examples"] = table
            self.wandb_run.log(payload, step=int(self.step if step is None else step))
        except Exception as exc:
            # Visualization upload must not destroy an otherwise valid training run.
            print(f"Warning: W&B validation visualization could not be uploaded: {exc}")


    def _is_better_checkpoint(self, validation: dict) -> bool:
        val_loss = validation.get("val/loss")
        val_accuracy = validation.get("val/top1")
        if val_accuracy is not None:
            accuracy = float(val_accuracy)
            if accuracy > self.best_val_accuracy + 1e-12:
                return True
            # Use validation SigLIP loss as a deterministic tie-breaker.
            if abs(accuracy - self.best_val_accuracy) <= 1e-12 and val_loss is not None:
                return float(val_loss) < self.best_val_loss - self.early_stopping_min_delta
            return False
        return val_loss is not None and float(val_loss) < self.best_val_loss - self.early_stopping_min_delta

    def _restore_best_model(self):
        if not self.best_path.is_file():
            print("No best weights checkpoint exists; keeping current weights")
            return False
        state = load_weights_checkpoint(self.best_path, self.model, ema=self.ema, device=self.device)
        print(
            f"Restored model-selection checkpoint from step {state.get('step')} "
            f"(val/top1={state.get('best_val_accuracy')}, val/loss={state.get('best_val_loss')})"
        )
        return True

    def train(self):
        if len(self.train_loader) == 0:
            raise RuntimeError("Training DataLoader has no complete physical batches")
        if self.step >= int(self.config.max_steps):
            print("Requested max_steps is already reached; no updates were performed")

        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        accumulation = 0
        accumulated_metrics: dict[str, torch.Tensor] = {}
        use_cuda_prefetch = (
            self.device.type == "cuda" and bool(getattr(self.config, "cuda_prefetch", True))
        )
        if use_cuda_prefetch:
            device_keys = ("pixel_values", "image_sizes", "labels") if bool(
                getattr(self.config, "deduplicate_class_prompt_text", False)
            ) else None
            prefetcher = CUDAPrefetcher(self.train_loader, self.device, device_keys=device_keys)
            iterator = None
        else:
            prefetcher = None
            iterator = iter(self.train_loader)

        log_window_started = time.perf_counter()
        log_window_data_wait = 0.0
        log_window_updates = 0
        last_log_samples = self.samples_seen
        stopped_early = False
        last_validation_step: int | None = None
        log_every = max(1, int(getattr(self.config, "log_every", 100)))
        save_every = max(0, int(getattr(self.config, "save_every", 0)))
        eval_every = max(0, int(getattr(self.config, "eval_every", 0)))
        run_validation = bool(getattr(self.config, "validate_during_training", False)) and eval_every > 0
        validate_at_end = bool(getattr(self.config, "validate_at_end", False))
        profile_steps = max(0, int(getattr(self.config, "profile_steps", 0)))

        # Profiler instrumentation is explicitly opt-in; it is never active in
        # the normal long-running training profile.
        profiler = None
        profile_completed = 0
        if profile_steps > 0:
            if profile_steps < 3:
                raise ValueError("profile_steps must be 0 (disabled) or at least 3 optimizer steps")
            activities = [torch.profiler.ProfilerActivity.CPU]
            if self.device.type == "cuda":
                activities.append(torch.profiler.ProfilerActivity.CUDA)
            profile_dir = self.metrics_dir / "profiler"
            profile_dir.mkdir(parents=True, exist_ok=True)
            active_steps = max(1, profile_steps - 2)
            profiler = torch.profiler.profile(
                activities=activities,
                schedule=torch.profiler.schedule(wait=1, warmup=1, active=active_steps, repeat=0),
                record_shapes=True,
                profile_memory=True,
                on_trace_ready=torch.profiler.tensorboard_trace_handler(str(profile_dir)),
            )
            profiler.__enter__()
            print(f"Optional profiler active for {profile_steps} optimizer steps")

        print(
            f"Training Phase {self.config.phase}: step {self.step} -> {self.config.max_steps}; "
            f"physical batch={self.config.per_device_batch_size}, "
            f"accumulation={self.config.gradient_accumulation_steps}, "
            f"cuda_prefetch={use_cuda_prefetch}, in_loop_evaluation={run_validation}."
        )

        gpu_window_start = None
        if self.device.type == "cuda":
            gpu_window_start = torch.cuda.Event(enable_timing=True)
            gpu_window_start.record(torch.cuda.current_stream(self.device))

        try:
            while self.step < int(self.config.max_steps):
                data_wait_started = time.perf_counter()
                if prefetcher is not None:
                    final_microbatch = (
                        accumulation + 1 >= int(self.config.gradient_accumulation_steps)
                        and self.step + 1 >= int(self.config.max_steps)
                    )
                    batch = prefetcher.next(prefetch_next=not final_microbatch)
                else:
                    try:
                        batch = next(iterator)
                    except StopIteration:
                        iterator = iter(self.train_loader)
                        try:
                            batch = next(iterator)
                        except StopIteration as exc:
                            raise RuntimeError("Training DataLoader is empty") from exc
                log_window_data_wait += time.perf_counter() - data_wait_started

                _, loss_values = self.train_step(batch)
                accumulation += 1
                for key, value in loss_values.items():
                    value = value.detach()
                    accumulated_metrics[key] = accumulated_metrics[key] + value if key in accumulated_metrics else value

                if accumulation < int(self.config.gradient_accumulation_steps):
                    continue

                divisor = int(self.config.gradient_accumulation_steps)
                averaged = {key: value / divisor for key, value in accumulated_metrics.items()}
                optimizer_metrics = self.optimizer_step(
                    averaged.get("loss/total", averaged.get("loss/siglip", 0.0))
                )
                log_window_updates += 1
                if profiler is not None:
                    profiler.step()
                    profile_completed += 1
                    if profile_completed >= profile_steps:
                        profiler.__exit__(None, None, None)
                        profiler = None
                        print(f"Profiler trace saved under {self.metrics_dir / 'profiler'}")
                accumulation = 0
                accumulated_metrics = {}

                if self.step == 0:
                    continue

                if self.step % log_every == 0:
                    now = time.perf_counter()
                    window_seconds = max(now - log_window_started, 1e-8)
                    window_samples = self.samples_seen - last_log_samples
                    self.train_elapsed_seconds = max(now - self.training_start_time, 1e-8)
                    window_samples_per_second = window_samples / window_seconds
                    average_samples_per_second = self.samples_seen / max(now - self.training_start_time, 1e-8)
                    remaining_samples = max(0, int(self.config.max_steps) - self.step) * int(
                        self.config.per_device_batch_size
                    ) * int(self.config.gradient_accumulation_steps)
                    projected_total_seconds = (
                        max(now - self.training_start_time, 0.0)
                        + remaining_samples / max(average_samples_per_second, 1e-8)
                    )
                    configured_budget = int(getattr(self.config, "max_training_seconds", 0))
                    metrics = {
                        **averaged,
                        **optimizer_metrics,
                        "train/samples_per_second": window_samples_per_second,
                        "train/average_samples_per_second": average_samples_per_second,
                        "train/projected_total_hours": projected_total_seconds / 3600.0,
                        "train/projected_within_time_budget": int(
                            configured_budget <= 0 or projected_total_seconds <= configured_budget
                        ),
                        "train/step_time_s": window_seconds / max(log_window_updates, 1),
                        "train/data_wait_s": log_window_data_wait,
                        "train/data_wait_fraction": min(1.0, log_window_data_wait / window_seconds),
                        "train/window_samples": window_samples,
                        "train/window_steps": log_window_updates,
                    }
                    gpu_events = None
                    if self.device.type == "cuda":
                        gpu_window_end = torch.cuda.Event(enable_timing=True)
                        gpu_window_end.record(torch.cuda.current_stream(self.device))
                        gpu_events = (gpu_window_start, gpu_window_end)
                    self.metric_logger.submit(metrics, step=self.step, gpu_events=gpu_events)
                    # Record the next window's start without synchronizing the
                    # training stream. Logging/copies/W&B execute in a worker.
                    if self.device.type == "cuda":
                        gpu_window_start = torch.cuda.Event(enable_timing=True)
                        gpu_window_start.record(torch.cuda.current_stream(self.device))
                    log_window_started = now
                    log_window_data_wait = 0.0
                    log_window_updates = 0
                    last_log_samples = self.samples_seen

                # Periodic validation selects best.pt during the training run;
                # final held-out test evaluation remains separate from selection.
                if run_validation and self.step % eval_every == 0:
                    validation_started = time.perf_counter()
                    validation = self.validate()
                    validation["val/duration_seconds"] = time.perf_counter() - validation_started
                    self._log_metrics(validation)
                    self._log_validation_visualizations(self.step)
                    last_validation_step = self.step
                    val_loss = validation.get("val/loss")
                    if val_loss is not None and self._is_better_checkpoint(validation):
                        self.validation_bad_steps = 0
                        self._save_best_checkpoint(val_loss, validation.get("val/top1"))
                    else:
                        self.validation_bad_steps += 1
                        if self.early_stopping_enabled and self.validation_bad_steps >= self.early_stopping_patience:
                            print("Early stopping: validation model-selection metric stopped improving")
                            stopped_early = True
                            break
                    log_window_started = time.perf_counter()
                    log_window_data_wait = 0.0
                    log_window_updates = 0
                    last_log_samples = self.samples_seen
                    if self.device.type == "cuda":
                        gpu_window_start = torch.cuda.Event(enable_timing=True)
                        gpu_window_start.record(torch.cuda.current_stream(self.device))

                if save_every > 0 and self.step % save_every == 0 and self.step < int(self.config.max_steps):
                    # Checkpointing is intentionally infrequent. It is the only
                    # planned in-run disk/Volume durability boundary; no periodic
                    # validation or profiler work interrupts the optimizer loop.
                    self._save_regular_checkpoint()

                wall_clock_limit = int(getattr(self.config, "max_training_seconds", 0))
                if wall_clock_limit > 0 and (time.perf_counter() - self.training_start_time) >= wall_clock_limit:
                    self.wall_clock_limit_reached = True
                    print(
                        f"Training wall-clock budget reached at step {self.step:,}; "
                        "stopping cleanly for final checkpoint/export/test."
                    )
                    break
        finally:
            if profiler is not None:
                profiler.__exit__(None, None, None)
                print(f"Profiler trace saved under {self.metrics_dir / 'profiler'}")
            if prefetcher is not None:
                prefetcher.close()

        if validate_at_end and self.val_loader is not None and last_validation_step != self.step:
            final_validation = self.validate()
            if final_validation:
                self._log_metrics(final_validation)
                self._log_validation_visualizations(self.step)
                final_val_loss = final_validation.get("val/loss")
                if final_val_loss is not None and self._is_better_checkpoint(final_validation):
                    self._save_best_checkpoint(final_val_loss, final_validation.get("val/top1"))

        # Always persist a final resumable state. With validation disabled,
        # final.pt is the terminal weights-only artifact; no checkpoint is
        # selected against the test set. With validation enabled, best.pt keeps
        # its validation-selected meaning for the other supported profiles.
        # Drain an earlier background checkpoint before queuing the final state.
        self._poll_async_checkpoint(wait=True)
        final_path = self.metrics_dir / "checkpoint-final.pt"
        final_snapshot = make_checkpoint_snapshot(
            self.model, self.optimizer, self.scheduler, self.step, self.config,
            self.ema, scaler=self.scaler,
            best_val_loss=None if math.isinf(self.best_val_loss) else self.best_val_loss,
            best_val_accuracy=None if self.best_val_accuracy < 0 else self.best_val_accuracy,
        )
        final_ready_event = None
        if self.device.type == "cuda":
            final_ready_event = torch.cuda.Event()
            final_ready_event.record(torch.cuda.current_stream(self.device))
        self.pending_checkpoint_path = final_path
        self.pending_checkpoint = self.checkpoint_executor.submit(
            save_checkpoint_snapshot, final_path, final_snapshot,
            final_ready_event, self._prune_old_checkpoints, self.checkpoint_callback,
        )
        self._poll_async_checkpoint(wait=True)
        print(f"Saved final resumable checkpoint: {final_path}")

        if run_validation:
            if not self.best_path.is_file():
                raise RuntimeError(
                    "Validation was enabled but no validation-selected best.pt was produced. "
                    "Check validation data and metrics before continuing."
                )
            self._restore_best_model()
            print(f"Restored validation-selected weights-only checkpoint: {self.best_path}")
        else:
            save_weights_checkpoint(
                self.final_weights_path, self.model, self.config, self.step,
                best_val_loss=None,
                ema=None,
                best_val_accuracy=None,
            )
            print(f"Saved final weights-only training checkpoint: {self.final_weights_path}")

        # Drain asynchronous metric/JSONL/W&B writes only after optimization has
        # stopped. No training step waits for dashboard/network/file logging.
        self.metric_logger.close()
        self.checkpoint_executor.shutdown(wait=True)
        if self.wandb_run is not None:
            self.wandb_run.summary["final_step"] = self.step
            self.wandb_run.summary["checkpoint_selection_policy"] = (
                "validation_top1_then_loss" if run_validation else "final_training_state_no_validation"
            )
            if run_validation:
                self.wandb_run.summary["best_val_loss"] = None if math.isinf(self.best_val_loss) else self.best_val_loss
                self.wandb_run.summary["best_val_top1"] = None if self.best_val_accuracy < 0 else self.best_val_accuracy
            self.wandb_run.summary["wall_clock_limit_reached"] = bool(self.wall_clock_limit_reached)
            self.wandb_run.summary["training_elapsed_seconds"] = max(0.0, time.perf_counter() - self.training_start_time)
            self.wandb_run.finish()
        return self.step

