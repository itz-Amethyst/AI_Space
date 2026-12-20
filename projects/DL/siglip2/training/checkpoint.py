from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any

import torch

CHECKPOINT_VERSION = 3


def _atomic_torch_save(state: dict[str, Any], path: str | Path) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    try:
        torch.save(state, temporary)
        os.replace(temporary, target)
    finally:
        if temporary.exists():
            try:
                temporary.unlink()
            except OSError:
                pass


def save_weights_checkpoint(
    path: str | Path,
    model,
    config,
    step: int,
    best_val_loss: float | None = None,
    ema=None,
    best_val_accuracy: float | None = None,
) -> None:
    """Save model-selection weights only; no optimizer/scheduler/GradScaler."""
    state = {
        "checkpoint_version": CHECKPOINT_VERSION,
        "artifact_type": "model_weights",
        "step": int(step),
        "model": {key: value.detach().cpu() for key, value in model.state_dict().items()},
        "config": (config.__dict__.copy() if hasattr(config, "__dict__") else config),
        "best_val_loss": None if best_val_loss is None else float(best_val_loss),
        "best_val_accuracy": None if best_val_accuracy is None else float(best_val_accuracy),
        "ema": ema.state_dict() if ema is not None else None,
    }
    _atomic_torch_save(state, path)


def load_weights_checkpoint(path: str | Path, model, ema=None, device="cpu") -> dict[str, Any]:
    checkpoint_path = Path(path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Weights checkpoint not found: {checkpoint_path}")
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if not isinstance(state, dict) or "model" not in state:
        raise RuntimeError(f"{checkpoint_path} is not a supported model-weights checkpoint")
    incompatible = model.load_state_dict(state["model"], strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(f"Checkpoint mismatch: {incompatible}")
    model.to(device)
    if ema is not None and state.get("ema") is not None:
        ema.load_state_dict(state["ema"])
    return state



def _clone_checkpoint_tree(value):
    """Clone tensor leaves so a background serializer sees an immutable snapshot.

    CUDA clones are enqueued on the current stream. Training operations queued
    afterward are ordered behind those clones, while the disk writer can run
    concurrently without observing parameters/optimizer moments being mutated.
    """
    if torch.is_tensor(value):
        return value.detach().clone()
    if isinstance(value, dict):
        return type(value)((key, _clone_checkpoint_tree(item)) for key, item in value.items())
    if isinstance(value, list):
        return [_clone_checkpoint_tree(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_clone_checkpoint_tree(item) for item in value)
    return value


def make_checkpoint_snapshot(
    model, optimizer, scheduler, step: int, config, ema=None, scaler=None,
    best_val_loss: float | None = None, best_val_accuracy: float | None = None,
) -> dict[str, Any]:
    """Create an immutable resume snapshot for asynchronous disk serialization."""
    config_value = config.__dict__.copy() if hasattr(config, "__dict__") else config
    return {
        "checkpoint_version": CHECKPOINT_VERSION,
        "artifact_type": "training_resume",
        "step": int(step),
        "model": _clone_checkpoint_tree(model.state_dict()),
        "optimizer": _clone_checkpoint_tree(optimizer.state_dict()) if optimizer is not None else None,
        "scheduler": _clone_checkpoint_tree(scheduler.state_dict()) if scheduler is not None else None,
        "scaler": _clone_checkpoint_tree(scaler.state_dict()) if scaler is not None else None,
        "config": _clone_checkpoint_tree(config_value),
        "best_val_loss": None if best_val_loss is None else float(best_val_loss),
        "best_val_accuracy": None if best_val_accuracy is None else float(best_val_accuracy),
        "rng_state": torch.get_rng_state().clone(),
        "cuda_rng_state": [state.clone() for state in torch.cuda.get_rng_state_all()] if torch.cuda.is_available() else None,
        "python_rng_state": random.getstate(),
        "ema": _clone_checkpoint_tree(ema.state_dict()) if ema is not None else None,
    }


def save_checkpoint_snapshot(
    path: str | Path,
    state: dict[str, Any],
    ready_event=None,
    before_commit_callback=None,
    commit_callback=None,
) -> None:
    """Serialize an immutable snapshot and optionally commit it in background.

    CUDA snapshot clones are enqueued on the training stream. The background
    writer waits for their event, not the training thread, before serialization.
    A Modal Volume commit can also be supplied so persistence never runs in the
    optimizer loop.
    """
    if ready_event is not None:
        ready_event.synchronize()
    _atomic_torch_save(state, path)
    if before_commit_callback is not None:
        before_commit_callback()
    if commit_callback is not None:
        commit_callback()

def save_checkpoint(
    path: str | Path,
    model,
    optimizer,
    scheduler,
    step: int,
    config,
    ema=None,
    scaler=None,
    best_val_loss: float | None = None,
    best_val_accuracy: float | None = None,
) -> None:
    """Save the complete resume state. This file is intentionally larger."""
    state: dict[str, Any] = {
        "checkpoint_version": CHECKPOINT_VERSION,
        "artifact_type": "training_resume",
        "step": int(step),
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "scaler": scaler.state_dict() if scaler is not None else None,
        "config": config.__dict__.copy() if hasattr(config, "__dict__") else config,
        "best_val_loss": None if best_val_loss is None else float(best_val_loss),
        "best_val_accuracy": None if best_val_accuracy is None else float(best_val_accuracy),
        "rng_state": torch.get_rng_state(),
        "cuda_rng_state": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "python_rng_state": random.getstate(),
        "ema": ema.state_dict() if ema is not None else None,
    }
    _atomic_torch_save(state, path)


def load_checkpoint(
    path: str | Path,
    model,
    optimizer=None,
    scheduler=None,
    ema=None,
    scaler=None,
    device="cpu",
):
    """Restore full training state; refuses to treat a weights-only file as resumable."""
    checkpoint_path = Path(path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if not isinstance(state, dict) or state.get("artifact_type") == "model_weights":
        raise RuntimeError(f"{checkpoint_path} is weights-only and cannot resume optimizer state")
    if "model" not in state:
        raise RuntimeError("Checkpoint does not contain a model state")

    model.load_state_dict(state["model"], strict=True)
    model.to(device)

    if optimizer is not None:
        if state.get("optimizer") is None:
            raise RuntimeError("Resume checkpoint has no optimizer state")
        optimizer.load_state_dict(state["optimizer"])
        for optimizer_state in optimizer.state.values():
            for key, value in optimizer_state.items():
                if torch.is_tensor(value):
                    optimizer_state[key] = value.to(device)

    if scheduler is not None and state.get("scheduler") is not None:
        scheduler.load_state_dict(state["scheduler"])
    if scaler is not None and state.get("scaler") is not None:
        scaler.load_state_dict(state["scaler"])
    if ema is not None and state.get("ema") is not None:
        ema.load_state_dict(state["ema"])

    if state.get("rng_state") is not None:
        torch.set_rng_state(state["rng_state"])
    if torch.cuda.is_available() and state.get("cuda_rng_state") is not None:
        torch.cuda.set_rng_state_all(state["cuda_rng_state"])
    if state.get("python_rng_state") is not None:
        random.setstate(state["python_rng_state"])

    return int(state.get("step", 0)), state.get("best_val_loss"), state.get("best_val_accuracy")
