from __future__ import annotations

import json
import math
import re
import uuid
from pathlib import Path
from typing import Any


def resolve_wandb_run_id(
    output_dir: str | Path,
    *,
    resume_existing: bool,
    project: str,
    entity: str | None,
    name: str | None,
    group: str | None,
    phase: int,
) -> tuple[str, bool]:
    """Create or restore a W&B run ID alongside the phase's training files.

    A fresh training start always gets a new W&B run. A resumed training
    checkpoint reuses the ID persisted in the same output directory, allowing
    a restarted Modal container to continue the same dashboard run.
    """
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    metadata_path = directory / "wandb_run.json"

    if resume_existing and metadata_path.is_file():
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"Cannot read W&B run metadata at {metadata_path}: {exc}") from exc

        required = {"run_id", "project", "entity", "phase"}
        missing = required.difference(metadata)
        if missing:
            raise RuntimeError(
                f"W&B run metadata at {metadata_path} is incomplete; missing {sorted(missing)}. "
                "Do not delete it until the matching run/checkpoint has been reviewed."
            )
        saved_identity = (
            metadata["project"], metadata["entity"], metadata.get("name"),
            metadata.get("group"), int(metadata["phase"]),
        )
        requested_identity = (project, entity, name, group, int(phase))
        if saved_identity != requested_identity:
            raise RuntimeError(
                "W&B resume metadata does not match the requested project/entity/name/group/phase. "
                f"Saved={saved_identity!r}, requested={requested_identity!r}. "
                "Use the original W&B settings or start a fresh run with a new output directory."
            )
        run_id = metadata.get("run_id")
        if not isinstance(run_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{8,128}", run_id):
            raise RuntimeError(f"W&B run ID in {metadata_path} is malformed")
        return run_id, True

    run_id = uuid.uuid4().hex[:8]
    metadata: dict[str, Any] = {
        "schema_version": 1,
        "run_id": run_id,
        "project": project,
        "entity": entity,
        "name": name,
        "group": group,
        "phase": int(phase),
    }
    temporary = metadata_path.with_suffix(metadata_path.suffix + ".tmp")
    try:
        temporary.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        temporary.replace(metadata_path)
    finally:
        temporary.unlink(missing_ok=True)
    return run_id, False


def flatten_wandb_metrics(metrics: dict[str, Any]) -> dict[str, int | float]:
    """Keep W&B history scalar-only and expose per-class validation scalars."""
    flattened: dict[str, int | float] = {}
    class_values: list[float] = []

    for key, value in metrics.items():
        if key == "val/per_class_accuracy" and isinstance(value, dict):
            for class_name, accuracy in value.items():
                if accuracy is None:
                    continue
                try:
                    score = float(accuracy)
                except (TypeError, ValueError):
                    continue
                if not math.isfinite(score):
                    continue
                slug = re.sub(r"[^a-z0-9]+", "_", str(class_name).lower()).strip("_") or "unknown"
                flattened[f"val/per_class_accuracy/{slug}"] = score
                class_values.append(score)
            if class_values:
                flattened["val/macro_top1"] = sum(class_values) / len(class_values)
            continue

        if isinstance(value, bool):
            flattened[key] = int(value)
        elif isinstance(value, int):
            flattened[key] = value
        elif isinstance(value, float) and math.isfinite(value):
            flattened[key] = value

    return flattened
