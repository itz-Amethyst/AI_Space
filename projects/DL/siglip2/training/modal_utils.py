from __future__ import annotations

from pathlib import Path


def resolve_modal_training_start(
    *,
    phase: int,
    resume_mode: str,
    explicit_resume: str | Path | None,
    latest_checkpoint: str | Path | None,
    phase2_init_from: str | Path | None = None,
) -> tuple[Path | None, bool, bool]:
    """Resolve Modal resume semantics without ever silently random-starting Phase 2.

    Returns ``(resume_checkpoint, no_resume, fresh)`` for ``train.run_training``.
    ``fresh`` means Phase 2 must initialize from Phase-1 final weights; it does
    not mean random initialization. Phase-1 fresh runs use ``no_resume=True``.
    """
    if phase not in (1, 2):
        raise ValueError(f"phase must be 1 or 2, got {phase}")
    if resume_mode not in {"auto", "fresh", "resume"}:
        raise ValueError(f"Unsupported resume_mode: {resume_mode}")

    explicit = Path(explicit_resume).expanduser() if explicit_resume else None
    latest = Path(latest_checkpoint).expanduser() if latest_checkpoint else None
    phase2_init = Path(phase2_init_from).expanduser() if phase2_init_from else None

    if explicit is not None and resume_mode == "fresh":
        raise ValueError("resume_from cannot be combined with resume_mode='fresh'")
    if phase2_init is not None and phase != 2:
        raise ValueError("phase2_init_from is valid only for phase 2")
    if phase2_init is not None and resume_mode != "fresh":
        raise ValueError("phase2_init_from is only valid with resume_mode='fresh'")

    if resume_mode == "fresh":
        return None, phase == 1, phase == 2

    selected = explicit or latest
    if selected is not None:
        if not selected.is_file():
            raise FileNotFoundError(f"Requested resume checkpoint does not exist: {selected}")
        return selected, False, False

    if resume_mode == "resume":
        raise FileNotFoundError(
            "resume_mode='resume' was requested but no full training checkpoint exists. "
            "Use resume_mode='fresh' for a new run or upload a full checkpoint to the volume."
        )

    if phase == 2:
        raise FileNotFoundError(
            "No full Phase-2 resume checkpoint exists. For the first Phase-2 run, "
            "use --resume-mode fresh so Phase-1 final.pt is loaded. Use --resume-mode auto "
            "only after a Phase-2 checkpoint has been committed."
        )

    # Phase-1 auto with no checkpoint is the normal first-run case.
    return None, False, False
