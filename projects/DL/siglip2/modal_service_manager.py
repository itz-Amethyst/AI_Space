"""Reliable discovery and programmatic deployment for the SigLIP Modal service.

This module intentionally does not shell out to `modal`, `which`, or a CLI
executable. It uses the active Python environment's installed Modal SDK and
keeps the deployment environment identical for deploy and lookup.
"""
from __future__ import annotations

import os
from typing import Any


def modal_environment() -> str:
    value = os.environ.get("SIGLIP_MODAL_ENVIRONMENT", "main").strip()
    if not value:
        raise RuntimeError("SIGLIP_MODAL_ENVIRONMENT cannot be empty")
    return value


def _not_found_error(modal_module: Any) -> type[BaseException] | None:
    exception_module = getattr(modal_module, "exception", None)
    candidate = getattr(exception_module, "NotFoundError", None)
    return candidate if isinstance(candidate, type) else None


def _is_lookup_miss(exc: BaseException, modal_module: Any, app_name: str, class_name: str) -> bool:
    not_found = _not_found_error(modal_module)
    if not_found is not None and isinstance(exc, not_found):
        return True
    message = str(exc).casefold()
    # Modal versions/runtime wrappers may present the lookup failure as a
    # wrapped exception rather than the public NotFoundError type.
    return (
        "not found" in message
        and (app_name.casefold() in message or class_name.casefold() in message)
    )


def _lookup_class(modal_module: Any, app_name: str, class_name: str, environment: str):
    cls = modal_module.Cls.from_name(
        app_name,
        class_name,
        environment_name=environment,
    )
    # from_name is deliberately lazy. hydrate() forces the remote lookup now,
    # so a missing App/Cls is detected before the UI starts issuing RPCs.
    cls.hydrate()
    return cls


def deploy_inference_app(*, show_output: bool = True):
    """Deploy the existing SigLIP inference App through the Modal Python SDK."""
    from modal_sdk_compat import configure_modal_image_builder
    configure_modal_image_builder()
    import modal
    from modal_inference import APP_NAME, app

    environment = modal_environment()
    output_context = modal.enable_output() if show_output else _null_context()
    with output_context:
        app.deploy(environment_name=environment)

    return _lookup_class(modal, APP_NAME, "SigLIPInference", environment)


def _null_context():
    from contextlib import nullcontext

    return nullcontext()


def get_inference_class(*, force_deploy: bool = False, show_output: bool = True):
    """Return the deployed Cls, deploying it only when missing (unless forced)."""
    from modal_sdk_compat import configure_modal_image_builder
    configure_modal_image_builder()
    import modal
    from modal_inference import APP_NAME, CLASS_NAME

    environment = modal_environment()
    if not force_deploy:
        try:
            return _lookup_class(modal, APP_NAME, CLASS_NAME, environment)
        except Exception as exc:
            if not _is_lookup_miss(exc, modal, APP_NAME, CLASS_NAME):
                raise
            print(
                f"Modal App/Cls {APP_NAME}/{CLASS_NAME} is absent from environment "
                f"{environment!r}; deploying it through the Modal SDK."
            )

    output_context = modal.enable_output() if show_output else _null_context()
    from modal_inference import app

    with output_context:
        app.deploy(environment_name=environment)

    # Verify the exact deployed object exists in the same environment.
    return _lookup_class(modal, APP_NAME, CLASS_NAME, environment)


def connect_inference_service(*, force_deploy: bool = False, show_output: bool = True):
    """Ensure deployment, instantiate the remote class, and verify model health."""
    inference_class = get_inference_class(
        force_deploy=force_deploy,
        show_output=show_output,
    )
    service = inference_class()
    health = service.health.remote()
    if not isinstance(health, dict) or health.get("status") != "ready":
        raise RuntimeError(f"SigLIP inference service did not become ready: {health!r}")
    return service, health
