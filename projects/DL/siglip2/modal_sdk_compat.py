"""Small compatibility checks for the local Modal client."""
from __future__ import annotations

import inspect
import os
import re
from importlib import metadata
from typing import Any

MINIMUM_SUPPORTED_MODAL_VERSION = (1, 7, 0)
RECOMMENDED_MODAL_VERSION = "1.7.1"
REQUIRED_IMAGE_BUILDER_VERSION = "2025.06"
DEFAULT_IMAGE_BUILDER_VERSION = REQUIRED_IMAGE_BUILDER_VERSION

REQUIRED_APP_CLS_OPTIONS = {
    "image",
    "gpu",
    "cpu",
    "memory",
    "timeout",
    "startup_timeout",
    "min_containers",
    "max_containers",
    "retries",
    "volumes",
    "allow_pickle",
}


def configure_modal_image_builder(version: str | None = None) -> str:
    """Use a supported image builder, replacing stale profile defaults."""
    selected = version or os.environ.get(
        "SIGLIP_MODAL_IMAGE_BUILDER",
        DEFAULT_IMAGE_BUILDER_VERSION,
    )
    if not re.fullmatch(r"\d{4}\.\d{2}", selected):
        raise ValueError(f"Invalid Modal image-builder version: {selected!r}")

    os.environ["MODAL_IMAGE_BUILDER_VERSION"] = selected
    return selected


def _get_modal_version(modal_module: Any) -> str | None:
    try:
        return metadata.version("modal")
    except metadata.PackageNotFoundError:
        version = getattr(modal_module, "__version__", None)
        return version if isinstance(version, str) else None


def _app_cls_parameters(modal_module: Any) -> set[str]:
    app_type = getattr(modal_module, "App", None)
    cls_decorator = getattr(app_type, "cls", None)
    if cls_decorator is None:
        raise RuntimeError("The imported Modal module does not expose App.cls.")

    try:
        return set(inspect.signature(cls_decorator).parameters)
    except (TypeError, ValueError):
        return set()


def validate_modal_sdk(modal_module: Any) -> str:
    """Check the Modal version and the class options used by this service."""
    version = _get_modal_version(modal_module)
    if version:
        match = re.match(r"^(\d+)\.(\d+)\.(\d+)", version)
        if match:
            version_tuple = tuple(int(part) for part in match.groups())
            if version_tuple < MINIMUM_SUPPORTED_MODAL_VERSION or version_tuple[0] >= 2:
                raise RuntimeError(
                    "SigLIP inference requires modal>=1.7.0,<2.0. "
                    f"Detected Modal {version}. Install the project pin with "
                    "`python -m pip install -r requirements-modal-demo.txt`, "
                    "then run `python -m streamlit run streamlit_app.py`."
                )

    parameters = _app_cls_parameters(modal_module)
    if parameters:
        missing = sorted(REQUIRED_APP_CLS_OPTIONS - parameters)
        if missing:
            raise RuntimeError(
                "Unsupported/missing @app.cls options: " + ", ".join(missing)
            )

    return version or "runtime-injected (API compatible; version metadata unavailable)"


def modal_cls_serialization_options(modal_module: Any) -> dict[str, bool]:
    """Disable pickle serialization on Modal versions that expose the option."""
    parameters = _app_cls_parameters(modal_module)
    if parameters and "allow_pickle" not in parameters:
        raise RuntimeError("The installed Modal SDK does not support @app.cls(allow_pickle=False).")
    return {"allow_pickle": False} if "allow_pickle" in parameters else {}
