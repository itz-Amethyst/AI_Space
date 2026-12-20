"""Print the local Modal SDK and verify the class options used by SigLIP."""
from __future__ import annotations

import inspect
from importlib import metadata

from modal_sdk_compat import (
    configure_modal_image_builder,
    modal_cls_serialization_options,
    validate_modal_sdk,
)

configure_modal_image_builder()

import modal

try:
    version = metadata.version("modal")
except metadata.PackageNotFoundError:
    version = getattr(modal, "__version__", "not exposed")

print(f"Modal distribution/module version: {version}")
print(f"Modal App.cls signature: {inspect.signature(modal.App.cls)}")
print(f"SDK validation: {validate_modal_sdk(modal)}")
print(f"Serialization options: {modal_cls_serialization_options(modal)}")
