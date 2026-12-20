from __future__ import annotations

import json
from typing import Any


def class_names_from_huggingface_metadata(metadata: dict | None) -> list[str] | None:
    """Extract ClassLabel names from Hugging Face Parquet schema metadata.

    The Parquet schema metadata key is normally ``b"huggingface"`` and its
    JSON document stores ``info.features.label.names``. The returned list is
    in the exact numeric ClassLabel order used by the ``label`` column.
    """
    if not metadata:
        return None
    raw = metadata.get(b"huggingface") or metadata.get("huggingface")
    if raw is None:
        return None
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8")
    try:
        document: Any = json.loads(raw) if isinstance(raw, str) else raw
    except (TypeError, json.JSONDecodeError):
        return None
    if not isinstance(document, dict):
        return None

    info = document.get("info", {})
    features = info.get("features", {}) if isinstance(info, dict) else {}
    if not features:
        features = document.get("features", {})
    feature = features.get("label") if isinstance(features, dict) else None
    if not isinstance(feature, dict):
        return None
    names = feature.get("names")
    if (
        not isinstance(names, list)
        or not names
        or not all(isinstance(name, str) and name.strip() for name in names)
    ):
        return None
    return [name.strip() for name in names]
