from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch
from PIL import Image
from safetensors.torch import load_file, save_file

from data.tokenizer import CompactTokenizer, PROMPT_TEMPLATE, load_tokenizer, tokenize_texts
from data.transforms import get_val_transforms
from models.siglip2 import SigLIP2

MODEL_CONFIG_FIELDS = (
    "image_size", "patch_size", "hidden_size", "intermediate_size", "num_layers", "num_heads",
    "attention_dropout", "layer_norm_eps", "max_length", "vocab_size", "projection_size", "pool_heads",
    "logit_scale_init", "logit_bias_init", "gradient_checkpointing",
)


def _atomic_json_save(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name, suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def export_inference_bundle(
    output_dir: str | Path,
    model,
    config,
    class_names: list[str],
    tokenizer_state: dict,
    step: int,
    best_val_loss: float | None,
    best_val_accuracy: float | None = None,
    checkpoint_selection_policy: str = "final_training_state_no_validation",
    base_tokenizer=None,
) -> None:
    """Write FP16 model-only safetensors plus the exact tokenizer/class metadata."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    state = {}
    for key, tensor in model.state_dict().items():
        value = tensor.detach().cpu().contiguous()
        if value.is_floating_point():
            value = value.to(torch.float16)
        state[key] = value

    weights_path = output_dir / "model.safetensors"
    fd, temporary = tempfile.mkstemp(prefix="model", suffix=".safetensors.tmp", dir=output_dir)
    os.close(fd)
    try:
        save_file(state, temporary)
        os.replace(temporary, weights_path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)

    tokenizer_dir = output_dir / "tokenizer"
    tokenizer_artifact = None
    if base_tokenizer is not None and hasattr(base_tokenizer, "save_pretrained"):
        tokenizer_dir.mkdir(parents=True, exist_ok=True)
        base_tokenizer.save_pretrained(str(tokenizer_dir))
        tokenizer_artifact = "tokenizer"

    model_config = {field: getattr(config, field) for field in MODEL_CONFIG_FIELDS}
    metadata = {
        "format_version": 1,
        "model_type": "custom_siglip_style_dual_encoder",
        "initialization": "random_from_scratch",
        "training_step": int(step),
        "checkpoint_selection_policy": str(checkpoint_selection_policy),
        "validation_used_for_selection": bool(checkpoint_selection_policy == "validation_top1_then_loss"),
        "model_config": model_config,
        "tokenizer_name": config.tokenizer_name,
        "tokenizer_revision": getattr(config, "tokenizer_revision", None),
        "tokenizer_artifact": tokenizer_artifact,
        "tokenizer": tokenizer_state,
        "prompt_template": PROMPT_TEMPLATE,
        "class_names": list(class_names),
        "image_normalization": {"mean": [0.5, 0.5, 0.5], "std": [0.5, 0.5, 0.5]},
        "weights_dtype": "float16",
        "checkpoint_contents": "model weights only; no optimizer, scheduler, EMA, or training state",
    }
    _atomic_json_save(metadata, output_dir / "config.json")


def load_inference_bundle(output_dir: str | Path, device: torch.device | str):
    output_dir = Path(output_dir)
    metadata_path = output_dir / "config.json"
    weights_path = output_dir / "model.safetensors"
    if not metadata_path.is_file() or not weights_path.is_file():
        raise FileNotFoundError(
            f"Incomplete inference bundle at {output_dir}; expected config.json and model.safetensors"
        )
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("model_type") != "custom_siglip_style_dual_encoder":
        raise ValueError("This artifact is not a custom SigLIP dual-encoder bundle")
    config = SimpleNamespace(**metadata["model_config"])
    model = SigLIP2(config)
    state = load_file(str(weights_path), device="cpu")
    incompatible = model.load_state_dict(state, strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(f"Model artifact mismatch: {incompatible}")
    model.to(device).eval()

    tokenizer_artifact = metadata.get("tokenizer_artifact")
    if tokenizer_artifact not in (None, "tokenizer"):
        raise ValueError(
            "Unsupported tokenizer_artifact path in inference metadata; "
            "expected the bundle-local 'tokenizer' directory."
        )
    tokenizer_dir = output_dir / "tokenizer"
    if tokenizer_artifact == "tokenizer":
        if not tokenizer_dir.is_dir():
            raise FileNotFoundError(
                f"Inference bundle declares a local tokenizer, but it is missing: {tokenizer_dir}"
            )
        # Prefer the self-contained tokenizer snapshot. It uses local files only,
        # so the exported bundle remains loadable on an offline inference host.
        base_tokenizer = load_tokenizer(str(tokenizer_dir), local_files_only=True)
    else:
        # Backward compatibility for bundles created before local tokenizer
        # files were included.
        base_tokenizer = load_tokenizer(
            metadata["tokenizer_name"], revision=metadata.get("tokenizer_revision")
        )
    tokenizer = CompactTokenizer.from_state(base_tokenizer, metadata["tokenizer"])
    if tokenizer.vocab_size != config.vocab_size:
        raise ValueError(
            f"Compact tokenizer size ({tokenizer.vocab_size}) does not match model embedding "
            f"({config.vocab_size}). The bundle is inconsistent."
        )
    class_names = list(metadata["class_names"])
    if not class_names or len(class_names) != len(set(class_names)):
        raise ValueError("Inference class_names must be non-empty and unique")
    return model, tokenizer, class_names, config, metadata


@torch.inference_mode()
def rank_classes(
    model,
    tokenizer: CompactTokenizer,
    image: Image.Image,
    class_names: list[str],
    device: torch.device | str,
    config,
    top_k: int = 5,
):
    if not 1 <= top_k <= len(class_names):
        raise ValueError(f"top_k must be between 1 and {len(class_names)}")
    transform = get_val_transforms(int(config.image_size))
    pixel_values = transform(image.convert("RGB")).unsqueeze(0).to(device)
    prompts = [PROMPT_TEMPLATE.format(label=name) for name in class_names]
    input_ids, attention_mask = tokenize_texts(tokenizer, prompts, int(config.max_length))
    input_ids = input_ids.to(device)
    attention_mask = attention_mask.to(device)
    model.eval()
    image_features = model.encode_image(pixel_values)
    text_features = model.encode_text(input_ids, attention_mask)
    scores = (image_features.float() @ text_features.float().T)[0]
    values, indices = scores.topk(top_k)
    return [(class_names[int(index)], float(value)) for value, index in zip(values, indices)]
