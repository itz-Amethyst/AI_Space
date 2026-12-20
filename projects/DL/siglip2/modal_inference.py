from __future__ import annotations

import hashlib
import io
import json
import os
import random
from collections import defaultdict
from pathlib import Path, PurePosixPath

from modal_sdk_compat import (
    configure_modal_image_builder,
    modal_cls_serialization_options,
    validate_modal_sdk,
)

IMAGE_BUILDER_VERSION = configure_modal_image_builder()

import modal

MODAL_SDK_VERSION = validate_modal_sdk(modal)

APP_NAME = "siglip2-imagenet100-demo-inference"
CLASS_NAME = "SigLIPInference"
SERVICE_VERSION = "2026-12-20-v6-modal-1.7.1"
VOLUME_NAME = "siglip2-imagenet100"
VOLUME_MOUNT = "/mnt/siglip2"
REMOTE_PROJECT_DIR = "/root/siglip2"
DEFAULT_RUN_NAME = "siglip2-imagenet100-train-test-80-20-main"
GPU_TYPE = "T4"
MIN_CONTAINERS = 1
MAX_CONTAINERS = 1

PROJECT_ROOT = Path(__file__).resolve().parent

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch==2.6.0+cu124",
        "torchvision==0.21.0+cu124",
        index_url="https://download.pytorch.org/whl/cu124",
        extra_index_url="https://pypi.org/simple",
    )
    .pip_install(
        "transformers==4.51.3",
        "huggingface_hub==0.30.2",
        "sentencepiece==0.2.0",
        "Pillow>=10.0,<13.0",
        "numpy>=1.26,<3.0",
        "safetensors>=0.4.5",
    )
    .env(
        {
            "PYTHONPATH": REMOTE_PROJECT_DIR,
            "HF_HOME": f"{VOLUME_MOUNT}/hf-home",
            "HF_HUB_CACHE": f"{VOLUME_MOUNT}/hf-home/hub",
            "TOKENIZERS_PARALLELISM": "false",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "PYTHONUNBUFFERED": "1",
        }
    )
    .add_local_dir(
        str(PROJECT_ROOT),
        remote_path=REMOTE_PROJECT_DIR,
        ignore=[
            ".git", ".git/**", ".env", ".env/**", ".env.*", ".env.*/**",
            ".venv", ".venv/**", "venv", "venv/**", "dataset", "dataset/**",
            "parquet", "parquet/**", "outputs", "outputs/**", "__pycache__",
            "**/__pycache__/**", ".pytest_cache", ".pytest_cache/**", "*.pyc", "*.zip",
        ],
    )
)

volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=False, version=2)
app = modal.App(name=APP_NAME)


# Modal 1.6.4 exposes _experimental_restrict_output. Modal 1.7+ exposes
# allow_pickle=False. The helper chooses only an argument supported by the
# installed SDK, while keeping Modal's non-pickle payload restriction enabled.
_cls_options = {
    "image": image,
    "gpu": GPU_TYPE,
    "cpu": 1.0,
    "memory": 4096,
    "timeout": 15 * 60,
    "startup_timeout": 20 * 60,
    "min_containers": MIN_CONTAINERS,
    "max_containers": MAX_CONTAINERS,
    "retries": 0,
    "volumes": {VOLUME_MOUNT: volume},
}
_cls_options.update(modal_cls_serialization_options(modal))


def _safe_sample_path(dataset_root: Path, relative_image: str) -> Path:
    relative = PurePosixPath(relative_image)
    if relative.is_absolute() or not relative.parts or relative.parts[0] != "images":
        raise ValueError(f"Unexpected dataset image path: {relative_image!r}")
    if any(part in {"", ".", ".."} for part in relative.parts):
        raise ValueError(f"Unsafe dataset image path: {relative_image!r}")
    root = (dataset_root / "test").resolve()
    resolved = (root / Path(*relative.parts)).resolve()
    if not resolved.is_relative_to(root):
        raise ValueError(f"Dataset image path escaped test directory: {relative_image!r}")
    return resolved


def _read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(f"Required dataset metadata is missing: {path}")
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {path} line {line_number}") from exc
            if not isinstance(row, dict) or not row.get("image") or not row.get("label"):
                raise ValueError(f"Malformed dataset row in {path} line {line_number}")
            rows.append(row)
    return rows


def _preview_bytes(image_bytes: bytes, max_side: int = 384) -> bytes:
    from PIL import Image, ImageOps

    with Image.open(io.BytesIO(image_bytes)) as source:
        preview = ImageOps.exif_transpose(source).convert("RGB")
        preview.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        output = io.BytesIO()
        preview.save(output, format="JPEG", quality=86, optimize=True)
        return output.getvalue()


@app.cls(**_cls_options)
class SigLIPInference:
    @modal.enter()
    def load_model(self):
        import torch
        from inference import load_inference_bundle
        from data.tokenizer import PROMPT_TEMPLATE, tokenize_texts

        torch.set_num_threads(1)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass
        if not torch.cuda.is_available():
            raise RuntimeError("Modal did not provide a CUDA device for the inference service")

        volume.reload()
        self.run_name = os.environ.get("SIGLIP_RUN_NAME", DEFAULT_RUN_NAME)
        self.run_root = Path(VOLUME_MOUNT) / "outputs" / self.run_name
        self.phase1_root = self.run_root / "phase1"
        self.final_checkpoint = self.phase1_root / "final.pt"
        self.bundle_root = self.phase1_root / "inference"
        self.dataset_root = Path(VOLUME_MOUNT) / "dataset"
        self.test_metadata_path = self.dataset_root / "test" / "metadata.jsonl"
        self.metrics_path = self.phase1_root / "evaluation" / "test_metrics.json"

        required = [
            self.final_checkpoint,
            self.bundle_root / "config.json",
            self.bundle_root / "model.safetensors",
            self.test_metadata_path,
            self.metrics_path,
        ]
        missing = [str(path) for path in required if not path.is_file()]
        if missing:
            raise FileNotFoundError(
                "Phase 1 inference artifacts are incomplete on the Modal Volume. Missing: "
                + ", ".join(missing)
            )

        bundle_metadata = json.loads((self.bundle_root / "config.json").read_text(encoding="utf-8"))
        if bundle_metadata.get("model_type") != "custom_siglip_style_dual_encoder":
            raise ValueError("The selected artifact is not this project's Phase 1 SigLIP dual encoder")
        if bundle_metadata.get("initialization") != "random_from_scratch":
            raise ValueError("The selected inference bundle does not identify the expected scratch-trained model")
        if bundle_metadata.get("checkpoint_selection_policy") != "final_training_state_no_validation":
            raise ValueError(
                "This demo expects the train/test-only Phase 1 release with a final-state checkpoint; "
                "the bundle reports checkpoint selection policy "
                f"{bundle_metadata.get('checkpoint_selection_policy')!r}."
            )
        self.checkpoint_label = "Phase 1 final training checkpoint (no validation-selected best checkpoint)"

        checkpoint = torch.load(self.final_checkpoint, map_location="meta", weights_only=False)
        if not isinstance(checkpoint, dict) or checkpoint.get("artifact_type") != "model_weights":
            raise ValueError("phase1/final.pt is not a supported weights-only checkpoint")
        checkpoint_step = int(checkpoint.get("step", -1))
        del checkpoint
        bundle_step = int(bundle_metadata.get("training_step", -2))
        if checkpoint_step < 0 or checkpoint_step != bundle_step:
            raise RuntimeError(
                "The exported inference bundle does not match phase1/final.pt: "
                f"checkpoint step={checkpoint_step}, bundle step={bundle_step}"
            )

        self.device = torch.device("cuda:0")
        self.model, self.tokenizer, self.class_names, self.config, self.metadata = load_inference_bundle(
            self.bundle_root, self.device
        )
        if self.metadata.get("training_step") != checkpoint_step:
            raise RuntimeError("Loaded inference bundle training step differs from final.pt")

        prompts = [PROMPT_TEMPLATE.format(label=name) for name in self.class_names]
        class_ids, class_mask = tokenize_texts(self.tokenizer, prompts, int(self.config.max_length))
        self.class_input_ids = class_ids.to(self.device)
        self.class_attention_mask = class_mask.to(self.device)
        with torch.inference_mode():
            self.class_features = self.model.encode_text(self.class_input_ids, self.class_attention_mask)

        dataset_info_path = self.dataset_root / "dataset_info.json"
        if not dataset_info_path.is_file():
            raise FileNotFoundError(f"Prepared dataset manifest is missing: {dataset_info_path}")
        self.dataset_info = json.loads(dataset_info_path.read_text(encoding="utf-8"))
        if int(self.dataset_info.get("class_count", -1)) != 100:
            raise RuntimeError("The prepared dataset manifest does not describe exactly 100 classes")
        manifest_class_names = [str(name).strip().lower() for name in self.dataset_info.get("class_names", [])]
        if set(manifest_class_names) != set(self.class_names) or len(manifest_class_names) != 100:
            raise RuntimeError("The Phase 1 class mapping does not match the prepared dataset manifest")
        self.test_records = _read_jsonl(self.test_metadata_path)
        manifest_test_count = int(self.dataset_info.get("test", {}).get("samples", -1))
        if manifest_test_count != len(self.test_records):
            raise RuntimeError(
                "Prepared test metadata count differs from the dataset manifest: "
                f"manifest={manifest_test_count}, metadata={len(self.test_records)}"
            )
        self.records_by_class = defaultdict(list)
        self.records_by_id = {}
        for row in self.test_records:
            label = str(row["label"]).strip().lower()
            sample_id = str(row["image"])
            if label not in self.class_names:
                raise ValueError(f"Test label {label!r} is absent from the model class mapping")
            if sample_id in self.records_by_id:
                raise ValueError(f"Duplicate test image ID: {sample_id}")
            _safe_sample_path(self.dataset_root, sample_id)
            normalized = {"sample_id": sample_id, "label": label, "image": sample_id}
            self.records_by_class[label].append(normalized)
            self.records_by_id[sample_id] = normalized

        if len(self.class_names) != 100:
            raise ValueError(f"Expected 100 trained classes, found {len(self.class_names)}")
        if len(self.records_by_id) != len(self.test_records):
            raise RuntimeError("Test-set sample indexing is inconsistent")
        empty_classes = sorted(set(self.class_names) - set(self.records_by_class))
        if empty_classes:
            raise RuntimeError(f"The held-out test set is missing classes: {empty_classes}")

        digest = hashlib.sha256()
        with (self.bundle_root / "model.safetensors").open("rb") as handle:
            for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                digest.update(chunk)
        self.checkpoint_sha256 = digest.hexdigest()
        test_report = json.loads(self.metrics_path.read_text(encoding="utf-8"))
        if int(test_report.get("training_step", -1)) != checkpoint_step:
            raise RuntimeError(
                "The held-out test report does not match the served Phase 1 checkpoint step: "
                f"report={test_report.get('training_step')}, checkpoint={checkpoint_step}"
            )
        self.test_metrics = test_report.get("metrics")
        if not isinstance(self.test_metrics, dict):
            raise RuntimeError("The Phase 1 held-out test report has no metrics object")
        if int(self.test_metrics.get("num_examples", -1)) != len(self.test_records):
            raise RuntimeError("The Phase 1 test report sample count does not match the test metadata")
        if int(self.test_metrics.get("class_coverage", -1)) != 100:
            raise RuntimeError("The Phase 1 test report does not cover all 100 classes")
        for metric_name in ("top1_accuracy", "top5_accuracy"):
            metric_value = float(self.test_metrics.get(metric_name, float("nan")))
            if not 0.0 <= metric_value <= 1.0:
                raise RuntimeError(f"Invalid {metric_name} in the Phase 1 test report: {metric_value}")

        self.gpu_name = torch.cuda.get_device_name(self.device)
        self.grid_size = int(self.config.image_size) // int(self.config.patch_size)
        if self.grid_size * self.grid_size != self.model.vision.num_patches:
            raise RuntimeError("Configured image/patch grid does not match the checkpoint patch count")
        self.loaded = True
        print(
            f"Loaded Phase 1 inference bundle: run={self.run_name}, step={checkpoint_step}, "
            f"classes={len(self.class_names)}, held_out_test={len(self.test_records)}, gpu={self.gpu_name}"
        )

    def _predict_pil_images(self, images, top_k: int = 5):
        import numpy as np
        import torch
        from PIL import Image
        from data.transforms import get_val_transforms

        if not 1 <= int(top_k) <= min(10, len(self.class_names)):
            raise ValueError("top_k must be between 1 and 10")
        transform = get_val_transforms(int(self.config.image_size))
        tensors = [transform(image.convert("RGB")) for image in images]
        pixel_values = torch.stack(tensors).to(self.device)

        attention_reference_bytes = []
        for tensor in tensors:
            reference = (tensor.detach().float().cpu() * 0.5 + 0.5).clamp_(0.0, 1.0)
            reference = (reference.permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
            reference_image = Image.fromarray(reference, mode="RGB")
            reference_buffer = io.BytesIO()
            reference_image.save(reference_buffer, format="PNG", optimize=True)
            attention_reference_bytes.append(reference_buffer.getvalue())

        with torch.inference_mode():
            image_features, self_attention, pooling_attention = self.model.encode_image_with_attention(pixel_values)
            scores = image_features.float() @ self.class_features.float().T
            top_values, top_indices = scores.topk(int(top_k), dim=-1)

        results = []
        for index in range(len(images)):
            rankings = [
                {
                    "rank": rank + 1,
                    "class": self.class_names[int(class_id)],
                    "cosine_similarity": float(score),
                }
                for rank, (class_id, score) in enumerate(
                    zip(
                        top_indices[index].detach().cpu().tolist(),
                        top_values[index].detach().float().cpu().tolist(),
                    )
                )
            ]
            attention_npz = io.BytesIO()
            np.savez_compressed(
                attention_npz,
                transformer_attention=self_attention[index].float().mean(dim=0).cpu().numpy().astype(np.float16),
                map_pooling_attention=pooling_attention[index].float().cpu().numpy().astype(np.float16),
            )
            results.append(
                {
                    "predictions": rankings,
                    "attention_npz": attention_npz.getvalue(),
                    "attention_reference_bytes": attention_reference_bytes[index],
                }
            )
        return results

    def _read_sample_image(self, sample_id: str):
        from PIL import Image

        if sample_id not in self.records_by_id:
            raise KeyError(f"Unknown held-out test sample: {sample_id}")
        record = self.records_by_id[sample_id]
        image_path = _safe_sample_path(self.dataset_root, record["image"])
        if not image_path.is_file():
            raise FileNotFoundError(f"Held-out test image is missing: {image_path}")
        image_bytes = image_path.read_bytes()
        with Image.open(io.BytesIO(image_bytes)) as image:
            image.load()
            rgb_image = image.convert("RGB")
        return record, image_bytes, rgb_image

    @modal.method()
    def health(self):
        return {
            "status": "ready" if getattr(self, "loaded", False) else "not_ready",
            "service_version": SERVICE_VERSION,
            "modal_sdk_version": MODAL_SDK_VERSION,
            "image_builder_version": IMAGE_BUILDER_VERSION,
            "gpu_name": self.gpu_name,
            "device": str(self.device),
            "run_name": self.run_name,
            "checkpoint_path": f"outputs/{self.run_name}/phase1/inference",
            "checkpoint_label": self.checkpoint_label,
            "checkpoint_step": int(self.metadata.get("training_step", -1)),
            "checkpoint_sha256": self.checkpoint_sha256,
            "class_count": len(self.class_names),
            "test_samples": len(self.test_records),
            "image_size": int(self.config.image_size),
            "patch_size": int(self.config.patch_size),
            "attention_heads": int(self.config.num_heads),
            "patch_grid": self.grid_size,
            "hidden_size": int(self.config.hidden_size),
            "vision_layers": int(self.config.num_layers),
            "projection_size": int(self.config.projection_size),
            "prompt_template": self.metadata.get("prompt_template", "a photo of a {label}"),
            "test_metrics": self.test_metrics,
            "min_containers": MIN_CONTAINERS,
            "max_containers": MAX_CONTAINERS,
            "scaledown_window": None,
        }

    @modal.method()
    def class_catalog(self):
        return [
            {"class_name": name, "test_samples": len(self.records_by_class[name])}
            for name in self.class_names
        ]

    @modal.method()
    def class_samples(self, class_name: str, limit: int = 8):
        if class_name not in self.records_by_class:
            raise KeyError(f"Unknown class: {class_name}")
        limit = max(1, min(int(limit), 24))
        samples = self.records_by_class[class_name][:limit]
        result = []
        for record in samples:
            _, image_bytes, image = self._read_sample_image(record["sample_id"])
            result.append(
                {
                    "sample_id": record["sample_id"],
                    "label": record["label"],
                    "preview_bytes": _preview_bytes(image_bytes),
                    "image_bytes": image_bytes,
                    "width": image.width,
                    "height": image.height,
                }
            )
        return result

    @modal.method()
    def predict_uploaded_image(self, image_bytes: bytes, top_k: int = 5):
        from PIL import Image, ImageOps

        if not image_bytes or len(image_bytes) > 20 * 1024 * 1024:
            raise ValueError("Image upload must be non-empty and no larger than 20 MiB")
        try:
            with Image.open(io.BytesIO(image_bytes)) as source:
                image = ImageOps.exif_transpose(source).convert("RGB")
                if image.width * image.height > 50_000_000:
                    raise ValueError("Image dimensions exceed the 50-megapixel demo limit")
                image.load()
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError("The uploaded file is not a readable image") from exc
        result = self._predict_pil_images([image], top_k=top_k)[0]
        result.update({"ground_truth": None, "image_bytes": _preview_bytes(image_bytes)})
        return result

    @modal.method()
    def predict_test_sample(self, sample_id: str, top_k: int = 5):
        record, image_bytes, image = self._read_sample_image(sample_id)
        result = self._predict_pil_images([image], top_k=top_k)[0]
        result.update(
            {
                "sample_id": sample_id,
                "ground_truth": record["label"],
                "image_bytes": _preview_bytes(image_bytes),
            }
        )
        return result

    @modal.method()
    def predict_random_test_batch(self, count: int = 6, top_k: int = 5):
        count = max(1, min(int(count), 12, len(self.test_records)))
        selected = random.SystemRandom().sample(self.test_records, count)
        images = []
        payloads = []
        from PIL import Image

        for row in selected:
            record = {
                "sample_id": str(row["image"]),
                "label": str(row["label"]).strip().lower(),
                "image": str(row["image"]),
            }
            _, image_bytes, image = self._read_sample_image(record["sample_id"])
            images.append(image)
            payloads.append((record, image_bytes))

        predictions = self._predict_pil_images(images, top_k=top_k)
        batch = []
        for (record, image_bytes), prediction in zip(payloads, predictions):
            prediction.update(
                {
                    "sample_id": record["sample_id"],
                    "ground_truth": record["label"],
                    "image_bytes": _preview_bytes(image_bytes),
                }
            )
            batch.append(prediction)
        return batch
