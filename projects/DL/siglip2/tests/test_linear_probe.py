import json
from pathlib import Path

import torch
import torch.nn as nn

from linear_probe import (
    _checkpoint_model_state,
    _feature_cache_metadata,
    _load_feature_cache,
    classification_metrics,
    load_phase1_checkpoint,
    resolve_phase1_checkpoint,
    stratified_probe_split,
    train_linear_probe,
)


def test_stratified_probe_split_is_deterministic_and_disjoint():
    labels = torch.tensor([class_id for class_id in range(4) for _ in range(20)])
    train_a, val_a = stratified_probe_split(labels, 4, validation_fraction=0.2, seed=13)
    train_b, val_b = stratified_probe_split(labels, 4, validation_fraction=0.2, seed=13)

    assert torch.equal(train_a, train_b)
    assert torch.equal(val_a, val_b)
    assert not torch.isin(train_a, val_a).any()
    assert train_a.numel() + val_a.numel() == labels.numel()
    assert torch.bincount(labels[val_a], minlength=4).tolist() == [4, 4, 4, 4]


def test_stratified_probe_split_rejects_missing_class():
    labels = torch.tensor([0, 0, 1, 1, 1])
    try:
        stratified_probe_split(labels, 3, validation_fraction=0.2, seed=1)
    except ValueError as exc:
        assert "at least two" in str(exc)
    else:
        raise AssertionError("Expected a missing-class split to fail")


def test_checkpoint_discovery_prefers_current_release_final_weights(tmp_path: Path):
    (tmp_path / "best.pth").write_bytes(b"old")
    (tmp_path / "checkpoint-final.pt").write_bytes(b"resume")
    (tmp_path / "final.pt").write_bytes(b"weights")

    assert resolve_phase1_checkpoint(tmp_path).name == "final.pt"


def test_checkpoint_model_state_accepts_weights_and_resume_wrappers(tmp_path: Path):
    state = {"layer.weight": torch.ones(2, 3), "layer.bias": torch.zeros(2)}
    checkpoint = {"artifact_type": "model_weights", "step": 12, "model": state}
    resolved, step, artifact = _checkpoint_model_state(checkpoint, tmp_path / "final.pt")

    assert resolved.keys() == state.keys()
    assert step == 12
    assert artifact == "model_weights"


def test_load_phase1_checkpoint_is_strict_and_loads_only_model_weights(tmp_path: Path):
    model = nn.Linear(3, 2)
    expected = {key: value.detach().clone() for key, value in model.state_dict().items()}
    checkpoint_path = tmp_path / "final.pt"
    torch.save({"artifact_type": "model_weights", "step": 17, "model": expected}, checkpoint_path)
    with torch.no_grad():
        model.weight.zero_()
        model.bias.zero_()

    metadata = load_phase1_checkpoint(model, checkpoint_path, torch.device("cpu"))

    assert metadata["step"] == 17
    assert metadata["artifact_type"] == "model_weights"
    for key, value in model.state_dict().items():
        assert torch.equal(value, expected[key])


def test_feature_cache_is_reused_only_when_fingerprint_matches(tmp_path: Path):
    metadata = _feature_cache_metadata(
        split="train",
        source_checkpoint_sha256="abc",
        dataset_manifest_sha256="def",
        split_metadata_sha256="ghi",
        class_names=["alpha", "beta"],
        image_size=224,
    )
    cache = {
        "metadata": metadata,
        "projected_features": torch.zeros(4, 768, dtype=torch.float16),
        "pooled_features": torch.zeros(4, 768, dtype=torch.float16),
        "labels": torch.tensor([0, 0, 1, 1]),
        "sample_paths": ["a", "b", "c", "d"],
    }
    cache_path = tmp_path / "cache.pt"
    torch.save(cache, cache_path)

    loaded = _load_feature_cache(cache_path, metadata)
    assert loaded is not None
    assert loaded["projected_features"].shape == (4, 768)
    assert _load_feature_cache(cache_path, {**metadata, "source_checkpoint_sha256": "different"}) is None


def test_classification_metrics_returns_top1_top5_and_per_class():
    logits = torch.tensor(
        [
            [4.0, 2.0, 1.0, 0.0, -1.0],
            [0.0, 4.0, 3.0, 2.0, 1.0],
            [0.0, 1.0, 2.0, 4.0, 3.0],
        ]
    )
    labels = torch.tensor([0, 2, 4])
    metrics = classification_metrics(logits, labels, ["a", "b", "c", "d", "e"])

    assert abs(metrics["top1_accuracy"] - (1 / 3)) < 1e-7
    assert metrics["top5_accuracy"] == 1.0
    assert metrics["per_class"]["a"]["accuracy"] == 1.0
    assert metrics["per_class"]["c"]["accuracy"] == 0.0
    assert metrics["confusion_matrix"][2][1] == 1


def test_linear_probe_saves_a_real_validation_selected_checkpoint(tmp_path: Path):
    torch.manual_seed(7)
    labels = torch.tensor([0] * 40 + [1] * 40)
    features = torch.randn(80, 768, dtype=torch.float32)
    features[:40, 0] -= 3.0
    features[40:, 0] += 3.0
    features = features.to(torch.float16)
    commits = []

    result = train_linear_probe(
        features_cpu=features,
        labels_cpu=labels,
        class_names=["negative", "positive"],
        feature_type="projected",
        output_dir=tmp_path,
        source_checkpoint=tmp_path / "phase1-final.pt",
        source_checkpoint_sha256="checkpoint-hash",
        source_step=100,
        dataset_manifest_sha256="dataset-hash",
        device=torch.device("cpu"),
        epochs=8,
        batch_size=16,
        learning_rate=0.02,
        weight_decay=0.001,
        validation_fraction=0.2,
        patience=4,
        seed=7,
        commit_callback=lambda: commits.append(True),
    )

    best_path = Path(result["best_checkpoint"])
    saved = torch.load(best_path, map_location="cpu", weights_only=False)
    assert best_path.is_file()
    assert saved["artifact_type"] == "siglip2_imagenet100_linear_probe"
    assert saved["checkpoint_selection"].startswith("highest_probe_validation_top1")
    assert saved["epoch"] == result["best_epoch"]
    assert saved["validation_metrics"]["top1_accuracy"] == result["validation"]["top1_accuracy"]
    assert saved["normalization"]["mean"].shape == (768,)
    assert saved["normalization"]["std"].shape == (768,)
    assert commits
    history = [json.loads(line) for line in (tmp_path / "projected_training_metrics.jsonl").read_text().splitlines()]
    assert len(history) == result["epochs_completed"]


def test_feature_extraction_creates_reusable_projected_and_pooled_cache(tmp_path: Path):
    from PIL import Image
    from torch import Tensor
    from torch.nn import functional as F

    from linear_probe import extract_split_features

    dataset_root = tmp_path / "dataset"
    split_dir = dataset_root / "train"
    image_dir = split_dir / "images"
    image_dir.mkdir(parents=True)
    rows = []
    for index, label in enumerate(["alpha", "alpha", "beta", "beta"]):
        image_path = image_dir / f"{index:04d}.jpg"
        Image.new("RGB", (40, 50), color=(index * 30, 80, 120)).save(image_path)
        rows.append({"image": f"images/{image_path.name}", "label": label, "text": f"a photo of a {label}"})
    metadata_path = split_dir / "metadata.jsonl"
    metadata_path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    class ToyVision(nn.Module):
        def forward(self, images: Tensor) -> Tensor:
            pooled = images.mean(dim=(2, 3))
            return pooled.repeat(1, 256).unsqueeze(1)

    class ToyPool(nn.Module):
        def forward(self, tokens: Tensor) -> Tensor:
            return tokens.squeeze(1)

    class ToyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.anchor = nn.Parameter(torch.ones(()))
            self.vision = ToyVision()
            self.image_map = ToyPool()
            self.image_proj = nn.Identity()

    model = ToyModel().eval()
    cache_path = tmp_path / "train_features.pt"
    committed = []
    kwargs = dict(
        model=model,
        dataset_root=dataset_root,
        split="train",
        class_names=["alpha", "beta"],
        image_size=224,
        source_checkpoint_sha256="checkpoint",
        dataset_manifest_sha256="manifest",
        output_path=cache_path,
        batch_size=2,
        num_workers=0,
        commit_callback=lambda: committed.append(True),
    )
    first = extract_split_features(**kwargs)
    assert first["projected_features"].shape == (4, 768)
    assert first["pooled_features"].shape == (4, 768)
    assert first["labels"].tolist() == [0, 0, 1, 1]
    assert first["cache_reused"] is False
    assert committed == [True]

    second = extract_split_features(**kwargs)
    assert second["cache_reused"] is True
    assert torch.equal(first["projected_features"], second["projected_features"])
    assert committed == [True]
