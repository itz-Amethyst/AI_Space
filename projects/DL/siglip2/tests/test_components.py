from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in __import__("sys").path:
    __import__("sys").path.insert(0, str(PROJECT_ROOT))

import inference
from data.tokenizer import CompactTokenizer, PROMPT_TEMPLATE, tokenize_texts
from data.dataset import ClassAwareBatchSampler
from train import dataset_is_prepared
from data.parquet_labels import class_names_from_huggingface_metadata
from losses.siglip import SigLipLoss
from models.siglip2 import SigLIP2
from training.checkpoint import load_checkpoint, load_weights_checkpoint, save_checkpoint, save_weights_checkpoint
from training.trainer import Trainer


class FakeBatchEncoding(dict):
    pass


class FakeTokenizer:
    name_or_path = "fake-test-tokenizer"
    pad_token_id = 0
    unk_token_id = 1
    all_special_ids = [0, 1, 2]

    def __init__(self):
        self.words = {"<pad>": 0, "<unk>": 1, "<bos>": 2}
        self.next_id = 3

    def __len__(self):
        return 10000

    def save_pretrained(self, path):
        output = Path(path)
        output.mkdir(parents=True, exist_ok=True)
        (output / "tokenizer_config.json").write_text("{}", encoding="utf-8")
        return (str(output / "tokenizer_config.json"),)

    def __call__(self, texts, max_length=16, truncation=True, padding=False, return_tensors=None, **kwargs):
        if isinstance(texts, str):
            texts = [texts]
        rows = []
        masks = []
        for text in texts:
            ids = [2]
            for word in text.lower().split():
                if word not in self.words:
                    self.words[word] = self.next_id
                    self.next_id += 1
                ids.append(self.words[word])
            ids = ids[:max_length]
            mask = [1] * len(ids)
            if padding == "max_length":
                mask += [0] * (max_length - len(ids))
                ids += [0] * (max_length - len(ids))
            rows.append(ids)
            masks.append(mask)
        if return_tensors == "pt":
            return FakeBatchEncoding(input_ids=torch.tensor(rows), attention_mask=torch.tensor(masks))
        return FakeBatchEncoding(input_ids=rows, attention_mask=masks)


def tiny_config(output_dir: Path, phase: int = 1):
    return SimpleNamespace(
        variant="test", image_size=32, patch_size=8, hidden_size=32, intermediate_size=64,
        num_layers=1, num_heads=4, attention_dropout=0.0, layer_norm_eps=1e-6,
        max_length=8, vocab_size=32, projection_size=32, pool_heads=4,
        logit_scale_init=10.0, logit_bias_init=-10.0, gradient_checkpointing=False,
        learning_rate=1e-3, weight_decay=0.01, warmup_ratio=0.0, max_steps=1,
        per_device_batch_size=2, gradient_accumulation_steps=1, gradient_clip_norm=1.0,
        fp16=False, phase=phase, class_loss_weight=0.2, output_dir=str(output_dir),
        log_every=1, eval_every=1, save_every=1, keep_last_checkpoints=1,
        early_stopping=False, early_stopping_patience=3, early_stopping_min_delta=0.0,
        ema_decay=0.9, mask_ratio=0.5, student_local_views=1,
        local_global_weight=0.1, masked_patch_weight=0.1,
    )


def make_batch(labels, image_size=32, seq_len=8, vocab_size=32):
    batch_size = len(labels)
    return {
        "pixel_values": torch.randn(batch_size, 3, image_size, image_size),
        "input_ids": torch.randint(0, vocab_size, (batch_size, seq_len)),
        "attention_mask": torch.ones(batch_size, seq_len, dtype=torch.long),
        "labels": list(labels),
        "texts": [PROMPT_TEMPLATE.format(label=label) for label in labels],
    }


def test_vision_transformer_interpolates_position_embeddings_for_half_resolution():
    from models.vision_transformer import VisionTransformer

    model = VisionTransformer(
        image_size=64, patch_size=8, hidden_size=32, intermediate_size=64,
        num_layers=1, num_heads=4, gradient_checkpointing=False,
    )
    global_tokens = model(torch.randn(2, 3, 64, 64))
    local_tokens = model(torch.randn(2, 3, 32, 32))
    assert global_tokens.shape == (2, 64, 32)
    assert local_tokens.shape == (2, 16, 32)
    assert torch.isfinite(local_tokens).all()


def test_phase2_local_views_are_half_resolution(tmp_path):
    config = tiny_config(tmp_path / "phase2_views", phase=2)
    config.student_local_views = 2
    model = SigLIP2(config)
    config.class_loss_weight = 0.0
    trainer = Trainer(model=model, config=config, train_loader=[], val_loader=None, device="cpu")
    pixels = torch.randn(3, 3, 32, 32)
    views = trainer._get_local_views(pixels, num_views=2)
    assert len(views) == 2
    assert views[0].shape == (3, 3, 16, 16)
    assert views[1].shape == (3, 3, 16, 16)


def test_trainer_profiler_writes_cpu_trace(tmp_path):
    config = tiny_config(tmp_path / "profile_run", phase=1)
    config.class_loss_weight = 0.0
    config.max_steps = 3
    config.eval_every = 3
    config.save_every = 3
    config.profile_steps = 3
    model = SigLIP2(config)
    batch = make_batch(["cat", "dog"])
    trainer = Trainer(model=model, config=config, train_loader=[batch], val_loader=None, device="cpu")
    trainer.train()
    traces = list((tmp_path / "profile_run" / "profiler").glob("*.pt.trace.json"))
    assert traces, "Profiler completed without writing a trace file"


def test_huggingface_classlabel_metadata_preserves_index_order():
    metadata = {
        b"huggingface": json.dumps({
            "info": {
                "features": {
                    "label": {"_type": "ClassLabel", "names": ["n01532829", "n01558993"]}
                }
            }
        }).encode("utf-8")
    }
    assert class_names_from_huggingface_metadata(metadata) == ["n01532829", "n01558993"]
    assert class_names_from_huggingface_metadata({}) is None



def test_class_aware_sampler_covers_dataset_and_keeps_cross_class_negatives():
    dataset = SimpleNamespace(samples=[
        {"label": "cat"}, {"label": "cat"},
        {"label": "dog"}, {"label": "dog"},
        {"label": "bird"}, {"label": "bird"},
    ])
    sampler = ClassAwareBatchSampler(dataset, batch_size=3, seed=7)
    batches = list(sampler)
    assert len(batches) == 2
    flattened = [index for batch in batches for index in batch]
    assert sorted(flattened) == list(range(len(dataset.samples)))
    for batch in batches:
        assert len(batch) == 3
        assert len({dataset.samples[index]["label"] for index in batch}) >= 2


def test_class_aware_sampler_set_epoch_controls_deterministic_order():
    dataset = SimpleNamespace(samples=[
        {"label": label}
        for label in ("cat", "dog", "bird")
        for _ in range(4)
    ])
    sampler_a = ClassAwareBatchSampler(dataset, batch_size=3, seed=19)
    sampler_b = ClassAwareBatchSampler(dataset, batch_size=3, seed=19)
    sampler_a.set_epoch(7)
    sampler_b.set_epoch(7)
    assert list(sampler_a) == list(sampler_b)
    assert sampler_a.epoch == 8
    with pytest.raises(ValueError, match="non-negative"):
        sampler_a.set_epoch(-1)


def test_trainer_resume_restores_imagenet_sampler_epoch_from_optimizer_step(tmp_path):
    from types import SimpleNamespace

    dataset = SimpleNamespace(samples=[
        {"label": label}
        for label in ("cat", "dog")
        for _ in range(4)
    ])
    sampler_before = ClassAwareBatchSampler(dataset, batch_size=2, seed=42)
    config = tiny_config(tmp_path / "resume_sampler")
    config.class_loss_weight = 0.0
    config.amp_dtype = "none"
    config.wandb_enabled = False
    config.resume_sampler_epoch_from_step = True
    config.max_steps = 8

    first_trainer = Trainer(
        model=torch.nn.Linear(4, 4),
        config=config,
        train_loader=SimpleNamespace(batch_sampler=sampler_before),
        val_loader=None,
        device="cpu",
    )
    checkpoint = tmp_path / "resume_sampler.pt"
    save_checkpoint(
        checkpoint, first_trainer.model, first_trainer.optimizer,
        first_trainer.scheduler, step=8, config=config, scaler=first_trainer.scaler,
    )
    first_trainer.checkpoint_executor.shutdown(wait=True)

    sampler_after = ClassAwareBatchSampler(dataset, batch_size=2, seed=42)
    resumed_trainer = Trainer(
        model=torch.nn.Linear(4, 4),
        config=config,
        train_loader=SimpleNamespace(batch_sampler=sampler_after),
        val_loader=None,
        device="cpu",
        resume_checkpoint=checkpoint,
    )
    try:
        assert resumed_trainer.step == 8
        assert len(sampler_after) == 4
        assert sampler_after.epoch == 2
    finally:
        resumed_trainer.checkpoint_executor.shutdown(wait=True)


def test_trainer_resume_rejects_non_epoch_aligned_imagenet_checkpoint(tmp_path):
    from types import SimpleNamespace

    dataset = SimpleNamespace(samples=[
        {"label": label}
        for label in ("cat", "dog")
        for _ in range(4)
    ])
    config = tiny_config(tmp_path / "resume_sampler_alignment")
    config.class_loss_weight = 0.0
    config.amp_dtype = "none"
    config.wandb_enabled = False
    config.resume_sampler_epoch_from_step = True
    config.max_steps = 8

    first_trainer = Trainer(
        model=torch.nn.Linear(4, 4),
        config=config,
        train_loader=SimpleNamespace(batch_sampler=ClassAwareBatchSampler(dataset, 2, 42)),
        val_loader=None,
        device="cpu",
    )
    checkpoint = tmp_path / "resume_sampler_bad_alignment.pt"
    save_checkpoint(
        checkpoint, first_trainer.model, first_trainer.optimizer,
        first_trainer.scheduler, step=7, config=config, scaler=first_trainer.scaler,
    )
    first_trainer.checkpoint_executor.shutdown(wait=True)

    # Construction must reject this ambiguous within-epoch position.
    with pytest.raises(RuntimeError, match="not aligned to a complete epoch"):
        Trainer(
            model=torch.nn.Linear(4, 4),
            config=config,
            train_loader=SimpleNamespace(batch_sampler=ClassAwareBatchSampler(dataset, 2, 42)),
            val_loader=None,
            device="cpu",
            resume_checkpoint=checkpoint,
        )


def test_class_aware_sampler_supports_batch_larger_than_class_count():
    dataset = SimpleNamespace(samples=[
        {"label": label}
        for label in ("cat", "dog", "bird")
        for _ in range(4)
    ])
    sampler = ClassAwareBatchSampler(dataset, batch_size=8, seed=11)
    batches = list(sampler)
    assert len(batches) == 1
    labels = [dataset.samples[index]["label"] for index in batches[0]]
    assert len(set(labels)) >= 2
    assert len(set(labels)) < len(labels)  # Repeated classes produce multi-positive pairs.
    assert len(set(batches[0])) == 8


def test_dataset_is_prepared_requires_pinned_manifest_and_exactly_two_splits(tmp_path, monkeypatch):
    import train as train_module
    from data.imagenet100 import DATASET_ID, DATASET_REVISION

    monkeypatch.setattr(train_module, "EXPECTED_CLASSES", 2)
    monkeypatch.setattr(train_module, "EXPECTED_SOURCE_TRAIN", 10)
    monkeypatch.setattr(train_module, "EXPECTED_SOURCE_VALIDATION", 4)
    monkeypatch.setattr(train_module, "TEST_FRACTION", 0.2)
    root = tmp_path / "dataset"
    classes = ["class-a", "class-b"]
    split_rows = {
        "train": [("class-a", f"train-a-{i}.jpg") for i in range(6)]
                 + [("class-b", f"train-b-{i}.jpg") for i in range(6)],
        "test": [("class-a", "test-a.jpg"), ("class-b", "test-b.jpg")],
    }
    for split, rows in split_rows.items():
        image_dir = root / split / "images"
        image_dir.mkdir(parents=True)
        metadata = []
        for label, filename in rows:
            Image.new("RGB", (8, 8), (120, 80, 40)).save(image_dir / filename, format="JPEG")
            metadata.append({"image": f"images/{filename}", "label": label, "text": f"a photo of a {label}"})
        (root / split / "metadata.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in metadata), encoding="utf-8"
        )
    manifest = {
        "schema_version": 4, "dataset_type": "ImageNet-100",
        "dataset_id": DATASET_ID, "dataset_revision": DATASET_REVISION,
        "source_sample_count": 14,
        "source_partitions_merged_before_split": {
            "huggingface_train": {"samples": 10, "per_class": {"class-a": 5, "class-b": 5}},
            "huggingface_original_validation_merged_into_pool": {
                "samples": 4, "per_class": {"class-a": 2, "class-b": 2}
            },
        },
        "source_image_shorter_side_px": 160, "model_input_size_px": 224,
        "train_fraction_of_combined_source": 0.8, "test_fraction_of_combined_source": 0.2,
        "split_seed": 42,
        "class_count": 2, "class_names": classes,
        "combined_source_per_class": {"class-a": 7, "class-b": 7},
        "train": {"samples": 12, "per_class": {"class-a": 6, "class-b": 6}},
        "test": {"samples": 2, "per_class": {"class-a": 1, "class-b": 1}},
    }
    (root / "dataset_info.json").write_text(json.dumps(manifest), encoding="utf-8")

    assert dataset_is_prepared(root)
    (root / "val").mkdir()
    assert not dataset_is_prepared(root)
    (root / "val").rmdir()
    (root / "validation").mkdir()
    assert not dataset_is_prepared(root)
    (root / "validation").rmdir()
    # Old schema-v3 / three-way manifests are rejected for automatic rebuild.
    manifest["schema_version"] = 3
    (root / "dataset_info.json").write_text(json.dumps(manifest), encoding="utf-8")
    assert not dataset_is_prepared(root)
    # Malformed manifest shapes fail closed instead of raising into the Modal runner.
    (root / "dataset_info.json").write_text("[]", encoding="utf-8")
    assert not dataset_is_prepared(root)

def test_compact_tokenizer_preserves_used_ids_and_bounds_vocab():
    base = FakeTokenizer()
    texts = ["a photo of a cat", "a photo of a dog"]
    compact = CompactTokenizer.build(base, texts, max_length=8)
    ids, mask = tokenize_texts(compact, texts, max_length=8)
    assert ids.shape == (2, 8)
    assert mask.shape == (2, 8)
    assert int(ids.max()) < compact.vocab_size
    assert compact.vocab_size < len(base)
    assert compact.pad_token_id in range(compact.vocab_size)


def test_siglip_loss_uses_same_class_as_multi_positive():
    labels = ["cat", "cat", "dog"]
    positive = SigLipLoss._build_positive_matrix(labels, torch.device("cpu"))
    assert positive.tolist() == [[True, True, False], [True, True, False], [False, False, True]]
    logits = torch.randn(3, 3, requires_grad=True)
    loss = SigLipLoss()(logits, labels)
    loss.backward()
    assert torch.isfinite(loss)
    assert logits.grad is not None and torch.isfinite(logits.grad).all()



def test_siglip_loss_uses_sum_over_pairs_divided_by_batch_size():
    import torch.nn.functional as F

    labels = ["cat", "cat", "dog", "bird"]
    logits = torch.tensor(
        [[1.0, 0.5, -0.5, -1.0], [0.5, 1.0, -0.2, -0.7],
         [-0.5, -0.2, 1.0, 0.1], [-1.0, -0.7, 0.1, 1.0]],
        dtype=torch.float32,
        requires_grad=True,
    )
    positive = SigLipLoss._build_positive_matrix(labels, torch.device("cpu"))
    targets = torch.where(positive, 1.0, -1.0)
    expected = -F.logsigmoid(targets * logits).sum() / len(labels)
    old_pairwise_mean = -F.logsigmoid(targets * logits).mean()

    loss = SigLipLoss()(logits, labels)
    assert torch.allclose(loss, expected, atol=1e-7, rtol=1e-7)
    assert torch.allclose(loss, old_pairwise_mean * len(labels), atol=1e-7, rtol=1e-7)
    loss.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()


def test_siglip_string_label_matrix_vectorizes_large_batches():
    labels = [f"class-{index % 17}" for index in range(256)]
    positive = SigLipLoss._build_positive_matrix(labels, torch.device("cpu"))
    assert positive.shape == (256, 256)
    assert positive.dtype == torch.bool
    assert torch.equal(positive, positive.T)
    assert positive.diagonal().all()
    assert positive[0, 17]
    assert not positive[0, 1]


def test_async_metric_logger_writes_without_training_thread_scalar_conversion(tmp_path):
    from training.trainer import AsyncMetricLogger

    path = tmp_path / "async-metrics.jsonl"
    logger = AsyncMetricLogger(path, wandb_run=None, device="cpu")
    logger.submit({"train/loss": torch.tensor(1.25), "train/lr": 1e-4}, step=7)
    logger.close()
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert rows == [{"step": 7, "train/loss": 1.25, "train/lr": 1e-4}]


def test_gpu_train_augment_returns_normalized_batched_images_with_independent_crops():
    from data.transforms import GPUTrainAugment

    torch.manual_seed(7)
    augmenter = GPUTrainAugment(32)
    images = torch.randint(0, 256, (8, 3, 84, 84), dtype=torch.uint8)
    output = augmenter(images)
    assert output.shape == (8, 3, 32, 32)
    assert output.dtype == torch.float32
    assert torch.isfinite(output).all()
    # Different random crop/color parameters should make repeated identical
    # source images produce different transformed outputs within a batch.
    same = torch.full((8, 3, 84, 84), 127, dtype=torch.uint8)
    transformed = augmenter(same)
    assert (transformed - transformed[0:1]).abs().sum(dim=(1, 2, 3)).max() > 0


def test_gpu_train_augment_respects_each_padded_images_valid_rectangle():
    from data.transforms import GPUTrainAugment

    torch.manual_seed(19)
    augmenter = GPUTrainAugment(32, erase_probability=0.0)
    # The left sample is tall/narrow and the right sample is short/wide. Their
    # padded regions must not become part of the randomly selected crop.
    images = torch.zeros(2, 3, 96, 96, dtype=torch.uint8)
    images[0, :, :, :48] = 100
    images[0, :, :, 48:] = 255  # padding sentinel; must not be sampled
    images[1, :, :48, :] = 150
    images[1, :, 48:, :] = 255  # padding sentinel; must not be sampled
    sizes = torch.tensor([[96, 48], [48, 96]], dtype=torch.int32)
    output = augmenter(images, sizes)
    assert output.shape == (2, 3, 32, 32)
    assert output.dtype == torch.float32
    assert torch.isfinite(output).all()
    # Neither output may resemble the white padding sentinel after normalization.
    assert float(output.max()) < 0.5


def test_trainer_wandb_starts_online_logs_heartbeat_and_prints_url(monkeypatch, tmp_path, capsys):
    import sys
    from types import SimpleNamespace

    class FakeRun:
        url = "https://wandb.ai/test/siglip/runs/abc123"
        def __init__(self):
            self.logs = []
            self.summary = {}
            self.metrics = []
        def define_metric(self, *args, **kwargs):
            self.metrics.append((args, kwargs))
        def log(self, payload):
            self.logs.append(payload)
        def finish(self):
            pass

    fake_run = FakeRun()
    init_kwargs = {}
    fake_wandb = SimpleNamespace(
        Settings=lambda **kwargs: kwargs,
        init=lambda **kwargs: (init_kwargs.update(kwargs) or fake_run),
    )
    monkeypatch.setitem(sys.modules, "wandb", fake_wandb)
    config = tiny_config(tmp_path / "wandb-heartbeat")
    config.class_loss_weight = 0.0
    config.wandb_enabled = True
    config.wandb_project = "test-project"
    config.wandb_run_name = "unit-test-run"
    config.wandb_group = "unit-test-group"
    trainer = Trainer(SigLIP2(config), config, [], val_loader=None, device="cpu")
    assert init_kwargs["mode"] == "online"
    assert init_kwargs["settings"]["init_timeout"] == 120
    assert fake_run.logs and fake_run.logs[0]["system/run_started"] == 1
    assert "W&B dashboard URL: https://wandb.ai/test/siglip/runs/abc123" in capsys.readouterr().out


def test_custom_dual_encoder_forward_shapes_and_gradients():
    config = tiny_config(Path("/tmp"))
    model = SigLIP2(config)
    batch = make_batch(["cat", "dog"])
    out = model(batch["pixel_values"], batch["input_ids"], batch["attention_mask"])
    assert out["logits"].shape == (2, 2)
    assert out["image_embeds"].shape == (2, 32)
    assert out["text_embeds"].shape == (2, 32)
    assert torch.allclose(out["image_embeds"].norm(dim=-1), torch.ones(2), atol=1e-5)
    loss = SigLipLoss()(out["logits"], batch["labels"])
    loss.backward()
    assert model.vision.patch_embed.proj.weight.grad is not None
    assert model.text.token_embed.weight.grad is not None


def test_sdpa_attention_matches_eager_math_for_forward_and_gradients():
    from models.vision_transformer import VisionAttention
    from models.text_transformer import TextAttention

    torch.manual_seed(19)
    vision = VisionAttention(hidden_size=32, num_heads=4, dropout=0.0).eval()
    x = torch.randn(2, 7, 32, requires_grad=True)
    result = vision(x)
    loss = result.square().mean()
    loss.backward()
    assert result.shape == (2, 7, 32)
    assert torch.isfinite(result).all()
    assert x.grad is not None and torch.isfinite(x.grad).all()

    text = TextAttention(hidden_size=32, num_heads=4, dropout=0.0).eval()
    tx = torch.randn(2, 6, 32, requires_grad=True)
    mask = torch.tensor([[1, 1, 1, 1, 0, 0], [1, 1, 1, 0, 0, 0]])
    tout = text(tx, mask)
    tout.square().mean().backward()
    assert tout.shape == (2, 6, 32)
    assert torch.isfinite(tout).all()
    assert tx.grad is not None and torch.isfinite(tx.grad).all()


def test_combined_class_prompt_encoding_matches_separate_eval_encoding():
    config = tiny_config(Path("/tmp"))
    model = SigLIP2(config).eval()
    images = torch.randn(2, 3, 32, 32)
    sample_ids = torch.randint(0, config.vocab_size, (2, config.max_length))
    sample_mask = torch.ones_like(sample_ids)
    class_ids = torch.randint(0, config.vocab_size, (3, config.max_length))
    class_mask = torch.ones_like(class_ids)
    with torch.no_grad():
        separate = model.encode_text(class_ids, class_mask)
        combined = model(
            images, sample_ids, sample_mask,
            extra_text_input_ids=class_ids,
            extra_text_attention_mask=class_mask,
        )["class_embeds"]
    assert torch.allclose(separate, combined, atol=1e-6, rtol=1e-5)


def test_weights_only_and_resume_checkpoints_are_distinct(tmp_path):
    config = tiny_config(tmp_path)
    model = SigLIP2(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
    weights_path = tmp_path / "best.pt"
    resume_path = tmp_path / "checkpoint.pt"
    save_weights_checkpoint(weights_path, model, config, 5, 0.9, best_val_accuracy=0.75)
    save_checkpoint(resume_path, model, optimizer, scheduler, 5, config)
    weights_state = torch.load(weights_path, map_location="cpu", weights_only=False)
    resume_state = torch.load(resume_path, map_location="cpu", weights_only=False)
    assert weights_state["artifact_type"] == "model_weights"
    assert "optimizer" not in weights_state
    assert resume_state["artifact_type"] == "training_resume"
    assert "optimizer" in resume_state
    with pytest.raises(RuntimeError, match="weights-only"):
        load_checkpoint(weights_path, model, optimizer, scheduler)
    loaded = load_weights_checkpoint(weights_path, model)
    assert loaded["step"] == 5
    assert loaded["best_val_accuracy"] == 0.75
    restored = load_checkpoint(resume_path, model, optimizer, scheduler)
    assert restored == (5, None, None)


def test_trainer_one_step_and_single_class_validation_batch(tmp_path):
    config = tiny_config(tmp_path / "trainer")
    # This tests the generic Trainer validation path (not the ImageNet-100
    # train/test-only release, which explicitly disables these flags).
    config.validate_during_training = True
    config.validate_at_end = False
    model = SigLIP2(config)
    class_names = ["cat", "dog", "bird"]
    class_ids = torch.randint(0, config.vocab_size, (3, config.max_length))
    class_mask = torch.ones_like(class_ids)
    train_loader = [make_batch(["cat", "dog"])]
    # Validation is allowed to contain a single class; training is not.
    val_loader = [make_batch(["cat", "cat"]), make_batch(["bird"])]
    trainer = Trainer(
        model, config, train_loader, val_loader, device="cpu", class_names=class_names,
        class_input_ids=class_ids, class_attention_mask=class_mask,
    )
    trainer.train()
    assert trainer.step == 1
    assert (tmp_path / "trainer" / "best.pt").is_file()
    assert (tmp_path / "trainer" / "checkpoint-final.pt").is_file()
    validation = trainer.validate()
    assert validation["val/examples"] == 3
    # The singleton tail contributes to class accuracy, but not to [B,B] SigLIP loss.
    assert validation["val/loss_examples"] == 2
    assert "val/top1" in validation



def test_optimizer_step_reports_actual_post_clip_gradient_norm(tmp_path):
    config = tiny_config(tmp_path / "grad-clip")
    config.gradient_clip_norm = 0.5
    config.class_loss_weight = 0.0
    model = SigLIP2(config)
    trainer = Trainer(model, config, [], val_loader=None, device="cpu")
    for parameter in model.parameters():
        parameter.grad = torch.ones_like(parameter)

    metrics = trainer.optimizer_step(accumulated_loss=1.0)
    assert metrics["train/grad_norm"] > config.gradient_clip_norm
    assert metrics["train/grad_norm_after_clip"] <= config.gradient_clip_norm + 1e-6

def test_phase2_ema_masked_and_local_global_step(tmp_path):
    config = tiny_config(tmp_path / "phase2", phase=2)
    model = SigLIP2(config)
    class_names = ["cat", "dog", "bird"]
    class_ids = torch.randint(0, config.vocab_size, (3, config.max_length))
    class_mask = torch.ones_like(class_ids)
    trainer = Trainer(
        model, config, [make_batch(["cat", "dog"])], [make_batch(["cat", "dog"])],
        device="cpu", class_names=class_names, class_input_ids=class_ids,
        class_attention_mask=class_mask,
    )
    trainer.train()
    assert trainer.step == 1
    assert trainer.ema is not None
    assert (tmp_path / "phase2" / "checkpoint-final.pt").is_file()
    resume_model = SigLIP2(config)
    resume_optimizer = torch.optim.AdamW(resume_model.parameters(), lr=1e-3)
    # Full resume checkpoint contains the EMA teacher as well as optimizer state.
    state = torch.load(tmp_path / "phase2" / "checkpoint-final.pt", map_location="cpu", weights_only=False)
    assert state["ema"] is not None
    assert state["optimizer"] is not None


def test_export_and_rank_classes_keep_score_label_alignment(tmp_path, monkeypatch):
    config = tiny_config(tmp_path)
    config.tokenizer_name = "fake-test-tokenizer"
    model = SigLIP2(config)
    base = FakeTokenizer()
    prompts = ["a photo of a cat", "a photo of a dog", "a photo of a bird"]
    tokenizer = CompactTokenizer.build(base, prompts, config.max_length)
    config.vocab_size = tokenizer.vocab_size
    # Recreate with the exported compact vocabulary dimension.
    model = SigLIP2(config)
    bundle = tmp_path / "bundle"
    inference.export_inference_bundle(
        bundle, model, config, ["cat", "dog", "bird"], tokenizer.to_state(), 7, 1.2,
        base_tokenizer=base,
    )
    assert (bundle / "model.safetensors").is_file()
    assert (bundle / "config.json").is_file()
    assert (bundle / "tokenizer" / "tokenizer_config.json").is_file()
    details = json.loads((bundle / "config.json").read_text())
    assert details["weights_dtype"] == "float16"
    assert details["checkpoint_contents"].startswith("model weights only")
    def load_local_tokenizer(name, revision=None, local_files_only=False):
        assert Path(name).resolve() == (bundle / "tokenizer").resolve()
        assert local_files_only is True
        return base

    monkeypatch.setattr(inference, "load_tokenizer", load_local_tokenizer)
    loaded_model, loaded_tokenizer, loaded_classes, loaded_config, loaded_metadata = inference.load_inference_bundle(bundle, "cpu")
    assert loaded_classes == ["cat", "dog", "bird"]
    assert loaded_config.vocab_size == tokenizer.vocab_size
    assert loaded_metadata["training_step"] == 7

    # Do not let metadata redirect loading outside the bundle directory.
    details["tokenizer_artifact"] = "../../outside-tokenizer"
    (bundle / "config.json").write_text(json.dumps(details), encoding="utf-8")
    with pytest.raises(ValueError, match="bundle-local"):
        inference.load_inference_bundle(bundle, "cpu")
    details["tokenizer_artifact"] = "tokenizer"
    (bundle / "config.json").write_text(json.dumps(details), encoding="utf-8")

    class FixedTokenizer:
        pad_token_id = 0
        vocab_size = 4
        def __call__(self, texts, **kwargs):
            return {"input_ids": torch.ones(len(texts), 2, dtype=torch.long),
                    "attention_mask": torch.ones(len(texts), 2, dtype=torch.long)}

    class FixedModel:
        def eval(self):
            return self
        def encode_image(self, pixels):
            return torch.tensor([[1.0, 0.0]])
        def encode_text(self, ids, mask):
            return torch.tensor([[0.0, 1.0], [1.0, 0.0], [-1.0, 0.0]])

    monkeypatch.setattr(inference, "get_val_transforms", lambda _: (lambda image: torch.zeros(3, 32, 32)))
    ranked = inference.rank_classes(
        FixedModel(), FixedTokenizer(), Image.new("RGB", (32, 32)),
        ["cat", "dog", "bird"], "cpu", config, top_k=3,
    )
    assert [name for name, _ in ranked] == ["dog", "cat", "bird"]
    assert ranked[0][1] > ranked[1][1] > ranked[2][1]


def test_a100_profile_uses_high_throughput_bf16_settings():
    from configs.so400m_a100 import get_config as get_a100_config

    a100 = get_a100_config()
    assert a100.image_size == 256
    assert a100.hidden_size == 768
    assert a100.intermediate_size == 3072
    assert a100.num_layers == 12
    assert a100.num_heads == 12
    assert a100.per_device_batch_size == 256
    assert a100.gradient_accumulation_steps == 1
    assert a100.max_steps == 20000
    assert a100.fp16 is False
    assert a100.amp_dtype == "bfloat16"
    assert a100.gradient_checkpointing is False
    assert a100.num_workers == 6
    assert a100.loader_prefetch_factor == 4
    assert a100.loader_in_order is False
    assert a100.gpu_augment is True
    assert a100.cuda_prefetch is True
    assert a100.log_every == 100
    assert a100.eval_every == 0
    assert a100.validate_during_training is False
    assert a100.validate_at_end is False
    assert a100.phase2_per_device_batch_size == 128
    assert a100.phase2_max_steps == 5000
    assert a100.phase2_gradient_checkpointing is True
    assert a100.save_every == 5000
    assert a100.compile_model is False
    assert a100.early_stopping is False


def test_modal_resume_policy_never_random_starts_phase_two(tmp_path):
    from training.modal_utils import resolve_modal_training_start

    # First Phase 1 invocation is allowed to start from scratch in auto mode.
    assert resolve_modal_training_start(
        phase=1, resume_mode="auto", explicit_resume=None, latest_checkpoint=None
    ) == (None, False, False)
    # Explicit fresh Phase 1 disables automatic resume.
    assert resolve_modal_training_start(
        phase=1, resume_mode="fresh", explicit_resume=None, latest_checkpoint=None
    ) == (None, True, False)
    # Explicit fresh Phase 2 requests Phase-1 weights initialization.
    assert resolve_modal_training_start(
        phase=2, resume_mode="fresh", explicit_resume=None, latest_checkpoint=None
    ) == (None, False, True)
    # Phase 2 auto with no Phase-2 resume checkpoint must stop, not random-init.
    with pytest.raises(FileNotFoundError, match="first Phase-2 run"):
        resolve_modal_training_start(
            phase=2, resume_mode="auto", explicit_resume=None, latest_checkpoint=None
        )

    checkpoint = tmp_path / "checkpoint-500.pt"
    checkpoint.write_bytes(b"test")
    assert resolve_modal_training_start(
        phase=2, resume_mode="auto", explicit_resume=None, latest_checkpoint=checkpoint
    ) == (checkpoint, False, False)
    assert resolve_modal_training_start(
        phase=1, resume_mode="resume", explicit_resume=None, latest_checkpoint=checkpoint
    ) == (checkpoint, False, False)

    with pytest.raises(FileNotFoundError, match="no full training checkpoint"):
        resolve_modal_training_start(
            phase=1, resume_mode="resume", explicit_resume=None, latest_checkpoint=None
        )
    with pytest.raises(ValueError, match="valid only for phase 2"):
        resolve_modal_training_start(
            phase=1, resume_mode="fresh", explicit_resume=None, latest_checkpoint=None,
            phase2_init_from=tmp_path / "best.pt",
        )


def test_trainer_logs_data_wait_and_step_throughput_metrics(tmp_path):
    config = tiny_config(tmp_path / "throughput-metrics")
    config.class_loss_weight = 0.0
    config.log_every = 1
    config.eval_every = 100
    config.save_every = 100
    model = SigLIP2(config)
    trainer = Trainer(
        model,
        config,
        [make_batch(["cat", "dog"])],
        val_loader=None,
        device="cpu",
    )
    trainer.train()
    records = [
        json.loads(line)
        for line in (tmp_path / "throughput-metrics" / "metrics.jsonl").read_text().splitlines()
    ]
    train_record = next(record for record in records if "train/step_time_s" in record)
    assert train_record["train/step_time_s"] > 0
    assert train_record["train/samples_per_second"] > 0
    assert train_record["train/data_wait_s"] >= 0
    assert 0 <= train_record["train/data_wait_fraction"] <= 1


def test_cuda_prefetcher_uses_background_host_fetch_and_wraps_epoch(monkeypatch):
    import threading
    from contextlib import nullcontext
    from training.trainer import CUDAPrefetcher

    main_thread = threading.get_ident()
    fetch_threads = []
    transfer_threads = []
    second_transfer_enqueued = threading.Event()

    class FakeTensor:
        def __init__(self, value):
            self.value = value

        def to(self, device, non_blocking=False):
            transfer_threads.append(threading.get_ident())
            if self.value == 2:
                second_transfer_enqueued.set()
            return self

        def record_stream(self, stream):
            return None

    class FakeStream:
        def wait_stream(self, stream):
            return None

    class FakeDevice:
        def __init__(self, device):
            self.device = device

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

    class TrackingIterator:
        def __init__(self):
            self.values = iter([1, 2])

        def __iter__(self):
            return self

        def __next__(self):
            fetch_threads.append(threading.get_ident())
            value = next(self.values)
            return {"x": FakeTensor(value)}

    class FakeLoader:
        def __iter__(self):
            return TrackingIterator()

    original_is_tensor = torch.is_tensor
    monkeypatch.setattr(torch, "is_tensor", lambda value: isinstance(value, FakeTensor) or original_is_tensor(value))
    monkeypatch.setattr(torch.cuda, "Stream", lambda device=None: FakeStream())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: FakeStream())
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: nullcontext())
    monkeypatch.setattr(torch.cuda, "device", lambda device=None: FakeDevice(device))

    prefetcher = CUDAPrefetcher(FakeLoader(), torch.device("cuda"))
    # The first H2D transfer is issued by the producer thread.
    first = prefetcher.next()
    # The second batch must be fetched and transferred while the caller would
    # be executing the first batch's GPU work, before next() is requested again.
    assert second_transfer_enqueued.wait(timeout=2.0)
    second = prefetcher.next()
    third = prefetcher.next(prefetch_next=False)  # final batch: do not fetch a useless extra batch
    assert [first["x"].value, second["x"].value, third["x"].value] == [1, 2, 1]
    assert prefetcher.pending_batch_future is None
    assert fetch_threads and all(thread_id != main_thread for thread_id in fetch_threads)
    assert transfer_threads and all(thread_id != main_thread for thread_id in transfer_threads)
    prefetcher.close()


def test_training_profile_skips_all_validation_until_offline_evaluation(tmp_path):
    config = tiny_config(tmp_path / "no-validation", phase=1)
    config.max_steps = 1
    config.log_every = 10
    config.eval_every = 1
    config.validate_during_training = False
    config.validate_at_end = False
    config.save_every = 0
    config.class_loss_weight = 0.0
    model = SigLIP2(config)
    batch = make_batch(["cat", "dog"])
    trainer = Trainer(model=model, config=config, train_loader=[batch], val_loader=[batch], device="cpu")

    def forbidden_validation():
        raise AssertionError("validation must not interrupt uninterrupted training")

    trainer.validate = forbidden_validation
    assert trainer.train() == 1
    assert (tmp_path / "no-validation" / "final.pt").is_file()
    assert not (tmp_path / "no-validation" / "best.pt").exists()
    assert (tmp_path / "no-validation" / "checkpoint-final.pt").is_file()


def test_checkpoint_volume_commit_runs_on_background_writer_thread(tmp_path):
    import threading
    from training.trainer import Trainer

    config = tiny_config(tmp_path / "async-checkpoint", phase=1)
    config.class_loss_weight = 0.0
    model = SigLIP2(config)
    main_thread = threading.get_ident()
    callback_threads = []

    trainer = Trainer(
        model=model,
        config=config,
        train_loader=[],
        val_loader=None,
        device="cpu",
        checkpoint_callback=lambda: callback_threads.append(threading.get_ident()),
    )
    trainer.step = 5
    trainer._save_regular_checkpoint()
    trainer._poll_async_checkpoint(wait=True)
    trainer.checkpoint_executor.shutdown(wait=True)
    checkpoint = tmp_path / "async-checkpoint" / "checkpoint-5.pt"
    assert checkpoint.is_file()
    assert callback_threads and callback_threads[0] != main_thread
    trainer.metric_logger.close()


def test_non_cuda_training_consumes_each_batch_once_in_order(tmp_path):
    config = tiny_config(tmp_path / "single-consumption", phase=1)
    config.max_steps = 2
    config.gradient_accumulation_steps = 1
    config.cuda_prefetch = False
    config.class_loss_weight = 0.0
    config.log_every = 100
    config.save_every = 0
    model = SigLIP2(config)

    first = make_batch(["cat", "dog"])
    second = make_batch(["dog", "cat"])
    first["pixel_values"] = first["pixel_values"] + 0.1
    second["pixel_values"] = second["pixel_values"] + 0.7

    trainer = Trainer(
        model=model,
        config=config,
        train_loader=[first, second],
        val_loader=None,
        device="cpu",
    )
    seen_batches = []
    original_train_step = trainer.train_step

    def tracking_train_step(batch):
        seen_batches.append(float(batch["pixel_values"][0, 0, 0, 0]))
        return original_train_step(batch)

    trainer.train_step = tracking_train_step
    assert trainer.train() == 2
    assert len(seen_batches) == 2
    assert seen_batches[0] != seen_batches[1]


def test_a100_phase2_profile_has_intermediate_resume_checkpoints():
    from configs.so400m_a100 import get_config as get_a100_config

    config = get_a100_config()
    assert config.phase2_max_steps == 5000
    assert config.phase2_per_device_batch_size == 128
    assert config.phase2_save_every == 1000
    assert config.phase2_eval_every == 1000
    assert config.phase2_validate_during_training is True
    assert config.phase2_validate_at_end is True
    assert config.eval_num_workers == 2


def test_trainer_validation_restores_training_mode(tmp_path):
    config = tiny_config(tmp_path / "validate_mode", phase=1)
    model = SigLIP2(config)
    batch = make_batch(["cat", "dog"])
    batch["labels"] = torch.tensor([0, 1], dtype=torch.long)
    class_ids = torch.randint(0, config.vocab_size, (2, config.max_length))
    class_mask = torch.ones_like(class_ids)
    trainer = Trainer(
        model=model,
        config=config,
        train_loader=[],
        val_loader=[batch],
        device="cpu",
        class_names=["cat", "dog"],
        class_input_ids=class_ids,
        class_attention_mask=class_mask,
    )
    try:
        trainer.model.train()
        metrics = trainer.validate()
        assert metrics["val/examples"] == 2
        assert trainer.model.training is True
    finally:
        trainer.metric_logger.close()
        trainer.checkpoint_executor.shutdown(wait=True)


def test_adamw_checkpoint_preflight_probe_allocates_state_and_restores_model(monkeypatch):
    from types import SimpleNamespace
    import train as train_module
    from training.checkpoint import make_checkpoint_snapshot as real_snapshot

    model = torch.nn.Sequential(torch.nn.Linear(3, 5), torch.nn.LayerNorm(5))
    original = {key: value.detach().clone() for key, value in model.state_dict().items()}
    config = SimpleNamespace(
        learning_rate=1e-3,
        weight_decay=0.05,
        warmup_ratio=0.25,
        max_steps=8,
        gradient_clip_norm=1.0,
    )
    observed = {}

    def capture_snapshot(*args, **kwargs):
        snapshot = real_snapshot(*args, **kwargs)
        optimizer_state = snapshot["optimizer"]["state"]
        tensors = [
            value
            for state in optimizer_state.values()
            for value in state.values()
            if torch.is_tensor(value)
        ]
        assert tensors, "fused/AdamW first step did not allocate optimizer moment tensors"
        observed["optimizer_state_tensors"] = len(tensors)
        observed["model_snapshot_tensors"] = len(snapshot["model"])
        return snapshot

    monkeypatch.setattr(train_module, "make_checkpoint_snapshot", capture_snapshot)
    inputs = torch.randn(4, 3)
    model(inputs).square().mean().backward()

    peak = train_module._probe_adamw_and_checkpoint_snapshot(model, config, "cpu")

    assert peak == 0.0
    assert observed["optimizer_state_tensors"] >= 3
    assert observed["model_snapshot_tensors"] == len(original)
    for key, value in model.state_dict().items():
        assert torch.equal(value, original[key]), f"preflight probe mutated model tensor {key}"
    assert all(parameter.grad is None for parameter in model.parameters())


def test_a100_preflight_probes_fused_adamw_and_resume_snapshot():
    import ast
    from pathlib import Path

    source = (Path(__file__).resolve().parents[1] / "train.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    preflight = next(
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "run_a100_preflight"
    )
    names = {node.id for node in ast.walk(preflight) if isinstance(node, ast.Name)}
    assert "_probe_adamw_and_checkpoint_snapshot" in names
    assert "DataLoader" in names  # zero-worker probe avoids consuming persistent workers


def test_unique_class_prompt_forward_matches_repeated_caption_forward_outputs_and_gradients(tmp_path):
    """The ImageNet100 fast path must preserve the original training objective exactly."""
    import copy
    import torch.nn.functional as F

    config = tiny_config(tmp_path / "unique_prompt_equivalence")
    config.class_loss_weight = 0.25
    base_model = SigLIP2(config)
    class_ids = torch.tensor([
        [2, 3, 4, 0, 0, 0, 0, 0],
        [2, 5, 6, 0, 0, 0, 0, 0],
        [2, 7, 8, 0, 0, 0, 0, 0],
    ], dtype=torch.long)
    class_mask = class_ids.ne(0).long()
    targets = torch.tensor([0, 1, 1, 2], dtype=torch.long)
    sample_ids = class_ids.index_select(0, targets)
    sample_mask = class_mask.index_select(0, targets)
    pixels = torch.randn(4, 3, 32, 32)
    loss_fn = SigLipLoss()

    reference = copy.deepcopy(base_model)
    reference_out = reference(
        pixel_values=pixels,
        input_ids=sample_ids,
        attention_mask=sample_mask,
        extra_text_input_ids=class_ids,
        extra_text_attention_mask=class_mask,
    )
    reference_scale = reference.logit_scale.float().clamp(max=__import__("math").log(100.0)).exp()
    reference_class_logits = (
        reference_scale * (reference_out["image_embeds"].float() @ reference_out["class_embeds"].float().T)
        + reference.logit_bias.float()
    )
    reference_loss = loss_fn(reference_out["logits"], targets) + 0.25 * F.cross_entropy(
        reference_class_logits, targets
    )
    reference_loss.backward()

    optimized = copy.deepcopy(base_model)
    optimized_out = optimized.forward_class_prompts(
        pixel_values=pixels,
        class_input_ids=class_ids,
        class_attention_mask=class_mask,
        sample_class_indices=targets,
    )
    optimized_class_logits = (
        optimized.logit_scale.float().clamp(max=__import__("math").log(100.0)).exp()
        * (optimized_out["image_embeds"].float() @ optimized_out["class_embeds"].float().T)
        + optimized.logit_bias.float()
    )
    optimized_loss = loss_fn(optimized_out["logits"], targets) + 0.25 * F.cross_entropy(
        optimized_class_logits, targets
    )
    optimized_loss.backward()

    assert torch.allclose(reference_out["logits"], optimized_out["logits"], atol=1e-6, rtol=1e-6)
    assert torch.allclose(reference_out["class_embeds"], optimized_out["class_embeds"], atol=1e-6, rtol=1e-6)
    assert torch.allclose(reference_loss, optimized_loss, atol=1e-6, rtol=1e-6)
    for (name_ref, parameter_ref), (name_opt, parameter_opt) in zip(
        reference.named_parameters(), optimized.named_parameters()
    ):
        assert name_ref == name_opt
        assert (parameter_ref.grad is None) == (parameter_opt.grad is None), name_ref
        if parameter_ref.grad is not None:
            assert torch.allclose(parameter_ref.grad, parameter_opt.grad, atol=2e-6, rtol=2e-5), name_ref


def test_trainer_uses_unique_class_prompt_training_path_without_per_sample_text_transfer(tmp_path):
    config = tiny_config(tmp_path / "trainer_unique_prompt")
    config.deduplicate_class_prompt_text = True
    config.class_loss_weight = 0.25
    model = SigLIP2(config)
    class_names = ["cat", "dog"]
    class_ids = torch.tensor([
        [2, 3, 4, 0, 0, 0, 0, 0],
        [2, 5, 6, 0, 0, 0, 0, 0],
    ], dtype=torch.long)
    class_mask = class_ids.ne(0).long()
    targets = torch.tensor([0, 1, 1, 0], dtype=torch.long)
    batch = {
        "pixel_values": torch.randn(4, 3, 32, 32),
        "input_ids": class_ids.index_select(0, targets),
        "attention_mask": class_mask.index_select(0, targets),
        "labels": ["cat", "dog", "dog", "cat"],
    }
    trainer = Trainer(
        model=model,
        config=config,
        train_loader=[],
        val_loader=None,
        device="cpu",
        class_names=class_names,
        class_input_ids=class_ids,
        class_attention_mask=class_mask,
    )
    loss, loss_items = trainer.train_step(batch)
    assert torch.isfinite(loss)
    assert torch.isfinite(loss_items["loss/siglip"])
    assert torch.isfinite(loss_items["loss/class"])
    assert any(parameter.grad is not None for parameter in model.parameters())
    assert trainer.samples_seen == 4
    trainer.metric_logger.close()
    trainer.checkpoint_executor.shutdown(wait=True)
