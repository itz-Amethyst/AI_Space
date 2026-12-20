from __future__ import annotations

import json

import pytest

from training.wandb_utils import flatten_wandb_metrics, resolve_wandb_run_id


def _resolve(path, *, resume=False, project="siglip-mini-imagenet", entity=None, phase=1):
    return resolve_wandb_run_id(
        path,
        resume_existing=resume,
        project=project,
        entity=entity,
        name=f"experiment-phase{phase}",
        group="experiment",
        phase=phase,
    )


def test_fresh_wandb_run_creates_metadata(tmp_path):
    run_id, reused = _resolve(tmp_path)
    metadata = json.loads((tmp_path / "wandb_run.json").read_text())

    assert len(run_id) == 8
    assert not reused
    assert metadata["run_id"] == run_id
    assert metadata["project"] == "siglip-mini-imagenet"
    assert metadata["phase"] == 1


def test_resume_reuses_persisted_wandb_run_id(tmp_path):
    first_id, first_reused = _resolve(tmp_path)
    second_id, second_reused = _resolve(tmp_path, resume=True)

    assert not first_reused
    assert second_reused
    assert second_id == first_id


def test_fresh_run_rotates_wandb_id(tmp_path):
    first_id, _ = _resolve(tmp_path)
    second_id, reused = _resolve(tmp_path, resume=False)

    assert not reused
    assert second_id != first_id


def test_resume_without_metadata_starts_new_wandb_run(tmp_path):
    run_id, reused = _resolve(tmp_path, resume=True)

    assert len(run_id) == 8
    assert not reused
    assert (tmp_path / "wandb_run.json").is_file()


def test_resume_refuses_project_or_phase_mismatch(tmp_path):
    _resolve(tmp_path)
    with pytest.raises(RuntimeError, match="does not match"):
        _resolve(tmp_path, resume=True, project="another-project")
    with pytest.raises(RuntimeError, match="does not match"):
        _resolve(tmp_path, resume=True, phase=2)


def test_corrupt_wandb_metadata_fails_closed(tmp_path):
    (tmp_path / "wandb_run.json").write_text("{broken", encoding="utf-8")
    with pytest.raises(RuntimeError, match="Cannot read W&B run metadata"):
        _resolve(tmp_path, resume=True)


def test_wandb_metric_flattening_logs_scalars_and_per_class_accuracy():
    metrics = {
        "step": 500,
        "train/loss": 1.25,
        "val/top1": 0.42,
        "val/per_class_accuracy": {
            "golden retriever": 0.7,
            "red-fox": 0.5,
            "missing class": None,
        },
        "not_finite": float("nan"),
        "not_scalar": [1, 2, 3],
    }

    result = flatten_wandb_metrics(metrics)

    assert result["step"] == 500
    assert result["train/loss"] == 1.25
    assert result["val/top1"] == 0.42
    assert result["val/per_class_accuracy/golden_retriever"] == 0.7
    assert result["val/per_class_accuracy/red_fox"] == 0.5
    assert result["val/macro_top1"] == pytest.approx(0.6)
    assert "val/per_class_accuracy/missing_class" not in result
    assert "not_finite" not in result
    assert "not_scalar" not in result


def test_resume_refuses_changed_group_or_run_name(tmp_path):
    _resolve(tmp_path)
    with pytest.raises(RuntimeError, match="does not match"):
        resolve_wandb_run_id(
            tmp_path, resume_existing=True, project="siglip-mini-imagenet", entity=None,
            name="renamed-run", group="experiment", phase=1,
        )
    with pytest.raises(RuntimeError, match="does not match"):
        resolve_wandb_run_id(
            tmp_path, resume_existing=True, project="siglip-mini-imagenet", entity=None,
            name="experiment-phase1", group="another-group", phase=1,
        )


def test_trainer_initializes_and_logs_to_wandb_with_persistent_run_id(tmp_path, monkeypatch):
    import sys
    import types
    from types import SimpleNamespace

    import torch

    from training.trainer import Trainer

    class FakeRun:
        def __init__(self):
            self.logs = []
            self.definitions = []
            self.summary = {}
            self.finished = False
            self.url = "https://wandb.ai/test-project/unit-test/runs/fake-run-id"

        def define_metric(self, *args, **kwargs):
            self.definitions.append((args, kwargs))

        def log(self, payload):
            self.logs.append(payload)

        def finish(self):
            self.finished = True

    fake_run = FakeRun()
    init_calls = []

    def fake_init(**kwargs):
        init_calls.append(kwargs)
        return fake_run

    monkeypatch.setitem(
        sys.modules,
        "wandb",
        types.SimpleNamespace(init=fake_init, Settings=lambda **kwargs: kwargs),
    )
    config = SimpleNamespace(
        phase=1,
        amp_dtype="none",
        learning_rate=1e-3,
        weight_decay=0.01,
        warmup_ratio=0.1,
        max_steps=10,
        per_device_batch_size=2,
        gradient_accumulation_steps=1,
        class_loss_weight=0.0,
        output_dir=str(tmp_path),
        wandb_enabled=True,
        wandb_project="siglip-mini-imagenet",
        wandb_entity=None,
        wandb_run_name="unit-test-phase1",
        wandb_group="unit-test",
    )
    callback_calls = []
    trainer = Trainer(
        model=torch.nn.Linear(2, 2),
        config=config,
        train_loader=[],
        val_loader=None,
        device="cpu",
        checkpoint_callback=lambda: callback_calls.append("commit"),
    )

    trainer._log_metrics({
        "train/loss": 1.2,
        "val/per_class_accuracy": {"golden retriever": 0.5, "red fox": 0.25},
    }, step=7)

    assert init_calls[0]["resume"] == "allow"
    assert init_calls[0]["mode"] == "online"
    assert init_calls[0]["settings"]["init_timeout"] == 120
    assert init_calls[0]["id"] == json.loads((tmp_path / "wandb_run.json").read_text())["run_id"]
    assert init_calls[0]["group"] == "unit-test"
    assert callback_calls == ["commit"]
    assert fake_run.logs[0]["system/run_started"] == 1
    assert fake_run.logs[-1]["step"] == 7
    assert fake_run.logs[-1]["train/loss"] == 1.2
    assert fake_run.logs[-1]["val/per_class_accuracy/golden_retriever"] == 0.5
    assert fake_run.logs[-1]["val/macro_top1"] == pytest.approx(0.375)
