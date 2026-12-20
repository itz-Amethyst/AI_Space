from __future__ import annotations

import json

import torch

from evaluation.zero_shot import evaluate_class_prompts


class _IdentityPromptModel:
    def eval(self):
        return self

    def encode_text(self, input_ids, attention_mask):
        return torch.eye(2, dtype=torch.float32, device=input_ids.device)

    def encode_image(self, pixel_values):
        return pixel_values.float()


def test_evaluator_accepts_integer_class_ids_and_writes_per_image_predictions(tmp_path):
    model = _IdentityPromptModel()
    batch = {
        "pixel_values": torch.tensor(
            [[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]], dtype=torch.float32
        ),
        "labels": torch.tensor([0, 1, 1], dtype=torch.long),
    }
    prediction_path = tmp_path / "per_image_predictions.jsonl"
    metrics = evaluate_class_prompts(
        model,
        [batch],
        torch.zeros(2, 1, dtype=torch.long),
        torch.ones(2, 1, dtype=torch.long),
        ["class_a", "class_b"],
        {"class_a": 0, "class_b": 1},
        "cpu",
        sample_paths=["a.jpg", "b.jpg", "c.jpg"],
        predictions_path=prediction_path,
        print_examples=0,
    )

    assert metrics["num_examples"] == 3
    assert metrics["top1_accuracy"] == (2 / 3)
    assert metrics["top5_accuracy"] == 1.0
    rows = [json.loads(line) for line in prediction_path.read_text().splitlines()]
    assert len(rows) == 3
    assert rows[0]["image"] == "a.jpg"
    assert rows[0]["ground_truth"] == "class_a"
    assert rows[0]["top_predictions"][0]["class"] == "class_a"
    assert rows[2]["top1_correct"] is False
    assert rows[2]["top5_correct"] is True


def test_evaluator_remains_compatible_with_string_labels():
    model = _IdentityPromptModel()
    batch = {
        "pixel_values": torch.tensor([[0.0, 1.0]], dtype=torch.float32),
        "labels": ["class_b"],
    }
    metrics = evaluate_class_prompts(
        model,
        [batch],
        torch.zeros(2, 1, dtype=torch.long),
        torch.ones(2, 1, dtype=torch.long),
        ["class_a", "class_b"],
        {"class_a": 0, "class_b": 1},
        "cpu",
    )
    assert metrics["top1_accuracy"] == 1.0
    assert metrics["top5_accuracy"] == 1.0
