from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import torch


@torch.inference_mode()
def evaluate_class_prompts(
    model,
    data_loader,
    class_input_ids: torch.Tensor,
    class_attention_mask: torch.Tensor,
    class_names: list[str],
    class_to_index: dict[str, int],
    device: torch.device | str,
    *,
    sample_paths: Sequence[str | Path] | None = None,
    predictions_path: str | Path | None = None,
    print_examples: int = 0,
) -> dict:
    """Evaluate class-prompt ranking and optionally persist per-image top-k rows.

    Batch labels may be the integer class IDs emitted by this project's
    DataCollator or string class names from compatible external datasets.
    Scores are cosine similarities, not calibrated probabilities.
    """
    if not class_names or len(class_names) != len(set(class_names)):
        raise ValueError("class_names must be non-empty and unique")
    if set(class_to_index) != set(class_names):
        raise ValueError("class_to_index must contain exactly the supplied classes")
    if print_examples < 0:
        raise ValueError("print_examples must be >= 0")

    device = torch.device(device)
    model.eval()
    class_input_ids = class_input_ids.to(device)
    class_attention_mask = class_attention_mask.to(device)
    class_embeddings = model.encode_text(class_input_ids, class_attention_mask)

    count = 0
    correct_top1 = 0
    correct_top5 = 0
    pair_correct = 0
    pair_total = 0
    per_class_total = torch.zeros(len(class_names), dtype=torch.long)
    per_class_correct = torch.zeros(len(class_names), dtype=torch.long)
    confusion = torch.zeros(len(class_names), len(class_names), dtype=torch.long)
    top_k = min(5, len(class_names))

    prediction_handle = None
    if predictions_path is not None:
        prediction_path = Path(predictions_path)
        prediction_path.parent.mkdir(parents=True, exist_ok=True)
        prediction_handle = prediction_path.open("w", encoding="utf-8")

    try:
        for batch in data_loader:
            pixels = batch["pixel_values"].to(device, non_blocking=True)
            raw_labels = batch["labels"]

            if torch.is_tensor(raw_labels):
                targets = raw_labels.to(device=device, dtype=torch.long, non_blocking=True)
                if targets.ndim != 1:
                    raise ValueError(f"Expected 1-D integer labels, got {tuple(targets.shape)}")
                target_ids = targets.detach().cpu().tolist()
                if any(index < 0 or index >= len(class_names) for index in target_ids):
                    raise ValueError("Validation batch contains an integer class ID outside class_names")
                labels = [class_names[index] for index in target_ids]
            else:
                labels = [str(label) for label in raw_labels]
                unknown = sorted(set(labels).difference(class_to_index))
                if unknown:
                    raise ValueError(f"Validation labels absent from class list: {unknown[:5]}")
                target_ids = [class_to_index[label] for label in labels]
                targets = torch.tensor(target_ids, dtype=torch.long, device=device)

            image_embeddings = model.encode_image(pixels)
            scores = image_embeddings.float() @ class_embeddings.float().T
            top_values, top_indices = scores.topk(top_k, dim=-1)
            predictions = top_indices[:, 0]
            top1_flags = predictions.eq(targets)
            top5_flags = top_indices.eq(targets[:, None]).any(dim=1)

            correct_top1 += int(top1_flags.sum().item())
            correct_top5 += int(top5_flags.sum().item())
            true_scores = scores.gather(1, targets[:, None])
            negative_mask = torch.ones_like(scores, dtype=torch.bool)
            negative_mask.scatter_(1, targets[:, None], False)
            pair_correct += int(((true_scores > scores) & negative_mask).sum().item())
            pair_total += int(negative_mask.sum().item())

            predictions_cpu = predictions.detach().cpu().tolist()
            top_indices_cpu = top_indices.detach().cpu().tolist()
            top_values_cpu = top_values.detach().float().cpu().tolist()
            top1_flags_cpu = top1_flags.detach().cpu().tolist()
            top5_flags_cpu = top5_flags.detach().cpu().tolist()

            for i, (target_id, predicted_id) in enumerate(zip(target_ids, predictions_cpu)):
                per_class_total[target_id] += 1
                per_class_correct[target_id] += int(predicted_id == target_id)
                confusion[target_id, predicted_id] += 1

                sample_index = count + i
                image_path = (
                    str(sample_paths[sample_index])
                    if sample_paths is not None and sample_index < len(sample_paths)
                    else f"sample_{sample_index:06d}"
                )
                top_predictions = [
                    {
                        "rank": rank + 1,
                        "class": class_names[class_id],
                        "cosine_similarity": float(score),
                    }
                    for rank, (class_id, score) in enumerate(zip(top_indices_cpu[i], top_values_cpu[i]))
                ]
                record = {
                    "index": sample_index,
                    "image": image_path,
                    "ground_truth": class_names[target_id],
                    "top1_correct": bool(top1_flags_cpu[i]),
                    "top5_correct": bool(top5_flags_cpu[i]),
                    "top_predictions": top_predictions,
                }
                if prediction_handle is not None:
                    prediction_handle.write(json.dumps(record, ensure_ascii=False) + "\n")

                if sample_index < print_examples:
                    ranking = ", ".join(
                        f"{item['rank']}:{item['class']} ({item['cosine_similarity']:.4f})"
                        for item in top_predictions
                    )
                    print(
                        f"[sample {sample_index + 1}] truth={class_names[target_id]!r} | "
                        f"top1={class_names[predicted_id]!r} hit={bool(top1_flags_cpu[i])} | "
                        f"top5_hit={bool(top5_flags_cpu[i])} | {ranking} | image={image_path}"
                    )

            count += len(labels)
            if count % 1000 < len(labels) or count == len(sample_paths or []):
                print(f"Evaluation progress: {count:,} examples processed")
    finally:
        if prediction_handle is not None:
            prediction_handle.close()

    if count == 0:
        raise RuntimeError("The evaluation DataLoader yielded no examples")
    if sample_paths is not None and count != len(sample_paths):
        raise ValueError(
            f"Evaluated {count} examples but received {len(sample_paths)} sample paths; "
            "dataset ordering/length is inconsistent"
        )

    per_class = {}
    for index, class_name in enumerate(class_names):
        total = int(per_class_total[index])
        per_class[class_name] = {
            "correct": int(per_class_correct[index]),
            "total": total,
            "accuracy": (int(per_class_correct[index]) / total) if total else None,
        }

    most_common_confusions = {}
    for index, class_name in enumerate(class_names):
        row = confusion[index].clone()
        row[index] = 0
        wrong_total = int(row.sum())
        if wrong_total:
            top_wrong = int(row.argmax())
            most_common_confusions[class_name] = {
                "predicted_as": class_names[top_wrong],
                "count": int(row[top_wrong]),
                "all_wrong_predictions": wrong_total,
            }

    return {
        "num_examples": count,
        "num_classes": len(class_names),
        "class_coverage": int((per_class_total > 0).sum()),
        "top1_accuracy": correct_top1 / count,
        "top5_accuracy": correct_top5 / count,
        "pairwise_true_prompt_beats_other_class_prompts": pair_correct / max(pair_total, 1),
        "pairwise_comparisons": pair_total,
        "per_class": per_class,
        "confusion_matrix": confusion.tolist(),
        "most_common_confusions": most_common_confusions,
    }
