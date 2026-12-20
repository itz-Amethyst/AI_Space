from __future__ import annotations

import torch


@torch.inference_mode()
def compute_retrieval(
    model,
    dataloader,
    device,
    class_input_ids: torch.Tensor,
    class_attention_mask: torch.Tensor,
    class_names: list[str],
    class_to_index: dict[str, int],
    topk=(1, 5, 10),
) -> dict[str, float | int]:
    """Compute image-to-class-text retrieval for this custom dual encoder.

    The former helper targeted a Hugging Face ``SiglipModel`` and a processor;
    this project has its own image/text towers and saved compact tokenizer.
    Callers now provide the exact class-prompt token tensors used by training.
    """
    if not class_names or len(class_names) != len(set(class_names)):
        raise ValueError("class_names must be non-empty and unique")
    if set(class_to_index) != set(class_names):
        raise ValueError("class_to_index must contain exactly the supplied class names")
    if class_input_ids.ndim != 2 or class_attention_mask.shape != class_input_ids.shape:
        raise ValueError("class_input_ids and class_attention_mask must have shape [C,L]")
    if class_input_ids.shape[0] != len(class_names):
        raise ValueError("The number of tokenized class prompts must match class_names")
    topk = tuple(int(k) for k in topk)
    if not topk or any(k < 1 for k in topk):
        raise ValueError("topk must contain one or more positive integers")

    device = torch.device(device)
    model.eval()
    class_features = model.encode_text(class_input_ids.to(device), class_attention_mask.to(device)).float()
    counts = {int(k): 0 for k in topk}
    total = 0
    pairwise_correct = 0
    pairwise_total = 0

    for batch in dataloader:
        pixels = batch["pixel_values"].to(device, non_blocking=True)
        labels = list(batch["labels"])
        unknown = sorted(set(labels).difference(class_to_index))
        if unknown:
            raise ValueError(f"Dataset labels are absent from class list: {unknown[:5]}")

        image_features = model.encode_image(pixels).float()
        similarities = image_features @ class_features.T
        targets = torch.tensor([class_to_index[label] for label in labels], device=device)
        max_k = min(max((int(k) for k in topk), default=1), len(class_names))
        predictions = similarities.topk(max_k, dim=-1).indices
        total += len(labels)
        for k in topk:
            k = int(k)
            if k < 1:
                raise ValueError("All top-k values must be positive")
            counts[k] += int((predictions[:, :min(k, max_k)] == targets[:, None]).any(dim=1).sum())

        true_scores = similarities.gather(1, targets[:, None])
        negative_mask = torch.ones_like(similarities, dtype=torch.bool)
        negative_mask.scatter_(1, targets[:, None], False)
        pairwise_correct += int((true_scores > similarities)[negative_mask].sum())
        pairwise_total += int(negative_mask.sum())

    if total == 0:
        raise RuntimeError("Retrieval dataloader yielded no examples")
    result: dict[str, float | int] = {"num_examples": total, "num_classes": len(class_names)}
    for k in topk:
        result[f"i2t_R@{int(k)}"] = counts[int(k)] / total
    result["pairwise_true_prompt_beats_other_prompts"] = pairwise_correct / max(pairwise_total, 1)
    result["pairwise_comparisons"] = pairwise_total
    return result
