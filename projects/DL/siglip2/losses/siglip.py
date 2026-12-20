from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


class SigLipLoss(nn.Module):
    """Pairwise sigmoid loss with optional same-class positive pairs."""

    def __init__(self, positive_scale: float = 1.0, negative_scale: float = 1.0):
        super().__init__()
        if positive_scale <= 0 or negative_scale <= 0:
            raise ValueError("positive_scale and negative_scale must be > 0")
        self.positive_scale = float(positive_scale)
        self.negative_scale = float(negative_scale)

    @staticmethod
    def _build_positive_matrix(labels, device: torch.device) -> torch.Tensor:
        if torch.is_tensor(labels):
            if labels.ndim != 1:
                raise ValueError(f"Tensor labels must have shape [B], got {tuple(labels.shape)}")
            labels = labels.to(device=device)
            return labels[:, None].eq(labels[None, :])
        if not isinstance(labels, Sequence) or isinstance(labels, (str, bytes)):
            raise TypeError("labels must be a 1-D tensor, list, or tuple")
        if not labels:
            raise ValueError("labels cannot be empty")
        # Encode string labels in O(B) Python work, then build the O(B^2)
        # equality matrix with a single tensor operation. The old nested
        # Python comprehension did B^2 interpreter comparisons per batch.
        label_to_id: dict[object, int] = {}
        encoded = []
        for label in labels:
            try:
                class_id = label_to_id.get(label)
            except TypeError as exc:
                raise TypeError("Every label must be hashable") from exc
            if class_id is None:
                class_id = len(label_to_id)
                label_to_id[label] = class_id
            encoded.append(class_id)
        encoded_tensor = torch.tensor(encoded, dtype=torch.long, device=device)
        return encoded_tensor[:, None].eq(encoded_tensor[None, :])

    def forward(self, logits: torch.Tensor, labels=None) -> torch.Tensor:
        if logits.ndim != 2 or logits.shape[0] != logits.shape[1]:
            raise ValueError(f"SigLIP logits must be square [B,B], got {tuple(logits.shape)}")
        batch_size = logits.shape[0]
        if batch_size < 2:
            raise ValueError(
                "A physical SigLIP batch of at least 2 is required; gradient accumulation "
                "does not create in-batch negatives."
            )
        if labels is None:
            positive = torch.eye(batch_size, dtype=torch.bool, device=logits.device)
        else:
            positive = self._build_positive_matrix(labels, logits.device)
            if positive.shape != logits.shape:
                raise ValueError(f"Label matrix {tuple(positive.shape)} does not match logits {tuple(logits.shape)}")
            # Validation batches may legitimately contain a single class. The
            # training sampler separately guarantees at least one negative class.

        target = torch.where(
            positive,
            torch.as_tensor(self.positive_scale, dtype=logits.dtype, device=logits.device),
            torch.as_tensor(-self.negative_scale, dtype=logits.dtype, device=logits.device),
        )
        # SigLIP's canonical batch reduction is sum over all B×B pair losses,
        # divided by B (not by B²). Averaging every matrix cell silently
        # shrinks the contrastive objective and its gradients by a factor B.
        loss = -F.logsigmoid(target * logits.float()).sum() / batch_size
        # The production CUDA loop deliberately performs no finite-value
        # verification kernel per microbatch. CPU/debug runs retain the eager
        # check; full numerical diagnostics belong in the offline test path.
        if loss.device.type != "cuda" and not bool(torch.isfinite(loss)):
            raise FloatingPointError("SigLipLoss produced a non-finite value")
        return loss
