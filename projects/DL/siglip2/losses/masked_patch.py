import torch
import torch.nn as nn
import torch.nn.functional as F

class MaskedPatchLoss(nn.Module):

    def __init__(self):
        super().__init__()


    def forward(self, student_features: torch.Tensor, teacher_features: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        teacher_features = teacher_features.detach()
        student_features = F.normalize(student_features, dim=-1)
        teacher_features = F.normalize(teacher_features, dim=-1)
        diff = (student_features - teacher_features) ** 2
        diff = diff.mean(dim=-1)
        mask = mask.float()
        loss = (diff * mask).sum() / (mask.sum() + 1e-6)

        return loss


