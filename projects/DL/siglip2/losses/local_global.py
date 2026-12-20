import torch
import torch.nn as nn
import torch.nn.functional as F

class LocalGlobalLoss(nn.Module):

    def __init__(self):
        super().__init__()

    def forward(self, student_local: torch.Tensor, teacher_global: torch.Tensor) -> torch.Tensor:
        student_local = F.normalize(student_local, dim=-1)
        teacher_global = F.normalize(teacher_global, dim=-1).detach()

        if student_local.dim() == 3:
            B, V, D = student_local.shape
            student_local = student_local.reshape(B * V, D)
            teacher_global = teacher_global.unsqueeze(1).expand(-1,V,-1).reshape(B * V, D)
        loss = 2 - 2 * (student_local * teacher_global).sum(dim=-1)

        return loss.mean()
