import copy

import torch
import torch.nn as nn


class EMAModel:
    """Keep a non-trainable teacher as an exponential average of a student."""

    def __init__(self, model: nn.Module, decay: float = 0.996):
        if not 0.0 <= decay < 1.0:
            raise ValueError("EMA decay must be in [0,1).")

        self.decay = float(decay)
        self.teacher = copy.deepcopy(model).eval()
        for parameter in self.teacher.parameters():
            parameter.requires_grad_(False)

    @torch.no_grad()
    def update(self, student: nn.Module) -> None:
        teacher_parameters = dict(self.teacher.named_parameters())
        student_parameters = dict(student.named_parameters())
        if teacher_parameters.keys() != student_parameters.keys():
            raise RuntimeError("EMA teacher/student parameter structures differ")

        for name, teacher_parameter in teacher_parameters.items():
            teacher_parameter.lerp_(student_parameters[name].detach(), 1.0 - self.decay)

        teacher_buffers = dict(self.teacher.named_buffers())
        student_buffers = dict(student.named_buffers())
        if teacher_buffers.keys() != student_buffers.keys():
            raise RuntimeError("EMA teacher/student buffer structures differ")
        for name, teacher_buffer in teacher_buffers.items():
            teacher_buffer.copy_(student_buffers[name].detach())
        self.teacher.eval()

    def state_dict(self) -> dict[str, torch.Tensor]:
        return {
            name: value.detach().cpu()
            for name, value in self.teacher.state_dict().items()
        }

    def load_state_dict(self, state_dict: dict[str, torch.Tensor]) -> None:
        self.teacher.load_state_dict(state_dict, strict=True)
        self.teacher.eval()
