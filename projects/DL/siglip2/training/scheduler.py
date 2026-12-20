import math

from torch.optim.lr_scheduler import LambdaLR


def get_cosine_schedule_with_warmup(
    optimizer,
    num_warmup_steps: int,
    num_training_steps: int,
    last_epoch: int = -1,
):
    if num_training_steps <= 0:
        raise ValueError("num_training_steps must be greater than zero.")

    if num_warmup_steps < 0:
        raise ValueError("num_warmup_steps must not be negative.")

    def lr_lambda(current_step: int):
        if current_step < num_warmup_steps:
            return float(current_step) / float(
                max(
                    1,
                    num_warmup_steps,
                )
            )

        progress = float(current_step - num_warmup_steps) / float(
            max(
                1,
                num_training_steps - num_warmup_steps,
            )
        )

        progress = min(
            max(progress, 0.0),
            1.0,
        )

        return max(
            0.0,
            0.5 * (1.0 + math.cos(math.pi * progress)),
        )

    return LambdaLR(
        optimizer,
        lr_lambda,
        last_epoch,
    )
