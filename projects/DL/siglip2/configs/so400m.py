from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass
class So400mA10Config:
    """Larger custom from-scratch profile for an A10-class GPU."""

    variant: str = "siglip_custom_a10_512x12_224"
    image_size: int = 224
    patch_size: int = 16
    hidden_size: int = 512
    intermediate_size: int = 2048
    num_layers: int = 12
    num_heads: int = 8
    activation: str = "gelu_pytorch_tanh"
    attention_dropout: float = 0.0
    layer_norm_eps: float = 1e-6

    max_length: int = 48
    vocab_size: int = 0
    tokenizer_name: str = "google/siglip2-so400m-patch16-256"
    tokenizer_revision: str = "61a29e5f8a43ba69b3cbbfdd326c9789f29c225d"

    projection_size: int = 512
    pool_heads: int = 8
    logit_scale_init: float = 10.0
    logit_bias_init: float = -10.0

    per_device_batch_size: int = 32
    gradient_accumulation_steps: int = 2
    learning_rate: float = 5e-5
    weight_decay: float = 0.05
    gradient_clip_norm: float = 1.0
    warmup_ratio: float = 0.05
    max_steps: int = 30000
    class_loss_weight: float = 0.25

    ema_decay: float = 0.996
    local_global_weight: float = 0.25
    masked_patch_weight: float = 0.0625
    mask_ratio: float = 0.5
    teacher_global_views: int = 1
    student_local_views: int = 2
    phase2_learning_rate: float = 3e-6
    phase: int = 1

    fp16: bool = True
    gradient_checkpointing: bool = True
    num_workers: int = 8
    seed: int = 42

    log_every: int = 50
    eval_every: int = 500
    save_every: int = 1000
    keep_last_checkpoints: int = 1
    early_stopping: bool = True
    early_stopping_patience: int = 10
    early_stopping_min_delta: float = 1e-4
    wandb_enabled: bool = False
    wandb_project: str = "siglip-mini-imagenet"
    wandb_entity: str | None = None
    wandb_run_name: str | None = None

    output_dir: str = str(PROJECT_ROOT / "outputs" / "siglip_custom_a10")
    dataset_root: str = str(PROJECT_ROOT / "dataset")
    train_data_path: str = str(PROJECT_ROOT / "dataset" / "train")
    val_data_path: str = str(PROJECT_ROOT / "dataset" / "val")
    inference_output_dir: str = str(PROJECT_ROOT / "outputs" / "siglip_custom_a10" / "inference")


def get_config() -> So400mA10Config:
    return So400mA10Config()
