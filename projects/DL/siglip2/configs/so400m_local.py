from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass
class So400mConfig:
    """Resource-conscious custom dual-encoder profile for a 4-GB GPU.

    This is a reduced SigLIP-style model trained from scratch. The tokenizer
    vocabulary is compacted at runtime to tokens used by the Mini-ImageNet
    class prompts; ``vocab_size`` is overwritten before model construction.
    """

    variant: str = "siglip_custom_local_384x6_128"
    image_size: int = 128
    patch_size: int = 16
    hidden_size: int = 384
    intermediate_size: int = 1536
    num_layers: int = 6
    num_heads: int = 6
    activation: str = "gelu_pytorch_tanh"
    attention_dropout: float = 0.0
    layer_norm_eps: float = 1e-6

    max_length: int = 32
    vocab_size: int = 0  # Set from the compact tokenizer before model creation.
    tokenizer_name: str = "google/siglip2-so400m-patch16-256"
    tokenizer_revision: str = "61a29e5f8a43ba69b3cbbfdd326c9789f29c225d"

    projection_size: int = 384
    pool_heads: int = 6
    logit_scale_init: float = 10.0  # Actual multiplicative scale is 10.
    logit_bias_init: float = -10.0

    # Physical batch size creates the [B,B] SigLIP matrix.
    per_device_batch_size: int = 4
    gradient_accumulation_steps: int = 4
    learning_rate: float = 2e-4
    weight_decay: float = 0.05
    gradient_clip_norm: float = 1.0
    warmup_ratio: float = 0.05
    max_steps: int = 15000
    class_loss_weight: float = 0.25

    # Phase 2 remains optional and starts from Phase-1 best weights.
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
    num_workers: int = 2
    seed: int = 42

    log_every: int = 25
    eval_every: int = 500
    save_every: int = 1000
    keep_last_checkpoints: int = 1
    # Run the complete local budget by default; short plateaus in top-1 can
    # occur while a randomly initialized model is still learning.
    early_stopping: bool = False
    early_stopping_patience: int = 20
    early_stopping_min_delta: float = 1e-4
    wandb_enabled: bool = False
    wandb_project: str = "siglip-mini-imagenet"
    wandb_entity: str | None = None
    wandb_run_name: str | None = None

    output_dir: str = str(PROJECT_ROOT / "outputs" / "siglip_custom_local")
    dataset_root: str = str(PROJECT_ROOT / "dataset")
    train_data_path: str = str(PROJECT_ROOT / "dataset" / "train")
    val_data_path: str = str(PROJECT_ROOT / "dataset" / "val")
    inference_output_dir: str = str(PROJECT_ROOT / "outputs" / "siglip_custom_local" / "inference")


def get_config() -> So400mConfig:
    return So400mConfig()
