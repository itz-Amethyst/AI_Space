from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .so400m import So400mA10Config


PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass
class So400mA100Config(So400mA10Config):
    """High-throughput custom dual-encoder profile for one A100-40GB.

    The model is still initialized from random weights. BF16, fused AdamW,
    SDPA, a larger true contrastive batch, and no Phase-1 activation checkpointing
    are chosen to use the A100 efficiently. Phase 2 has its own smaller batch
    and activation-checkpointing policy because it runs EMA and auxiliary views.
    """

    variant: str = "siglip_custom_a100_768x12_256_bf16"

    image_size: int = 256
    patch_size: int = 16
    hidden_size: int = 768
    intermediate_size: int = 3072
    num_layers: int = 12
    num_heads: int = 12
    projection_size: int = 768
    pool_heads: int = 12

    # A true [256,256] matrix supplies 65,536 image/text comparisons per update.
    per_device_batch_size: int = 256
    gradient_accumulation_steps: int = 1
    learning_rate: float = 8e-5
    max_steps: int = 20000
    warmup_ratio: float = 0.05
    weight_decay: float = 0.05
    gradient_clip_norm: float = 1.0
    class_loss_weight: float = 0.25

    # The local/global auxiliary objective adds several vision passes. Use a
    # smaller real batch and recomputation to remain safely within 40 GB.
    phase2_per_device_batch_size: int = 128
    phase2_max_steps: int = 5000
    phase2_learning_rate: float = 1e-5
    phase2_gradient_checkpointing: bool = True
    # Phase 2 is shorter than Phase 1. Save and validate at 1k-step
    # milestones so interrupted runs resume cleanly and best.pt is selected
    # by held-out classification performance rather than training loss.
    phase2_save_every: int = 1000
    phase2_eval_every: int = 1000
    phase2_validate_during_training: bool = True
    phase2_validate_at_end: bool = True
    eval_num_workers: int = 2
    student_local_views: int = 2

    fp16: bool = False
    amp_dtype: str = "bfloat16"
    gradient_checkpointing: bool = False

    # JPEG decoding remains on worker processes; all random crop/flip/color
    # transforms are batched on the GPU and the next H2D batch is prefetched on
    # a dedicated CUDA stream.
    num_workers: int = 6
    loader_prefetch_factor: int = 4
    loader_in_order: bool = False
    gpu_augment: bool = True
    cuda_prefetch: bool = True
    log_every: int = 100
    # Training is intentionally uninterrupted. Run evaluate.py separately
    # after training, rather than inserting full 10k-image validation passes.
    eval_every: int = 0
    validate_during_training: bool = False
    validate_at_end: bool = False
    save_every: int = 5000
    keep_last_checkpoints: int = 2
    early_stopping: bool = False

    # Eager PyTorch is the production default: avoid multi-minute JIT/CUDA-graph
    # warm-up on a small host allocation. torch.compile remains an explicit opt-in.
    compile_model: bool = False
    profile_steps: int = 0

    output_dir: str = str(PROJECT_ROOT / "outputs" / "siglip_custom_a100")
    inference_output_dir: str = str(PROJECT_ROOT / "outputs" / "siglip_custom_a100" / "inference")


def get_config() -> So400mA100Config:
    return So400mA100Config()
