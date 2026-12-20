from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .so400m import So400mA10Config

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass
class ImageNet100A100Config(So400mA10Config):
    """Six-hour, single-A100 recipe for a custom from-scratch SigLIP2-style model.

    Vision tower shape follows the ViT-B/16 family used by Google SigLIP2
    (768 width, 12 layers, 12 heads). The complete custom dual encoder is
    approximately 188M parameters because it also contains a separately
    trainable 12-layer text tower and projection/pooling components. It is not
    Google's released checkpoint or an exact official SigLIP2 reproduction.
    """

    variant: str = "siglip2_inspired_vit_b16_imagenet100_scratch"

    image_size: int = 224
    patch_size: int = 16
    hidden_size: int = 768
    intermediate_size: int = 3072
    num_layers: int = 12
    num_heads: int = 12
    projection_size: int = 768
    pool_heads: int = 12
    max_length: int = 32
    tokenizer_name: str = "google/siglip2-so400m-patch16-256"
    tokenizer_revision: str = "61a29e5f8a43ba69b3cbbfdd326c9789f29c225d"

    # The encoders, token embeddings, pooling and projections are initialized
    # randomly. Only the tokenizer vocabulary/tokenization rules are reused.
    per_device_batch_size: int = 256
    gradient_accumulation_steps: int = 1
    learning_rate: float = 8e-5
    max_steps: int = 1  # replaced from the verified training-set length at runtime
    epochs: int = 80
    warmup_ratio: float = 0.05
    weight_decay: float = 0.05
    gradient_clip_norm: float = 1.0
    class_loss_weight: float = 0.25

    fp16: bool = False
    amp_dtype: str = "bfloat16"
    gradient_checkpointing: bool = False

    # Decode JPEGs with torchvision's C++ backend in DataLoader workers, then
    # move raw uint8 batches to CUDA and perform all stochastic augmentation on
    # the A100. This removes the PIL/RandAugment CPU bottleneck.
    gpu_augment: bool = True
    gpu_augmentation_profile: str = "gpu_valid_crop_flip_color_erasing_v2"
    # Dataset text is exactly the matching class prompt. Encode 100 unique
    # class prompts once per step rather than B repeated copies plus 100 extras.
    deduplicate_class_prompt_text: bool = True
    augmentation_profile: str = "imagenet100_randaugment_erasing_v1"  # CPU fallback only
    cuda_prefetch: bool = True
    num_workers: int = 8
    loader_prefetch_factor: int = 2
    loader_in_order: bool = False

    log_every: int = 50
    eval_every: int = 0  # deliberately unused: this release has no validation split
    validate_during_training: bool = False
    validate_at_end: bool = False
    save_every: int = 0  # computed as every 5 epochs after the sampler is built
    keep_last_checkpoints: int = 2
    # Full checkpoints are written only at five-epoch boundaries. Derive the
    # sampler epoch from the restored optimizer step to avoid replaying epoch 0.
    resume_sampler_epoch_from_step: bool = True
    early_stopping: bool = False

    # Leave enough of the six-hour allocation for final checkpointing, export,
    # W&B flush, held-out test evaluation and Volume commit.
    max_training_seconds: int = 5 * 60 * 60 + 10 * 60
    preflight_enabled: bool = True

    # Do not activate local/global, masked-patch or EMA objectives for this
    # baseline. They are more expensive and not needed for the closed-set target.
    phase2_per_device_batch_size: int = 128
    phase2_max_steps: int = 5000
    phase2_learning_rate: float = 1e-5
    phase2_gradient_checkpointing: bool = True
    phase2_save_every: int = 1000
    phase2_eval_every: int = 1000
    phase2_validate_during_training: bool = False
    phase2_validate_at_end: bool = False
    student_local_views: int = 2

    wandb_enabled: bool = True
    wandb_project: str = "siglip2-imagenet100-from-scratch"
    wandb_entity: str | None = None
    wandb_run_name: str | None = None
    wandb_group: str | None = None

    seed: int = 42
    output_dir: str = str(PROJECT_ROOT / "outputs" / "siglip2-imagenet100-scratch-a100")
    dataset_root: str = str(PROJECT_ROOT / "dataset")
    train_data_path: str = str(PROJECT_ROOT / "dataset" / "train")
    test_data_path: str = str(PROJECT_ROOT / "dataset" / "test")
    val_data_path: str = ""  # intentionally unused in the two-way ImageNet-100 release
    inference_output_dir: str = str(PROJECT_ROOT / "outputs" / "siglip2-imagenet100-scratch-a100" / "inference")

    # Keep eager execution as the safe default; profile data-wait and CUDA
    # throughput first. torch.compile remains an explicit opt-in.
    compile_model: bool = False
    profile_steps: int = 0


def get_config() -> ImageNet100A100Config:
    return ImageNet100A100Config()
