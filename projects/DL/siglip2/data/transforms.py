from __future__ import annotations

import math
import torch
from torchvision import transforms


IMAGENET_MEAN = (0.5, 0.5, 0.5)
IMAGENET_STD = (0.5, 0.5, 0.5)


def get_train_transforms(image_size: int = 224):
    """CPU/PIL training transform retained for local CPU-only training."""
    return transforms.Compose(
        [
            transforms.RandomResizedCrop(
                image_size,
                scale=(0.65, 1.0),
                ratio=(0.8, 1.25),
                interpolation=transforms.InterpolationMode.BICUBIC,
            ),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15, hue=0.03),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


class GPUTrainAugment(torch.nn.Module):
    """Fast per-image augmentation over a uint8 batch on the accelerator.

    ``images`` is a top-left-aligned padded uint8 canvas [B,3,H,W].
    ``image_sizes`` contains each image's valid (height,width) before padding.
    Crops are sampled only from each valid image rectangle, not from padding.
    Output is normalized float32 [B,3,image_size,image_size].

    The production path uses C++ JPEG decode in DataLoader workers and performs
    crop/flip/color/erasing on the GPU. This avoids applying PIL RandAugment and
    RandomErasing serially on CPU worker processes while keeping independent
    stochastic transforms per example.
    """

    def __init__(self, image_size: int, erase_probability: float = 0.15):
        super().__init__()
        self.image_size = int(image_size)
        self.erase_probability = float(erase_probability)
        if self.image_size < 1:
            raise ValueError("image_size must be positive")
        if not 0.0 <= self.erase_probability <= 1.0:
            raise ValueError("erase_probability must be in [0,1]")

    def forward(self, images: torch.Tensor, image_sizes: torch.Tensor | None = None) -> torch.Tensor:
        import torch.nn.functional as F

        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError(f"Expected batched RGB images [B,3,H,W], got {tuple(images.shape)}")
        if images.dtype != torch.uint8:
            raise TypeError(f"GPUTrainAugment expects uint8 input, got {images.dtype}")

        batch, channels, canvas_h, canvas_w = images.shape
        device = images.device
        if image_sizes is None:
            valid_h = torch.full((batch,), canvas_h, dtype=torch.long, device=device)
            valid_w = torch.full((batch,), canvas_w, dtype=torch.long, device=device)
        else:
            if image_sizes.shape != (batch, 2):
                raise ValueError(
                    f"image_sizes must have shape {(batch, 2)}, got {tuple(image_sizes.shape)}"
                )
            sizes = image_sizes.to(device=device, dtype=torch.long, non_blocking=True)
            valid_h = sizes[:, 0].clamp_(min=1, max=canvas_h)
            valid_w = sizes[:, 1].clamp_(min=1, max=canvas_w)

        # Convert only after H2D transfer. RandomResizedCrop samples independent
        # area/aspect/crop offsets for every example using the valid dimensions.
        x = images.to(dtype=torch.float32).div_(255.0)
        area = valid_h.to(torch.float32) * valid_w.to(torch.float32)
        scale = 0.65 + 0.35 * torch.rand(batch, device=device)
        log_ratio_min = math.log(0.75)
        log_ratio_max = math.log(1.3333333333)
        aspect = torch.exp(
            log_ratio_min + (log_ratio_max - log_ratio_min) * torch.rand(batch, device=device)
        )
        crop_w = torch.sqrt(scale * area * aspect).round().long().clamp_(min=1)
        crop_h = torch.sqrt(scale * area / aspect).round().long().clamp_(min=1)
        crop_w = torch.minimum(crop_w, valid_w)
        crop_h = torch.minimum(crop_h, valid_h)
        left = (
            torch.rand(batch, device=device)
            * (valid_w - crop_w + 1).clamp_min(1).to(torch.float32)
        ).floor().long()
        top = (
            torch.rand(batch, device=device)
            * (valid_h - crop_h + 1).clamp_min(1).to(torch.float32)
        ).floor().long()

        # affine_grid coordinates are relative to the padded batch canvas.
        theta = torch.zeros(batch, 2, 3, dtype=torch.float32, device=device)
        theta[:, 0, 0] = crop_w.to(torch.float32) / float(canvas_w)
        theta[:, 1, 1] = crop_h.to(torch.float32) / float(canvas_h)
        theta[:, 0, 2] = (2.0 * left.to(torch.float32) + crop_w.to(torch.float32)) / float(canvas_w) - 1.0
        theta[:, 1, 2] = (2.0 * top.to(torch.float32) + crop_h.to(torch.float32)) / float(canvas_h) - 1.0
        output_size = (batch, channels, self.image_size, self.image_size)
        grid = F.affine_grid(theta, output_size, align_corners=False)
        x = F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)

        # Independent horizontal flips and mild photometric jitter.
        flip = torch.rand(batch, device=device) < 0.5
        x = torch.where(flip[:, None, None, None], x.flip(-1), x)
        brightness = 0.85 + 0.30 * torch.rand(batch, 1, 1, 1, device=device)
        contrast = 0.85 + 0.30 * torch.rand(batch, 1, 1, 1, device=device)
        saturation = 0.85 + 0.30 * torch.rand(batch, 1, 1, 1, device=device)
        x = x * brightness
        mean = x.mean(dim=(1, 2, 3), keepdim=True)
        x = (x - mean) * contrast + mean
        gray = 0.2989 * x[:, 0:1] + 0.5870 * x[:, 1:2] + 0.1140 * x[:, 2:3]
        x = gray + saturation * (x - gray)
        x = x.clamp_(0.0, 1.0)

        # Batched RandomErasing: zero is the normalized channel mean after the
        # final normalization, so erased regions do not become bright blocks.
        if self.erase_probability > 0.0:
            output_h = output_w = self.image_size
            erase_enabled = torch.rand(batch, device=device) < self.erase_probability
            erase_area = (0.02 + 0.08 * torch.rand(batch, device=device)) * float(output_h * output_w)
            erase_ratio = torch.exp(
                math.log(0.3) + (math.log(3.3) - math.log(0.3)) * torch.rand(batch, device=device)
            )
            erase_w = torch.sqrt(erase_area * erase_ratio).round().long().clamp_(1, output_w)
            erase_h = torch.sqrt(erase_area / erase_ratio).round().long().clamp_(1, output_h)
            erase_left = (
                torch.rand(batch, device=device) * (output_w - erase_w + 1).clamp_min(1).float()
            ).floor().long()
            erase_top = (
                torch.rand(batch, device=device) * (output_h - erase_h + 1).clamp_min(1).float()
            ).floor().long()
            yy = torch.arange(output_h, device=device)[None, :, None]
            xx = torch.arange(output_w, device=device)[None, None, :]
            erase_mask = (
                erase_enabled[:, None, None]
                & (yy >= erase_top[:, None, None])
                & (yy < (erase_top + erase_h)[:, None, None])
                & (xx >= erase_left[:, None, None])
                & (xx < (erase_left + erase_w)[:, None, None])
            )
            x = x.masked_fill(erase_mask[:, None, :, :], 0.0)

        return (x - 0.5) / 0.5


def get_val_transforms(image_size: int = 224):
    # Used by the separate offline evaluation command, never in the training loop.
    return transforms.Compose(
        [
            transforms.Resize(image_size, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def get_imagenet100_train_transforms(image_size: int = 224):
    """Moderate, ordered ImageNet-100 augmentation for scratch ViT training.

    Order is deliberate:
      1. RandomResizedCrop: preserve object scale while avoiding extreme crops.
      2. HorizontalFlip: a standard label-preserving natural-image transform.
      3. RandAugment(2, 7): two moderate geometric/photometric operations.
      4. ToTensor + Normalize: convert to the model's [-1, 1] input range.
      5. RandomErasing: modest occlusion after normalization; value=0 is the
         normalized channel mean and therefore does not inject bright blocks.

    MixUp/CutMix are intentionally excluded: the current multi-positive
    SigLIP targets and hard class-prompt CE require a soft target matrix to
    support mixed labels correctly. Extra grayscale/blur/ColorJitter are also
    omitted in this first run to avoid stacking potentially destructive
    transformations on top of RandAugment.
    """
    return transforms.Compose(
        [
            transforms.RandomResizedCrop(
                image_size,
                scale=(0.65, 1.0),
                ratio=(0.75, 1.3333333333),
                interpolation=transforms.InterpolationMode.BICUBIC,
                antialias=True,
            ),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandAugment(
                num_ops=2,
                magnitude=7,
                interpolation=transforms.InterpolationMode.BILINEAR,
            ),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            transforms.RandomErasing(
                p=0.15,
                scale=(0.02, 0.10),
                ratio=(0.3, 3.3),
                value=0.0,
                inplace=False,
            ),
        ]
    )
