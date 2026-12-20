from __future__ import annotations

import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from losses.siglip import SigLipLoss
from models.siglip2 import SigLIP2


def main():
    parser = argparse.ArgumentParser(description="Fast synthetic forward/backward smoke test; does not download data or train a checkpoint.")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    args = parser.parse_args()
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS requested but unavailable")

    config = SimpleNamespace(
        image_size=64, patch_size=16, hidden_size=128, intermediate_size=512,
        num_layers=2, num_heads=4, attention_dropout=0.0, layer_norm_eps=1e-6,
        gradient_checkpointing=False, vocab_size=64, max_length=16,
        projection_size=128, pool_heads=4, logit_scale_init=10.0, logit_bias_init=-10.0,
    )
    model = SigLIP2(config).to(device).train()
    images = torch.randn(4, 3, 64, 64, device=device)
    token_ids = torch.randint(0, config.vocab_size, (4, config.max_length), device=device)
    attention_mask = torch.ones_like(token_ids)
    labels = ["class-a", "class-b", "class-c", "class-d"]
    outputs = model(images, token_ids, attention_mask)
    loss = SigLipLoss()(outputs["logits"], labels)
    loss.backward()

    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    print(f"device: {device}")
    print(f"similarity matrix: {tuple(outputs['logits'].shape)}")
    print(f"image embeddings: {tuple(outputs['image_embeds'].shape)}")
    print(f"text embeddings: {tuple(outputs['text_embeds'].shape)}")
    print(f"SigLIP loss: {float(loss.detach()):.6f}")
    print(f"trainable parameters: {trainable:,}")
    print(f"finite loss and gradients: {bool(torch.isfinite(loss)) and all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())}")


if __name__ == "__main__":
    main()
