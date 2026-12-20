from types import SimpleNamespace

import torch

from models.map_pooling import MAPPooling
from models.siglip2 import SigLIP2
from models.vision_transformer import VisionAttention, VisionTransformer


def test_vision_attention_returns_normalized_head_matrices_without_changing_default_api():
    torch.manual_seed(7)
    attention = VisionAttention(hidden_size=32, num_heads=4, dropout=0.0).eval()
    values = torch.randn(2, 11, 32)

    ordinary = attention(values)
    with_attention, weights = attention(values, return_attention=True)

    assert ordinary.shape == (2, 11, 32)
    assert weights.shape == (2, 4, 11, 11)
    assert torch.isfinite(weights).all()
    assert torch.allclose(weights.sum(dim=-1), torch.ones(2, 4, 11), atol=1e-6)
    assert torch.allclose(ordinary, with_attention, atol=1e-6, rtol=1e-6)


def test_vision_transformer_returns_last_block_attention_and_same_tokens():
    torch.manual_seed(11)
    vision = VisionTransformer(
        image_size=32,
        patch_size=8,
        hidden_size=32,
        intermediate_size=64,
        num_layers=3,
        num_heads=4,
        attention_dropout=0.0,
        gradient_checkpointing=False,
    ).eval()
    pixels = torch.randn(2, 3, 32, 32)

    ordinary = vision(pixels)
    attended, weights = vision(pixels, return_attention=True)

    assert ordinary.shape == (2, 16, 32)
    assert weights.shape == (2, 4, 16, 16)
    assert torch.allclose(ordinary, attended, atol=1e-6, rtol=1e-6)
    assert torch.allclose(weights.sum(dim=-1), torch.ones(2, 4, 16), atol=1e-6)


def test_map_pooling_returns_per_head_patch_weights():
    torch.manual_seed(13)
    pooling = MAPPooling(hidden_size=32, num_heads=4).eval()
    tokens = torch.randn(2, 16, 32)

    ordinary = pooling(tokens)
    attended, weights = pooling(tokens, return_attention=True)

    assert ordinary.shape == (2, 32)
    assert weights.shape == (2, 4, 16)
    assert torch.isfinite(weights).all()
    assert torch.allclose(weights.sum(dim=-1), torch.ones(2, 4), atol=1e-6)
    assert torch.allclose(ordinary, attended, atol=1e-5, rtol=1e-5)


def test_siglip_image_attention_api_preserves_embedding_and_returns_both_attention_types():
    torch.manual_seed(17)
    config = SimpleNamespace(
        image_size=32,
        patch_size=8,
        hidden_size=32,
        intermediate_size=64,
        num_layers=2,
        num_heads=4,
        attention_dropout=0.0,
        layer_norm_eps=1e-6,
        max_length=8,
        vocab_size=64,
        projection_size=32,
        pool_heads=4,
        logit_scale_init=10.0,
        logit_bias_init=-10.0,
        gradient_checkpointing=False,
    )
    model = SigLIP2(config).eval()
    pixels = torch.randn(1, 3, 32, 32)

    with torch.inference_mode():
        ordinary = model.encode_image(pixels)
        attended, transformer_attention, pooling_attention = model.encode_image_with_attention(pixels)

    assert attended.shape == (1, 32)
    assert transformer_attention.shape == (1, 4, 16, 16)
    assert pooling_attention.shape == (1, 4, 16)
    assert torch.allclose(ordinary, attended, atol=1e-5, rtol=1e-5)
