import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


Tensor = torch.Tensor


def gelu_tanh(x: Tensor) -> Tensor:
    return F.gelu(x, approximate="tanh")


class VisionAttention(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        dropout: float = 0.0,
    ):
        super().__init__()

        if hidden_size % num_heads != 0:
            raise ValueError("hidden_size must be divisible by num_heads")

        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.scale = self.head_dim**-0.5

        self.qkv = nn.Linear(
            hidden_size,
            3 * hidden_size,
            bias=True,
        )

        self.proj = nn.Linear(
            hidden_size,
            hidden_size,
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor, return_attention: bool = False):
        batch_size, num_tokens, hidden_size = x.shape

        qkv = (
            self.qkv(x)
            .reshape(
                batch_size,
                num_tokens,
                3,
                self.num_heads,
                self.head_dim,
            )
            .permute(2, 0, 3, 1, 4)
        )

        q, k, v = qkv.unbind(0)

        # PyTorch SDPA selects the fastest supported backend (FlashAttention,
        # memory-efficient attention, or its math fallback) for this device/dtype.
        # Unlike the eager QK^T path, the fused CUDA kernels avoid materializing
        # the full [B, heads, tokens, tokens] attention matrix in global memory.
        attention_weights = None
        if return_attention:
            attention_weights = (
                torch.matmul(q.float(), k.float().transpose(-2, -1)) * self.scale
            )
            attention_weights = torch.softmax(attention_weights, dim=-1)

        attention_out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=self.dropout.p if self.training else 0.0,
        )

        x = attention_out.transpose(1, 2).reshape(
            batch_size,
            num_tokens,
            hidden_size,
        )

        output = self.proj(x)
        if return_attention:
            return output, attention_weights
        return output


class VisionMLP(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
    ):
        super().__init__()

        self.fc1 = nn.Linear(
            hidden_size,
            intermediate_size,
        )

        self.fc2 = nn.Linear(
            intermediate_size,
            hidden_size,
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.fc2(gelu_tanh(self.fc1(x)))


class VisionBlock(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        num_heads: int,
        attention_dropout: float = 0.0,
        layer_norm_eps: float = 1e-6,
    ):
        super().__init__()

        self.norm1 = nn.LayerNorm(
            hidden_size,
            eps=layer_norm_eps,
        )

        self.attn = VisionAttention(
            hidden_size,
            num_heads,
            attention_dropout,
        )

        self.norm2 = nn.LayerNorm(
            hidden_size,
            eps=layer_norm_eps,
        )

        self.mlp = VisionMLP(
            hidden_size,
            intermediate_size,
        )

    def forward(self, x: Tensor, return_attention: bool = False):
        attention_result = self.attn(self.norm1(x), return_attention=return_attention)
        if return_attention:
            attention_out, attention_weights = attention_result
        else:
            attention_out = attention_result
            attention_weights = None

        x = x + attention_out
        x = x + self.mlp(self.norm2(x))
        if return_attention:
            return x, attention_weights
        return x


class PatchEmbed(nn.Module):
    def __init__(
        self,
        image_size: int,
        patch_size: int,
        hidden_size: int,
        in_channels: int = 3,
    ):
        super().__init__()

        if image_size % patch_size != 0:
            raise ValueError("image_size must be divisible by patch_size")

        self.image_size = image_size
        self.patch_size = patch_size

        self.grid_size = image_size // patch_size

        self.num_patches = self.grid_size**2

        self.proj = nn.Conv2d(
            in_channels,
            hidden_size,
            kernel_size=patch_size,
            stride=patch_size,
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.proj(x).flatten(2).transpose(1, 2)


class VisionTransformer(nn.Module):
    def __init__(
        self,
        image_size: int = 224,
        patch_size: int = 16,
        hidden_size: int = 1152,
        intermediate_size: int = 4304,
        num_layers: int = 27,
        num_heads: int = 16,
        attention_dropout: float = 0.0,
        layer_norm_eps: float = 1e-6,
        gradient_checkpointing: bool = False,
    ):
        super().__init__()

        if image_size % patch_size != 0:
            raise ValueError("image_size must be divisible by patch_size")

        self.image_size = image_size
        self.patch_size = patch_size
        self.hidden_size = hidden_size
        self.gradient_checkpointing = gradient_checkpointing

        self.patch_embed = PatchEmbed(
            image_size=image_size,
            patch_size=patch_size,
            hidden_size=hidden_size,
        )

        self.num_patches = self.patch_embed.num_patches

        self.pos_embed = nn.Parameter(
            torch.zeros(
                1,
                self.num_patches,
                hidden_size,
            )
        )

        nn.init.trunc_normal_(
            self.pos_embed,
            std=0.02,
        )

        self.blocks = nn.ModuleList(
            [
                VisionBlock(
                    hidden_size=hidden_size,
                    intermediate_size=intermediate_size,
                    num_heads=num_heads,
                    attention_dropout=attention_dropout,
                    layer_norm_eps=layer_norm_eps,
                )
                for _ in range(num_layers)
            ]
        )

        self.norm = nn.LayerNorm(
            hidden_size,
            eps=layer_norm_eps,
        )

    def forward(
        self,
        pixel_values: Tensor,
        mask: Tensor = None,
        return_attention: bool = False,
    ):

        if pixel_values.ndim != 4 or pixel_values.shape[1] != 3:
            raise ValueError(
                f"Expected pixel_values [B,3,H,W], got {tuple(pixel_values.shape)}"
            )
        height, width = pixel_values.shape[-2:]
        if height % self.patch_size or width % self.patch_size:
            raise ValueError(
                f"Input height/width must be divisible by patch_size={self.patch_size}; "
                f"got {height}x{width}."
            )
        grid_h, grid_w = height // self.patch_size, width // self.patch_size
        x = self.patch_embed(pixel_values)

        if (grid_h, grid_w) == (self.image_size // self.patch_size,) * 2:
            position_embeddings = self.pos_embed
        else:
            # Phase-2 local crops are intentionally half resolution. Interpolate
            # the learned global-grid positional embeddings instead of resizing
            # the local crops back to full resolution and doubling their cost.
            base_grid = self.image_size // self.patch_size
            position_grid = self.pos_embed.reshape(
                1, base_grid, base_grid, self.hidden_size
            ).permute(0, 3, 1, 2)
            position_grid = torch.nn.functional.interpolate(
                position_grid.float(),
                size=(grid_h, grid_w),
                mode="bicubic",
                align_corners=False,
            ).to(dtype=x.dtype)
            position_embeddings = position_grid.permute(0, 2, 3, 1).reshape(
                1, grid_h * grid_w, self.hidden_size
            )
        x = x + position_embeddings

        if mask is not None:
            if mask.shape != x.shape[:2]:
                raise ValueError(
                    f"Patch mask must have shape {tuple(x.shape[:2])}, got {tuple(mask.shape)}"
                )
            x = x * (1.0 - mask.unsqueeze(-1).to(x.dtype))

        last_attention = None
        last_index = len(self.blocks) - 1
        for index, block in enumerate(self.blocks):
            capture = return_attention and index == last_index
            if self.gradient_checkpointing and self.training and not capture:
                x = checkpoint(block, x, use_reentrant=False)
            elif capture:
                x, last_attention = block(x, return_attention=True)
            else:
                x = block(x)

        x = self.norm(x)
        if return_attention:
            if last_attention is None:
                raise RuntimeError(
                    "The final vision block did not produce attention weights"
                )
            return x, last_attention
        return x

    def get_num_patches(self) -> int:
        return self.num_patches
