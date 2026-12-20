import torch
import torch.nn as nn


class MAPPooling(nn.Module):
    """Pool a sequence of tokens with a learned query and multi-head attention."""

    def __init__(self, hidden_size: int, num_heads: int, layer_norm_eps: float = 1e-6):
        super().__init__()
        self.probe = nn.Parameter(torch.randn(1, 1, hidden_size) * 0.02)
        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_size,
            num_heads=num_heads,
            batch_first=True,
            dropout=0.0,
        )
        self.norm = nn.LayerNorm(hidden_size, eps=layer_norm_eps)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, 4 * hidden_size),
            nn.GELU(),
            nn.Linear(4 * hidden_size, hidden_size),
        )

    def forward(
        self,
        tokens: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
        return_attention: bool = False,
    ):
        query = self.probe.expand(tokens.shape[0], -1, -1)
        pooled, attention = self.attention(
            query=query,
            key=tokens,
            value=tokens,
            key_padding_mask=key_padding_mask,
            need_weights=return_attention,
            average_attn_weights=False,
        )
        pooled = self.norm(pooled)
        pooled = pooled + self.mlp(pooled)
        pooled = pooled.squeeze(1)

        if return_attention:
            return pooled, attention.squeeze(2)
        return pooled
