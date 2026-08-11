import torch
import torch.nn as nn
import math


class PatchCration(nn.Module):

    def __init__(self, input_color_channel: int, patch_size: int, embedding_dimensions: int):
        super().__init__()

        self.patch_size = patch_size
        self.input_color_channel = input_color_channel
        self.embedding_dimensions = embedding_dimensions

        # using convolution to process each patch
        self.patching_conv = nn.Conv2d(
            self.input_color_channel,
            self.embedding_dimensions,
            kernel_size = self.patch_size,
            stride = self.patch_size,
            padding = 0
        )

        self.flatten = nn.Flatten(start_dim = 2)

    def forward(self, x):
        image_dimension = x.shape[-1]
        assert image_dimension % self.patch_size == 0,  f"Given image dimensions {image_dimension} is not divisible by patch size !"

        if len(x.shape) == 3:
            x = x.unsqueeze(0) # will turn (C, H, W) to (B, C, H, W) a new dimension for batch

        return self.patching_conv(x).flatten(2).permute(0,2,1)


class ViTInputLayer(nn.Module):

    def __init__(self, in_channels: int, patch_size: int, image_size: int, embedding_dimensions: int, input_dropout_rate: float = 0.0):

        super().__init__()

        self.patch_embedding = PatchCration(in_channels, patch_size, embedding_dimensions)

        # Learnable positional token
        self.cls_token = nn.Parameter(torch.randn(1, 1, embedding_dimensions), requires_grad=True)

        num_patches = (image_size // patch_size) ** 2
        num_positions = num_patches + 1
        self.positional_embeddings = nn.Parameter(torch.randn(1, num_positions, embedding_dimensions), requires_grad=True)
        self.dropout = nn.Dropout(p=input_dropout_rate)

    def forward(self, x):
        batch_size = x.shape[0]

        patch_embedding = self.patch_embedding(x)
        cls_token = self.cls_token.expand(batch_size, -1, -1)
        tokens = torch.concat((cls_token, patch_embedding), dim=1)

        return self.dropout(tokens + self.positional_embeddings)


class LayerNormalization(nn.Module):
    def __init__(self, embed_dim: int, eps: float = 1e-6):

        super().__init__()
        self.eps = eps
        self.embed_dim = embed_dim
        self.alpha = nn.Parameter(torch.ones(embed_dim))
        self.bias = nn.Parameter(torch.zeros(embed_dim))

    def forward(self, x):
        mean = x.mean(dim=-1, keepdim=True)
        std = x.std(dim=-1, keepdim=True)
        return self.alpha * (x - mean) / (std + self.eps) + self.bias

class MultiHeadAttention(nn.Module):
    def __init__(self, embedding_dimension: int, head: int, dropout_rate: float = 0.0):

        super().__init__()
        assert embedding_dimension % head == 0, "Embedding dimension should be divisible by head"
        self.wqv = nn.Linear(embedding_dimension, embedding_dimension * 3)
        self.head = head
        self.d_k = embedding_dimension // head
        self.w_o = nn.Linear(embedding_dimension, embedding_dimension)

        self.attention_dropout = nn.Dropout(p=dropout_rate)
        self.proj_dropout = nn.Dropout(p=dropout_rate)

    @staticmethod
    def attention(q, k, v, dropout: nn.Dropout = None):
        d_k = q.shape[-1]

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d_k)
        scores = scores.softmax(dim=-1)

        if dropout is not None:
            scores = dropout(scores)
        return torch.matmul(scores, v), scores

    def forward(self, x):
        batch_size, num_tokens, embedding_dim = x.shape
        qkv = self.wqv(x)
        qkv = qkv.view(batch_size, num_tokens, 3, self.head, self.d_k)

        qkv = qkv.permute(2,0,3,1,4)
        query, key, value = qkv.unbind(dim=0)
        x, self.attention_score = MultiHeadAttention.attention(query, key, value, self.attention_dropout)

        x = x.transpose(1, 2).contiguous().view(batch_size, num_tokens, embedding_dim)

        return self.proj_dropout(self.w_o(x))

class FeedForwardLayer(nn.Module):

    def __init__(self, d_model: int, d_ff_scale: int = 2, dropout_rate: float = 0.1):

        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_ff_scale * d_model),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(d_ff_scale * d_model, d_model),
            nn.Dropout(dropout_rate)
        )

    def forward(self, x):
        return self.mlp(x)

class EncoderBlock(nn.Module):
    def __init__(self, embedding_dimensions: int, heads: int, attention_dropout_rate: float , ff_dropout_rate, dff_scale : int = 2):

        super().__init__()
        self.normalisation_stage1 = LayerNormalization(embedding_dimensions)
        self.mhsa = MultiHeadAttention(embedding_dimensions, heads, attention_dropout_rate)

        self.normalisation_stage2 = LayerNormalization(embedding_dimensions)
        self.feed_forward_layer = FeedForwardLayer(embedding_dimensions, dff_scale, dropout_rate=ff_dropout_rate)

    def forward(self,x):
        residual1 = x
        x = self.normalisation_stage1(x)
        x = self.mhsa(x) + residual1
        residual2 = x
        return self.feed_forward_layer(self.normalisation_stage2(x)) + residual2


class Encoder(nn.Module):
    def __init__(self, num_of_encoders, embeddings, dff_scale, heads, attention_dropout_rate, ff_dropout_rate):
        super().__init__()

        self.encoder_stack = nn.ModuleList(EncoderBlock(embedding_dimensions=embeddings, heads=heads, attention_dropout_rate=attention_dropout_rate, ff_dropout_rate=ff_dropout_rate, dff_scale=dff_scale) for _ in range(num_of_encoders))

    def forward(self, x):
        for module in self.encoder_stack:
            x = module(x)
        return x


class VisionTransformer(nn.Module):
    def __init__(self, in_channels, image_size, patch_size, number_of_encoder,
                 embeddings, d_ff_scale, heads, input_dropout_rate,
                 attention_dropout_rate, feed_forward_dropout_rate, number_of_classes):
        super().__init__()

        self.input_layer = ViTInputLayer(in_channels, patch_size, image_size, embeddings, input_dropout_rate)
        self.encoder_stack = Encoder(number_of_encoder, embeddings, d_ff_scale, heads, attention_dropout_rate, ff_dropout_rate=feed_forward_dropout_rate)
        self.classification_head = nn.Sequential(nn.LayerNorm([embeddings]), nn.Linear(embeddings, number_of_classes))

    def forward(self, x):
        return self.classification_head(self.encoder_stack(self.input_layer(x))[:, 0, :])
