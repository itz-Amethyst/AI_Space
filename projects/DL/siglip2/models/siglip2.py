import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .map_pooling import MAPPooling
from .text_transformer import TextTransformer
from .vision_transformer import VisionTransformer


class ProjectionHead(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.GELU(),
            nn.Linear(out_dim, in_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


class SigLIP2(nn.Module):
    """Custom SigLIP2-inspired image/text encoder."""

    def __init__(self, config):
        super().__init__()
        self.config = config

        self.vision = VisionTransformer(
            image_size=config.image_size,
            patch_size=config.patch_size,
            hidden_size=config.hidden_size,
            intermediate_size=config.intermediate_size,
            num_layers=config.num_layers,
            num_heads=config.num_heads,
            attention_dropout=config.attention_dropout,
            layer_norm_eps=config.layer_norm_eps,
            gradient_checkpointing=config.gradient_checkpointing,
        )
        self.text = TextTransformer(
            vocab_size=config.vocab_size,
            max_length=config.max_length,
            hidden_size=config.hidden_size,
            intermediate_size=config.intermediate_size,
            num_layers=config.num_layers,
            num_heads=config.num_heads,
            attention_dropout=config.attention_dropout,
            layer_norm_eps=config.layer_norm_eps,
            gradient_checkpointing=config.gradient_checkpointing,
        )
        self.image_map = MAPPooling(
            config.hidden_size,
            getattr(config, "pool_heads", config.num_heads),
            config.layer_norm_eps,
        )
        self.text_map = MAPPooling(
            config.hidden_size,
            getattr(config, "pool_heads", config.num_heads),
            config.layer_norm_eps,
        )
        self.image_proj = nn.Linear(config.hidden_size, config.projection_size, bias=False)
        self.text_proj = nn.Linear(config.hidden_size, config.projection_size, bias=False)
        self.logit_scale = nn.Parameter(torch.tensor(float(config.logit_scale_init)).log())
        self.logit_bias = nn.Parameter(torch.tensor(float(config.logit_bias_init)))
        self.local_proj = ProjectionHead(config.projection_size, config.projection_size)
        self.masked_proj = nn.Linear(config.hidden_size, config.hidden_size)

    def encode_image(
        self,
        pixel_values: torch.Tensor,
        return_tokens: bool = False,
    ):
        tokens = self.vision(pixel_values)
        pooled = self.image_map(tokens)
        embeddings = F.normalize(self.image_proj(pooled), dim=-1)
        if return_tokens:
            return embeddings, tokens
        return embeddings

    def encode_image_with_attention(self, pixel_values: torch.Tensor):
        """Return image embeddings and attention from the final vision block and MAP pooling."""
        tokens, vision_attention = self.vision(pixel_values, return_attention=True)
        pooled, pooling_attention = self.image_map(tokens, return_attention=True)
        embeddings = F.normalize(self.image_proj(pooled), dim=-1)
        return embeddings, vision_attention, pooling_attention

    def encode_text(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        return_tokens: bool = False,
    ):
        tokens = self.text(input_ids, attention_mask)
        key_padding_mask = attention_mask == 0 if attention_mask is not None else None
        pooled = self.text_map(tokens, key_padding_mask=key_padding_mask)
        embeddings = F.normalize(self.text_proj(pooled), dim=-1)
        if return_tokens:
            return embeddings, tokens
        return embeddings

    def forward_class_prompts(
        self,
        pixel_values: torch.Tensor,
        class_input_ids: torch.Tensor,
        class_attention_mask: torch.Tensor,
        sample_class_indices: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Encode each class prompt once and gather the matching row for every image.

        ImageNet-100 captions use the same deterministic prompt as their class.
        With zero text attention dropout, encoding the unique class prompts and
        gathering by label is equivalent to encoding the repeated sample captions.
        It preserves the original square BxB SigLIP logits and multi-positive loss.
        """
        if class_input_ids.ndim != 2:
            raise ValueError("class_input_ids must have shape [num_classes, sequence_length]")
        if class_attention_mask.shape != class_input_ids.shape:
            raise ValueError("class_attention_mask must match class_input_ids")
        if sample_class_indices.ndim != 1 or sample_class_indices.shape[0] != pixel_values.shape[0]:
            raise ValueError("sample_class_indices must have shape [batch_size]")
        if sample_class_indices.dtype not in (torch.int32, torch.int64):
            raise TypeError("sample_class_indices must use an integer dtype")

        image_embeddings = self.encode_image(pixel_values)
        class_embeddings = self.encode_text(class_input_ids, class_attention_mask)
        sample_embeddings = class_embeddings.index_select(0, sample_class_indices.long())

        scale = self.logit_scale.float().clamp(max=math.log(100.0)).exp()
        logits = scale * (image_embeddings.float() @ sample_embeddings.float().T)
        logits = logits + self.logit_bias.float()

        return {
            "image_embeds": image_embeddings,
            "text_embeds": sample_embeddings,
            "class_embeds": class_embeddings,
            "logits": logits,
            "logit_scale": self.logit_scale,
            "logit_bias": self.logit_bias,
        }

    def forward(
        self,
        pixel_values: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        return_tokens: bool = False,
        extra_text_input_ids: torch.Tensor | None = None,
        extra_text_attention_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        image_embeddings, image_tokens = self.encode_image(pixel_values, return_tokens=True)
        sample_count = input_ids.shape[0]

        # When class-level cross entropy is active, encode sample captions and
        # class prompts together to avoid a second text-tower invocation.
        if extra_text_input_ids is not None:
            if extra_text_input_ids.ndim != 2 or extra_text_input_ids.shape[1] != input_ids.shape[1]:
                raise ValueError("extra_text_input_ids must be [num_classes, same_sequence_length]")
            if extra_text_attention_mask is None or extra_text_attention_mask.shape != extra_text_input_ids.shape:
                raise ValueError("extra_text_attention_mask must match extra_text_input_ids")

            sample_mask = (
                torch.ones_like(input_ids, dtype=torch.long)
                if attention_mask is None
                else attention_mask
            )
            all_ids = torch.cat((input_ids, extra_text_input_ids), dim=0)
            all_mask = torch.cat((sample_mask, extra_text_attention_mask), dim=0)
            all_tokens = self.text(all_ids, all_mask)
            all_pooled = self.text_map(all_tokens, key_padding_mask=all_mask == 0)
            all_embeddings = F.normalize(self.text_proj(all_pooled), dim=-1)

            text_embeddings = all_embeddings[:sample_count]
            class_embeddings = all_embeddings[sample_count:]
            text_tokens = all_tokens[:sample_count]
        else:
            text_embeddings, text_tokens = self.encode_text(
                input_ids,
                attention_mask,
                return_tokens=True,
            )
            class_embeddings = None

        # Keep similarity math in FP32 while the encoders use BF16/FP16 under autocast.
        scale = self.logit_scale.float().clamp(max=math.log(100.0)).exp()
        logits = scale * (image_embeddings.float() @ text_embeddings.float().T)
        logits = logits + self.logit_bias.float()

        outputs = {
            "image_embeds": image_embeddings,
            "text_embeds": text_embeddings,
            "logits": logits,
            "logit_scale": self.logit_scale,
            "logit_bias": self.logit_bias,
        }
        if class_embeddings is not None:
            outputs["class_embeds"] = class_embeddings
        if return_tokens:
            outputs["image_tokens"] = image_tokens
            outputs["text_tokens"] = text_tokens
        return outputs

    def get_vision_tokens(
        self,
        pixel_values: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.vision(pixel_values, mask=mask)

    def pool_tokens(self, tokens: torch.Tensor) -> torch.Tensor:
        pooled = self.image_map(tokens)
        return F.normalize(self.image_proj(pooled), dim=-1)
