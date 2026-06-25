# This file is not used in transformer implementation
import math
import torch
import torch.nn as nn

class MultiHeadAttention(nn.Module):

    def __init__(self, d_model, num_heads):
        super(MultiHeadAttention,self).__init__()
        assert d_model % num_heads == 0

        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.q_linear = nn.Linear(d_model, d_model)
        self.k_linear = nn.Linear(d_model, d_model)
        self.v_linear = nn.Linear(d_model, d_model)

        self.out_proj = nn.Linear(d_model,d_model)

    def forward(self, query, key, value):
        batch_size = query.size(0)

        Q = self.q_linear(query).view(batch_size, -1, self.num_heads, self.d_k).transpose(1,2)
        K = self.q_linear(key).view(batch_size, -1, self.num_heads, self.d_k).transpose(1,2)
        V = self.q_linear(value).view(batch_size, -1, self.num_heads, self.d_k).transpose(1,2)

        attn_scores = Q @ K.transpose(-2,-1) / math.sqrt(self.d_k)

        attn_weight = nn.Softmax(dim=-1)(attn_scores)
        context_vectors = (attn_weight @ V).transpose(1,2).contiguous().view(batch_size, -1, self.num_heads * self.d_k)
        out = self.out_proj(context_vectors)
        return out


