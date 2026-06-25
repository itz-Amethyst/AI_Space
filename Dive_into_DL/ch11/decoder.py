from Dive_into_DL.ch11.encoder import PositionwiseFFN
import torch
import torch.nn as nn

class DecoderLayer(nn.Module):
    def __init__(self, d_model=512, num_heads=8, d_ff=2048, dropout_ratio=0.1, use_bias=False):
        super(DecoderLayer, self).__init__()
        
        # MultiHeadAttention
        self.self_attention = nn.MultiHeadAttention(d_model, num_heads, dropout_ratio, use_bias)
        self.dropout1 = nn.Dropout(dropout_ratio)
        
        # Encoder-Decoder Attention
        self.encoder_attention = nn.MultiHeadAttention(d_model, num_heads, dropout_ratio, use_bias)
        self.dropout2 = nn.Dropout(dropout_ratio)
        
        self.position_wise_fnn = PositionwiseFFN(d_model, d_ff, dropout_ratio)
        self.dropout3 = nn.Dropout(dropout_ratio)

    def forward(self, x, encoder_output):
        residual = x
        # MultiHeadAttention
        attn_output, _ = self.self_attention(x,x,x)
        out = residual + self.dropout1(attn_output)

        # Encoder-Decoder attention
        attn_output, _ = self.encoder_attention(out, encoder_output, encoder_output)
        out = residual + self.dropout2(attn_output)

        # PositionwiseFFN
        out = self.position_wise_fnn(out)
        out = residual + self.dropout3(out)
        return out

