import torch
import torch.nn as nn


# This is without cos/sin
class NormalPositionwiseFFN(nn.Module):
    def __init__(self, d_model, d_ff=2048, dropout_ratio=0.1):
        super(NormalPositionwiseFFN, self).__init__()

        self.linear1 = nn.Linear(d_model, d_ff)
        self.relu = nn.ReLU()
        self.droput = nn.Dropout(dropout_ratio)
        self.linear2 = nn.Linear(d_ff, d_model)

    def forward(self, x):
        out = self.linear1(x)
        out = self.relu(out)
        out = self.droput(out)
        out = self.linear2(out)
        return out


class PositionwiseFFN(nn.Module):
    """Corrected Positional Encoding (Sinusoidal)"""
    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super().__init__()
        
        self.dropout = nn.Dropout(dropout)
        
        # Create positional encoding
        pe = torch.zeros(max_len + 1, d_model)
        position = torch.arange(0, max_len + 1, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * 
                            (-torch.log(torch.tensor(10000.0)) / d_model))
        
        # Even dimensions: sin
        pe[:, 0::2] = torch.sin(position * div_term)
        # Odd dimensions: cos
        pe[:, 1::2] = torch.cos(position * div_term)
        
        pe = pe.unsqueeze(0)  # shape: (1, max_len+1, d_model)
        self.register_buffer('pe', pe)

    def forward(self, x):
        """
        x shape: (batch_size, seq_len, d_model)
        """
        seq_len = x.size(1)
        # Add positional encoding
        x = x + self.pe[:, :seq_len, :].to(x.device)
        return self.dropout(x)


class EncoderLayer(nn.Module):
    def __init__(self, d_model=512, num_heads=8, d_ff=2048, 
                 dropout_ratio=0.1, use_bias=True):
        super().__init__()
        
        # Multi-Head Self Attention
        self.self_attention = nn.MultiheadAttention(
            embed_dim=d_model, 
            num_heads=num_heads, 
            dropout=dropout_ratio, 
            bias=use_bias,
            batch_first=True   # Important: match modern PyTorch convention
        )
        
        self.dropout1 = nn.Dropout(dropout_ratio)
        
        # Feed Forward Network
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Dropout(dropout_ratio),
            nn.Linear(d_ff, d_model)
        )
        
        self.dropout2 = nn.Dropout(dropout_ratio)
        
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x):
        """
        x shape: (batch_size, seq_len, d_model)
        """
        residual = x
        
        # Self-Attention
        attn_output, _ = self.self_attention(x, x, x)
        x = self.norm1(residual + self.dropout1(attn_output))
        
        # Feed Forward
        residual = x
        ffn_output = self.ffn(x)
        x = self.norm2(residual + self.dropout2(ffn_output))
        
        return x