from Dive_into_DL.ch11.encoder import PositionwiseFFN
from Dive_into_DL.ch11.decoder import DecoderLayer
from Dive_into_DL.ch11.encoder import EncoderLayer
import torch
import torch.nn as nn
from Dive_into_DL.ch11.utils import show_heatmaps


class TransformerModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.d_model = config["d_model"]
        
        # Embeddings
        self.src_embedding = nn.Embedding(config["vocab_size"], self.d_model)
        self.tgt_embedding = nn.Embedding(config["vocab_size"], self.d_model)
        
        # Positional Encoding (learnable)
        self.pos_encoding = nn.Parameter(torch.zeros(1, config["max_length"], self.d_model))
        
        # PyTorch's built-in Transformer
        self.transformer = nn.Transformer(
            d_model=self.d_model,
            nhead=config["num_heads"],
            num_encoder_layers=config["n_layers"],
            num_decoder_layers=config["n_layers"],
            dim_feedforward=config["d_ff"],
            dropout=config["dropout_ratio"],
            batch_first=True,
            activation='relu'
        )
        
        self.fc_out = nn.Linear(self.d_model, config["vocab_size"])

    def forward(self, src, tgt):
        # Add positional encoding
        src_emb = self.src_embedding(src) + self.pos_encoding[:, :src.size(1), :]
        tgt_emb = self.tgt_embedding(tgt) + self.pos_encoding[:, :tgt.size(1), :]
        
        # Causal mask for decoder
        tgt_mask = nn.Transformer.generate_square_subsequent_mask(tgt.size(1)).to(tgt.device)
        
        output = self.transformer(src_emb, tgt_emb, tgt_mask=tgt_mask)
        output = self.fc_out(output)
        return output


# ==================== CONFIG & TEST ====================
config = {
    "d_model": 512,
    "n_layers": 3,
    "d_ff": 2048,
    "num_heads": 8,
    "dropout_ratio": 0.1,
    "max_length": 20,
    "vocab_size": 10000,
}

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = TransformerModel(config).to(device)

# Dummy data
src = torch.randint(0, config["vocab_size"], (32, 10)).to(device)
tgt = torch.randint(0, config["vocab_size"], (32, 5)).to(device)

# Forward pass
output = model(src, tgt)
print("Output shape:", output.shape)

# Dummy attention visualization
attention_weights = torch.eye(10).reshape((1, 1, 10, 10))
show_heatmaps(attention_weights, xlabel='Keys', ylabel='Queries')