import torch
import torch.nn as nn

from .encoder_layer import EncoderLayer
from .positional_encoding import PositionalEncoding

class Encoder(nn.Module):
    def __init__(self,
                 attention_dim = 512,
                 input_dim=512,
                 hidden_dim=2048,
                 attention_heads_n=8,
                 num_layers = 6,
                 max_seq_length = 100):
        super().__init__()
        self.num_layers = num_layers
        self.layers = nn.ModuleList([])
        for _ in range(num_layers):
            self.layers.append(EncoderLayer(
                attention_dim=attention_dim,
                input_dim=input_dim,
                hidden_dim=hidden_dim,
                attention_heads_n=attention_heads_n
            ))

        self.positional_encoding = PositionalEncoding(
            d_model=input_dim,
            max_seq_length=max_seq_length
        )

    def forward(self, x):
        x = self.positional_encoding(x)
        for layer in self.layers:
            x = layer(x)
        return x