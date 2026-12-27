import torch
import torch.nn as nn

from encoder_layer import EncoderLayer
from positional_encoding import PositionalEncoding

class Encoder(nn.Module):
    def __init__(self,
                 vocab_size,
                 attention_dim = 512,
                 input_dim=512,
                 hidden_dim=2048,
                 attention_heads_n=8,
                 num_layers = 6,
                 max_seq_length = 100,
                 pad_id = 0):
        super().__init__()
        self.input_dim = input_dim
        self.num_layers = num_layers
        self.layers = nn.ModuleList([])
        self.pad_id = pad_id

        self.token_embedding = nn.Embedding(vocab_size, input_dim)
        nn.init.normal_(self.token_embedding.weight, mean=0.0, std=input_dim ** -0.5)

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

    def forward(self, token_ids):
        x = self.token_embedding(token_ids) * (self.input_dim ** 0.5)
        x = self.positional_encoding(x)
        mask = (token_ids != self.pad_id).unsqueeze(1)

        for layer in self.layers:
            x = layer(x, mask)
        return x, mask