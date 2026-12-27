import torch
import torch.nn as nn

from attention import AttentionHead, CrossAttentionHead
from feed_forward_nn import FeedForwardNN

class DecoderLayer(nn.Module):
    def __init__(self,
                 attention_dim = 512,
                 attention_heads_n = 8,
                 input_dim = 512,
                 hidden_dim = 2048
                 ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.input_dim = input_dim

        # Instantiate attention heads
        # First check dimensions
        if attention_dim % attention_heads_n != 0:
            raise ValueError("Attention dimension must be divisible by the number of heads")

        self.attention_dim = attention_dim
        self.attention_heads_n = attention_heads_n

        self.attention_heads = nn.ModuleList([
            AttentionHead(input_dim, attention_dim // attention_heads_n)
            for _ in range(attention_heads_n)
        ])
        self.wo = nn.Linear(attention_dim, input_dim)

        self.cross_attention_heads = nn.ModuleList([
            CrossAttentionHead(input_dim, attention_dim // attention_heads_n)
            for _ in range(attention_heads_n)
        ])
        self.wo_cross = nn.Linear(attention_dim, input_dim)


        self.mlp_network = FeedForwardNN(
            input_size=self.input_dim,
            hidden_size=self.hidden_dim,
            output_size=self.input_dim
        )

        # Embedding size
        self.layer_norm_attention = nn.LayerNorm(input_dim)
        self.layer_norm_mlp = nn.LayerNorm(input_dim)

        self.layer_norm_cross = nn.LayerNorm(input_dim)
        self.layer_norm_cross_mlp = nn.LayerNorm(input_dim)

    def forward(self, x, encoder_output, tgt_mask=None, src_mask=None):
        attention_results = []

        for head in self.attention_heads:
            attention_results.append(head(x, tgt_mask))

        # Concatenate results
        attention_raw = torch.cat(attention_results, dim=-1)

        # Solve dimensionality issue
        attention = self.wo(attention_raw)

        # First residual connection + normalization
        z1 = self.layer_norm_attention(x + attention)

        cross_results = []
        # Now must introduce Encoder-Decoder attention
        for head in self.cross_attention_heads:
            cross_results.append(head(z1, encoder_output = encoder_output, mask = src_mask))

        cross_raw = torch.cat(cross_results, dim=-1)
        cross_attention = self.wo_cross(cross_raw)

        z2 = self.layer_norm_cross(z1 + cross_attention)

        # Feed Forward Network
        mlp_output = self.mlp_network(z2)

        # Third residual connection + normalization
        z3 = self.layer_norm_cross_mlp(z2 + mlp_output)

        return z3