import torch
import torch.nn as nn

class FeedForwardNN(nn.Module):

    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()

        self.fc1 = nn.Linear(input_size, hidden_size)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)

        return x

class AttentionHead(nn.Module):
    def __init__(self, input_dim, attention_dim):
        super().__init__()

        self.attention_dim = attention_dim
        self.input_dim = input_dim

        # Weights for the self attention layer
        self.wq = nn.Linear(input_dim, attention_dim)
        self.wk = nn.Linear(input_dim, attention_dim)
        self.wv = nn.Linear(input_dim, attention_dim)

    def forward(self, x):

        Q = self.wq(x)
        K = self.wk(x)
        V = self.wv(x)

        scores = Q @ K.transpose(-2, -1)
        scores = scores / (self.attention_dim ** 0.5)

        attention_weights = torch.softmax(scores, dim=-1)

        return attention_weights @ V

class EncoderLayer(nn.Module):
    def __init__(self,
                 attention_dim = 512,
                 input_dim = 512,
                 hidden_dim = 2048,
                 attention_heads_n = 8
                ):

        super().__init__()
        self.input_dim = input_dim
        self.attention_dim = attention_dim
        self.hidden_dim = hidden_dim
        self.attention_heads_n = attention_heads_n

        # Instantiate attention heads
        # First check dimensions
        if attention_dim % attention_heads_n != 0:
            raise ValueError("Attention dimension must be divisible by the number of heads")

        self.attention_heads = nn.ModuleList([
            AttentionHead(input_dim, attention_dim // attention_heads_n)
            for _ in range(attention_heads_n)
        ])
        self.wo = nn.Linear(attention_dim, input_dim)

        self.mlp_network = FeedForwardNN(
            input_size=self.input_dim,
            hidden_size=self.hidden_dim,
            output_size=self.input_dim
        )

        # Embedding size
        self.layer_norm_attention = nn.LayerNorm(input_dim)
        self.layer_norm_mlp = nn.LayerNorm(input_dim)

    def forward(self, x):
        attention_results = []

        for head in self.attention_heads:
            attention_results.append(head(x))

        # Concatenate results
        attention_raw = torch.cat(attention_results, dim=-1)

        # Solve dimensionality issue
        attention = self.wo(attention_raw)

        # First residual connection + normalization
        z = self.layer_norm_attention(x + attention)

        # Feed Forward Network
        mlp_output = self.mlp_network(z)

        # Second residual connection + normalization
        output = self.layer_norm_mlp(z + mlp_output)

        return output

if __name__ == '__main__':
    encoder = EncoderLayer()
    input = torch.rand(1, 10, 512)
    print(f"Embedding ({input.shape}): {input}")
    forward = encoder.forward(input)
    print(f"Forward ({forward.shape}): {forward}")