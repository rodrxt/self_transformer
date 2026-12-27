import torch
import torch.nn as nn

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