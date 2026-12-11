import numpy as np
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

class Encoder(nn.Module):
    def __init__(self, attention_dim = 64, input_dim = 512, hiden_dim = 2048):
        super().__init__()
        self.input_dim = input_dim
        self.attention_dim = attention_dim
        self.hidden_dim = hiden_dim

        # Weights for the self attention layer
        self.wq = np.random.randn(input_dim, attention_dim)
        self.wk = np.random.randn(input_dim, attention_dim)
        self.wv = np.random.randn(input_dim, attention_dim)
        self.wo = np.random.randn(attention_dim, input_dim)

        self.mlp_network = FeedForwardNN(
            input_size=self.input_dim,
            hidden_size=self.hidden_dim,
            output_size=self.input_dim
        )

    def forward(self, x):
        Q = x @ self.wq
        K = x @ self.wk
        V = x @ self.wv

        attention = self.self_attention(Q, K, V)
        # Solve dimensionality issue
        attention = attention @ self.wo

        z = self.mlp(attention)
        return z

    def self_attention(self, Q, K, V):
        scores = Q @ K.T
        # scaling factor
        scores = scores / np.sqrt(self.attention_dim)

        # softmax
        exp_scores = np.exp(scores - np.max(scores, axis=1, keepdims=True))
        attention_weights = exp_scores / np.sum(exp_scores, axis=1, keepdims=True)

        return attention_weights @ V


    def mlp(self, x):

        return self.mlp_network.forward(x)

if __name__ == '__main__':
    encoder = Encoder()
    input = np.random.rand(10, 512)
    print(f"Embedding ({input.shape}): {input}")
    forward = encoder.forward(input)
    print(f"Forward ({forward.shape}): {forward}")