import numpy as np

class Encoder:
    def __init__(self, attention_dim = 64, input_dim = 512):
        self.input_dim = input_dim
        self.attention_dim = attention_dim

        # Weights for the self attention layer
        self.wq = np.random.randn(input_dim, attention_dim)
        self.wk = np.random.randn(input_dim, attention_dim)
        self.wv = np.random.randn(input_dim, attention_dim)

    def forward(self, x):
        Q = x @ self.wq
        K = x @ self.wk
        V = x @ self.wv

        attention = self.self_attention(Q, K, V)
        return Q, K, V

    def self_attention(self, Q, K, V):
        scores = Q @ K.T
        # scaling factor
        scores = scores / np.sqrt(self.attention_dim)

        # softmax
        exp_scores = np.exp(scores - np.max(scores, axis=1, keepdims=True))
        attention_weights = exp_scores / np.sum(exp_scores, axis=1, keepdims=True)
        
        return attention_weights @ V


    def mlp(self):
        pass

if __name__ == '__main__':
    encoder = Encoder()
    input = np.random.rand(1, 512)
    print(f"Embedding ({input.shape}): {input}")
    forward = encoder.forward(input)
    print(f"Forward ({forward.shape}): {forward}")