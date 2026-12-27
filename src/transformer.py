import torch.nn as nn

from decoder import Decoder
from encoder import Encoder

class Transformer(nn.Module):
    def __init__(self,
                 src_vocab_size,
                 tgt_vocab_size,
                 input_dim,
                 num_layers,
                 hidden_size,):
        super().__init__()

        self.enc = Encoder(
            vocab_size=src_vocab_size,
            input_dim=input_dim,
            num_layers=num_layers
        )
        self.dec = Decoder(
            vocab_size=tgt_vocab_size,
            input_dim=input_dim,
            num_layers=num_layers
        )

        self.mlp = nn.Sequential(
            nn.Linear(input_dim, tgt_vocab_size)
        )

    def forward(self, src_ids, tgt_ids, src_mask = None):
        encoder_output, src_mask = self.enc(src_ids)
        decoder_output = self.dec(tgt_ids, encoder_output, src_mask)

        return self.mlp(decoder_output)