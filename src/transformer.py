from .decoder import Decoder
from .encoder import Encoder

class Transformer:
    def __init__(self):
        self.enc = Encoder()
        self.dec = Decoder()

    def forward(self, input):
        return ""

    def train(self):
        pass