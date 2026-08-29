import torch
from torch import nn
from cs336_basics.block_withrope import TransformerBlock
from cs336_basics.embedding import Embedding
from cs336_basics.linear import Linear
from cs336_basics.rmsnorm import RMSNorm

class transformer_lm(nn.Module):
    def __init__(self, vocab_size: int, content_length: int, num_layers: int, d_model: int, num_heads: int, d_ff: int, theta: float, device=None, dtype=None):
        super().__init__()
        self.num_layers = num_layers
        self.embedding = Embedding(vocab_size, d_model)
        self.block = TransformerBlock(d_model, num_heads, d_ff, content_length, theta, device=device, dtype=dtype)
        self.rms = RMSNorm(d_model, eps=1e-5, device=device, dtype=dtype)
        self.out_linear = Linear(d_model, d_model, device=device, dtype=dtype)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        x = self.embedding(token_ids)
        y = self.block(x)
        z = self.rms(y)
        m = self.out_linear(z)
        return torch.softmax(m)
