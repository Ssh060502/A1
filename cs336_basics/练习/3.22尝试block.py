import torch
from torch import nn
from cs336_basics import multihead
from cs336_basics import swiglu
from cs336_basics import rmsnorm

class Transformer_BK(nn.Module):
    def __init__(self, d_model: int, num_heads: int, d_ff: int, eps : float = 1e-5, device=None, dtype=None):
        super().__init__()
        self.d_model = d_model
        self.d_ff = d_ff
        self.eps = eps
        self.rmsnorm = rmsnorm.RMSNorm(d_model, eps)
        self.head = multihead.CausalMultiHeadSelfAttention(d_model, num_heads)
        self.ffn = swiglu.SwiGLU(d_model, d_ff)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        m = x
        y = self.rmsnorm(x)
        z = m + self.head(y)
        h = self.rmsnorm(z)
        n = m + self.ffn(h)
        return n

        