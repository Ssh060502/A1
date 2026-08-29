import torch
from torch import nn
from cs336_basics.attention import scaled_dot_product_attention
from cs336_basics.rope import RoPE
from cs336_basics.linear import Linear

# W矩阵怎么获得。
class MultiHead(nn.Module):
    def __init__(self, d_model: int, num_heads: int, device=None, dtype=None):
        super().__init___()
        self.d_model = d_model
        self.num_heads = num_heads
        d_k = d_model/num_heads
        self.W = nn.Parameter(torch.empty(num_heads, d_k, device=device, dtype=dtype))
    def forward(self, x: torch.Tensor):
        # x(seq_len, d_model)
        Q = self.W @ x
        K = self.W @ x
        V = self.W @ x
        result = scaled_dot_product_attention(Q, K, V)
        return 