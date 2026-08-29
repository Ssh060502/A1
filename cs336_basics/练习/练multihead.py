import torch
from torch import nn
from cs336_basics.attention import scaled_dot_product_attention
from cs336_basics.linear import Linear

class A(nn.Module):
    def __init__(self, d_model: int, num_heads: int, device=None, dtype=None):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // d_model

        self.w_q = Linear(d_model, d_model, device=device, dtype=dtype)
        self.w_k = Linear(d_model, d_model, device=device, dtype=dtype)
        self.w_v= Linear(d_model, d_model, device=device, dtype=dtype)
        self.w_o = Linear(d_model, d_model, device=device, dtype=dtype)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        *batch_dims, seq_len, d_model = x.shape

        q_r = self.w_q(x)
        k_r = self.w_k(x)
        v_r = self.w_v(x)

        q = q_r.view(*batch_dims, seq_len, self.num_heads, self.d_model).transpose(-2, -3)
        k = k_r.view(*batch_dims, seq_len, self.num_heads, self.d_model).transpose(-2, -3)
        v = v_r.view(*batch_dims, seq_len, self.num_heads, self.d_model).transpose(-2, -3)
         
        mask = torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool, device=x.device))

        result = scaled_dot_product_attention(q, k, v, mask)

        out = result.transpose(-2, -3).contiguous().view(*batch_dims, seq_len, self.d_model)
        return self.w_o(out)