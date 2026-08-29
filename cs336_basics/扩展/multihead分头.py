import math
import torch
from torch import nn

from cs336_basics.linear import Linear  # 只给 out_proj 用；QKV 用 Parameter
from cs336_basics.attention import scaled_dot_product_attention


class CausalMultiHeadSelfAttentionPerHeadW(nn.Module):
    def __init__(self, d_model: int, num_heads: int, device=None, dtype=None):
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError("d_model must be divisible by num_heads")
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        # 等价于「每个头一个 W ∈ R^{d_model×d_k}」，叠成三维
        self.W_q = nn.Parameter(torch.empty(num_heads, d_model, self.d_k, device=device, dtype=dtype))
        self.W_k = nn.Parameter(torch.empty(num_heads, d_model, self.d_k, device=device, dtype=dtype))
        self.W_v = nn.Parameter(torch.empty(num_heads, d_model, self.d_k, device=device, dtype=dtype))

        self.out_proj = Linear(d_model, d_model, device=device, dtype=dtype)

        # 初始化（示例：按 fan-in 缩放；你也可以沿用课程要求的 trunc_normal）
        for W in (self.W_q, self.W_k, self.W_v):
            nn.init.trunc_normal_(W, mean=0.0, std=0.02, a=-0.06, b=0.06)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        *batch_dims, seq_len, d_in = x.shape
        assert d_in == self.d_model

        # x: (..., L, d_model)
        # W_*: (H, d_model, d_k)
        # 得到 q,k,v: (..., H, L, d_k)  —— 已经是「head 在前」的布局
        q = torch.einsum("...lm,hmk->...hlk", x, self.W_q)
        k = torch.einsum("...lm,hmk->...hlk", x, self.W_k)
        v = torch.einsum("...lm,hmk->...hlk", x, self.W_v)

        causal = torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool, device=x.device))
        out = scaled_dot_product_attention(q, k, v, mask=causal)  # (..., H, L, d_k)

        # 拼回 (..., L, d_model) 再输出投影
        out = out.transpose(-2, -3).contiguous().view(*batch_dims, seq_len, self.d_model)
        return self.out_proj(out)
    
# 如果用Linear 
# 在__init__里这样定义   
self.q_heads = nn.ModuleList(
    [Linear(d_model, self.d_k, device=device, dtype=dtype) for _ in range(num_heads)]
)
# k_heads, v_heads 同理  

# 前向(forward里)
q = torch.stack([self.q_heads[h](x) for h in range(self.num_heads)], dim=-3)
# q: (..., H, L, d_k)