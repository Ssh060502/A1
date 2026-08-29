import torch
from torch import nn

from cs336_basics.linear import Linear
from cs336_basics.attention import scaled_dot_product_attention


class CausalMultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int, device=None, dtype=None):
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError("d_model must be divisible by num_heads")
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        # //是向下取整(整除），/是除，结果是float
        self.d_v = self.d_k

        self.q_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        self.k_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        self.v_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        self.out_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        # 这里考虑整个矩阵，如果是考虑每个头的话就是Linear(d_model, d_k)，最后和x消掉d_model，输出每个头的维度d_k
        # 而大矩阵就是输出h个头整段h*d_k，再reshape成h个d_k

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        *batch_dims, seq_len, d_in = x.shape
        if d_in != self.d_model:
            raise ValueError(f"expected last dim {self.d_model}, got {d_in}")

        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        # (..., seq, d_model) -> (..., seq, num_heads, d_k) -> (..., num_heads, seq, d_k)
        q = q.view(*batch_dims, seq_len, self.num_heads, self.d_k).transpose(-2, -3)
        k = k.view(*batch_dims, seq_len, self.num_heads, self.d_k).transpose(-2, -3)
        v = v.view(*batch_dims, seq_len, self.num_heads, self.d_k).transpose(-2, -3)
        # view把qkv一开始的(...,seq_len, model) -> (...,seq_len,num_heads,d_k)
        # transpose把(...,seq_len,num_heads,d_k) -> (...,seq_len,d_k,num_heads)

        # 因果：下三角为 True（允许 attend），上三角为 False
        causal = torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool, device=x.device))

        out = scaled_dot_product_attention(q, k, v, mask=causal)
        # 传入的qkv(...,head, seq_len, d_k/d_v)
        # out的形状(..., head, seq_len, d_v)

        # (..., heads, seq, d_v) -> (..., seq, d_model)
        out = out.transpose(-2, -3).contiguous().view(*batch_dims, seq_len, self.d_model)
        return self.out_proj(out)

