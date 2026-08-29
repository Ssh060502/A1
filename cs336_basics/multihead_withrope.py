import torch
from torch import nn

from cs336_basics.linear import Linear
from cs336_basics.rope import RoPE
from cs336_basics.attention import scaled_dot_product_attention


class CausalMultiHeadSelfAttentionWithRoPE(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        max_seq_len: int,
        theta: float,
        device=None,
        dtype=None,
    ):
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError("d_model must be divisible by num_heads")
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.d_v = self.d_k

        self.q_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        self.k_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        self.v_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        self.out_proj = Linear(d_model, d_model, device=device, dtype=dtype)

        self.rope = RoPE(theta=theta, d_k=self.d_k, max_seq_len=max_seq_len, device=device)

    def forward(
        self,
        x: torch.Tensor,
        token_positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        *batch_dims, seq_len, d_in = x.shape
        if d_in != self.d_model:
            raise ValueError(f"expected last dim {self.d_model}, got {d_in}")

        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        # (..., seq, d_model) -> (..., heads, seq, d_k)
        q = q.view(*batch_dims, seq_len, self.num_heads, self.d_k).transpose(-2, -3)
        k = k.view(*batch_dims, seq_len, self.num_heads, self.d_k).transpose(-2, -3)
        v = v.view(*batch_dims, seq_len, self.num_heads, self.d_k).transpose(-2, -3)

        # (*batch_dims, seq_len)，与 x 对齐；未传则用 0..L-1
        if token_positions is None:
            pos = torch.arange(seq_len, device=x.device, dtype=torch.long)
            pos = pos.expand(*batch_dims, seq_len)
        else:
            pos = torch.broadcast_to(token_positions, (*batch_dims, seq_len))

        # 展平 head 维：(..., H, L, d_k) -> (prod*H, L, d_k)；位置 (..., H, L) -> (prod*H, L)
        q_flat = q.reshape(-1, seq_len, self.d_k) # 得到rope的第一个传入参数x
        k_flat = k.reshape(-1, seq_len, self.d_k) # 得到rope的第一个传入参数
        pos_flat = pos.unsqueeze(-2).expand(*batch_dims, self.num_heads, seq_len).reshape(-1, seq_len)
        # 得到rope的第二个传入参数token_positions

        q = self.rope(q_flat, pos_flat).view(*batch_dims, self.num_heads, seq_len, self.d_k)
        k = self.rope(k_flat, pos_flat).view(*batch_dims, self.num_heads, seq_len, self.d_k)

        causal = torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool, device=x.device))
        out = scaled_dot_product_attention(q, k, v, mask=causal)

        out = out.transpose(-2, -3).contiguous().view(*batch_dims, seq_len, self.d_model)
        return self.out_proj(out)