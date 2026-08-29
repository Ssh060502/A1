import torch
from torch import nn

from cs336_basics.rmsnorm import RMSNorm
from cs336_basics.swiglu import SwiGLU
from cs336_basics.multihead_withrope import CausalMultiHeadSelfAttentionWithRoPE
# 如果你的类在别的文件，比如 cs336_basics.multihead.py，就改这行 import


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, num_heads: int, d_ff: int, max_seq_len: int, theta: float, device=None, dtype=None):
        super().__init__()
        self.ln1 = RMSNorm(d_model=d_model, eps=1e-5, device=device, dtype=dtype)
        self.attn = CausalMultiHeadSelfAttentionWithRoPE(
            d_model=d_model,
            num_heads=num_heads,
            max_seq_len=max_seq_len,
            theta=theta,
            device=device,
            dtype=dtype,
        )
        self.ln2 = RMSNorm(d_model=d_model, eps=1e-5, device=device, dtype=dtype)
        self.ffn = SwiGLU(d_model=d_model, d_ff=d_ff, device=device, dtype=dtype)

    def forward(
        self,
        x: torch.Tensor,                               # (batch, seq_len, d_model) 或更高维
        token_positions: torch.Tensor | None = None,  # (..., seq_len)
    ) -> torch.Tensor:
        # y = x + MHA(RMSNorm(x))
        y = x + self.attn(self.ln1(x), token_positions=token_positions)

        # z = y + FFN(RMSNorm(y))
        z = y + self.ffn(self.ln2(y))
        return z