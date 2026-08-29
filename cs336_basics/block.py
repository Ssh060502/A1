import torch
from torch import nn

from cs336_basics.rmsnorm import RMSNorm
from cs336_basics.swiglu import SwiGLU
from cs336_basics.multihead import CausalMultiHeadSelfAttention
# 如果你的不带 RoPE 注意力类不在这个路径，改成你的实际 import


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, num_heads: int, d_ff: int, device=None, dtype=None):
        super().__init__()
        self.ln1 = RMSNorm(d_model=d_model, eps=1e-5, device=device, dtype=dtype)
        self.attn = CausalMultiHeadSelfAttention(d_model=d_model,num_heads=num_heads,device=device,dtype=dtype,)
        
        self.ln2 = RMSNorm(d_model=d_model, eps=1e-5, device=device, dtype=dtype)
        self.ffn = SwiGLU(d_model=d_model, d_ff=d_ff, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # y = x + MHA(RMSNorm(x))
        y = x + self.attn(self.ln1(x))

        # z = y + FFN(RMSNorm(y))
        z = y + self.ffn(self.ln2(y))
        return z