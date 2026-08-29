import torch
from torch import nn

class RoPE(nn.Module):
    def __init__(self, theta: int,d_k: int, max_len_seq: int, device=None, dtype=None):
        super().__init__()
        self.theta= theta
        self.d_k = d_k
        self.max_len_seq = max_len_seq
        assert d_k % 2 == 0
        int_m = 1.0 / (theta ** (torch.arange(0, d_k, 2, device=device, dtype=torch.float32) / d_k))
        pos = torch.arange(0, max_len_seq, 1, device=device, dtype=torch.float32)
        angles = int_m[:, None] * pos[None, :] # 这里为什么用的不是矩阵@
        cos = torch.cos(angles)
        sin = torch.sin(angles)
        self.register_buffer("se_cos", cos, persistent=False)
        self.register_buffer("se_sin", sin, persistent=False)
    def forward(self, x: torch.Tensor, tokens_position: torch.Tensor):
        *batch_dims, seq_len, _ = x.shape
        dtype = x.dtype
        p = tokens_position.long().reshape(-1)
        cos = self.se_cos[p].reshape(*tokens_position.shape, -1)
        sin = self.se_sin[p].reshape(*tokens_position.shape, -1) # 这里为什么要.shape
        cos = cos.to(dtype)
        sin = sin.to(dtype)

        x_pairs = [*batch_dims, seq_len, -1, 2]
        x0, x1 = x_pairs[..., 0], x_pairs[..., 1]
        x0_r = x0 * cos - x1 * sin
        x1_r = x0 * sin + x1 * cos
        out = torch.stack([x0_r, x1_r], dim=-1)
        return out.reshape(*batch_dims,  seq_len, self.d_k)