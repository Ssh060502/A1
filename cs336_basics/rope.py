import torch
from torch import nn


class RoPE(nn.Module):
    def __init__(self, theta: float, d_k: int, max_seq_len: int, device=None):
        super().__init__()
        self.theta = theta
        self.d_k = d_k
        self.max_seq_len = max_seq_len
        assert d_k % 2 == 0, "d_k must be even for RoPE"

        inv_freq = 1.0 / (theta ** (torch.arange(0, d_k, 2, dtype=torch.float32, device=device) / d_k))
        # 公式里的(2k-2)/d，是因为k从1开始算，最后也是[0, 2, 4, 8, d_k-2]
        positions = torch.arange(max_seq_len, dtype=torch.float32, device=device)
        angles = positions[:, None] * inv_freq[None, :]  # (max_seq_len, d_k/2)
        # 创建角度矩阵

        cos = torch.cos(angles)
        sin = torch.sin(angles)
        self.register_buffer("cos_cached", cos, persistent=False)
        self.register_buffer("sin_cached", sin, persistent=False)
    # init是获得cos和sin的矩阵表，传给forward
    def forward(self, x: torch.Tensor, token_positions: torch.Tensor) -> torch.Tensor:
        # 举例: x是12个64维张量排在一起, (12个token(seq_len = 12))
        # x的形状是(..., seq_len, d_k)
        # token_positions的形状是(..., seq_len)
        *batch_dims, seq_len, _ = x.shape # seq_len只是普通整数, e.g. 12
        dtype = x.dtype

        pos_flat = token_positions.long().reshape(-1) 
        # 返回拉直后的一维向量，比如(4, 12)就变成(48,),返回[长度为48]。如果就是(12,)，返回[长度为12]
        cos = self.cos_cached[pos_flat].reshape(*token_positions.shape, -1)
        # 先根据[pos_flat]，找到__init__给的矩阵里对应的所有cos行，再reshape，从一维变回原来的维度
        sin = self.sin_cached[pos_flat].reshape(*token_positions.shape, -1)
        # sin同理
        cos = cos.to(dtype)
        sin = sin.to(dtype)

        x_pairs = x.reshape(*batch_dims, seq_len, -1, 2)
        x0, x1 = x_pairs[..., 0], x_pairs[..., 1]
        x0_rot = x0 * cos - x1 * sin
        x1_rot = x0 * sin + x1 * cos
        out = torch.stack([x0_rot, x1_rot], dim=-1)
        return out.reshape(*batch_dims, seq_len, self.d_k)