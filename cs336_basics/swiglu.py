import torch
from torch import nn
from cs336_basics.linear import Linear

class SwiGLU(nn.Module):
    def __init__(self, d_model, d_ff, device=None, dtype= None):
        super().__init__()
        self.d_model = d_model
        self.d_ff = d_ff
        self.w1 = Linear(d_model, d_ff, device=device, dtype=dtype) # 获取线性层，W
        self.w2 = Linear(d_ff, d_model, device=device, dtype=dtype)
        self.w3 = Linear(d_model, d_ff, device=device, dtype=dtype)

    def forward(self, x : torch.Tensor) -> torch.Tensor:
        gate = self.w1(x) # 调用
        gate = gate * torch.sigmoid(gate)
        up = self.w3(x)
        result = gate * up
        return self.w2(result)