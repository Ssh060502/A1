import torch
from torch import nn

class QKVProjections(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.W_q = nn.Parameter(torch.empty(d_model, d_model))
        self.W_k = nn.Parameter(torch.empty(d_model, d_model))
        self.W_v = nn.Parameter(torch.empty(d_model, d_model))
        for W in (self.W_q, self.W_k, self.W_v):
            nn.init.trunc_normal_(W, mean=0.0, std=0.02, a=-0.06, b=0.06)

    def forward(self, x: torch.Tensor):
        q = x @ self.W_q.T
        k = x @ self.W_k.T
        v = x @ self.W_v.T
        return q, k, v