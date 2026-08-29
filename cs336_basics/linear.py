import torch
import math
from torch import nn

class Linear(nn.Module):
    def __init__(self, in_features, out_features, device=None, dtype=None):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.W = nn.Parameter(torch.empty(out_features, in_features, device=device, dtype=dtype))
        # 这一步因为(out_features, in_features)定义矩阵
        sigma = math.sqrt(2.0/(in_features + out_features))
        nn.init.trunc_normal_(self.W, mean = 0.0, std = sigma, 
                              a = -3 * sigma, b = 3 * sigma)
        # in_features输入维度, out_features输出维度
    def forward(self, x : torch.Tensor) -> torch.Tensor:
        return x @ self.W.T