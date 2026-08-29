import torch
from torch import Tensor
from typing import Optional
import math

def attention(
        Q: Tensor,
        K: Tensor,
        V: Tensor,
        mask : Optional[Tensor] = None) -> Tensor:
    d_k = Q.shape[-1]
    score = (Q @ K.transpose(-2, -1)) / math.sqrt(d_k)
    if mask is not None:
        score = score.masked_fill(~mask, float("-inf"))
    atten = torch.softmax(score, dim=-1)
    return atten @ V