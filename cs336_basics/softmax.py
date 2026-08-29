import torch
from torch import Tensor


def softmax(in_features: Tensor, dim: int) -> Tensor:
    max_vals = in_features.max(dim=dim, keepdim=True).values
    # 找到原张量的最大值
    shifted = in_features - max_vals
    # 返回新张量1，1的每个值等于原值减去最大值。使得所有值都<=0
    exp_shifted = torch.exp(shifted)
    # 返回新张量2，2的每个值都是1取指数
    denom = torch.sum(exp_shifted, dim=dim, keepdim=True)
    # 返回总和张量3，值为2的所有值求和
    return exp_shifted / denom
    # 返回0-1的分布张量，每个值都是2/总3