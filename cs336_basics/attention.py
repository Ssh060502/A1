import math
from typing import Optional

import torch
from torch import Tensor


def scaled_dot_product_attention(
    Q: Tensor,
    K: Tensor,
    V: Tensor,
    mask: Optional[Tensor] = None,
) -> Tensor:
    """
    Args:
        Q: Tensor of shape "... queries d_k"
        K: Tensor of shape "... keys d_k"
        V: Tensor of shape "... values d_v"
        mask: Optional boolean tensor of shape "... queries keys".
              True means "allow attention to this key", False means "mask out".

    Returns:
        Tensor of shape "... queries d_v"
    """
    d_k = Q.shape[-1]
    scores = (Q @ K.transpose(-2, -1)) / math.sqrt(d_k)  # "... queries keys"
    # (queries, d_k) @ (d_k, keys) = (queries, keys)
    # 或者是(seq_len, d_k) @ (d_k, seq_len) = (seq_len, seq_len)
    # 一般情况下 queries == keys == seq_len, 但有时QK来自不同的序列，e.g.decoder-only
    if mask is not None: # 默认mask是None, 但如果有mask的话(not None), 添加掩码
        # Mask out by adding -inf so softmax probability becomes 0.
        scores = scores.masked_fill(~mask, float("-inf")) #True的位置不动，False的位置填负无穷

    attn = torch.softmax(scores, dim=-1)  # "... queries keys"
    return attn @ V  # "... queries d_v"
    # (queries, keys) @ (keys, d_v) = (queries, d_v)
    # 或者是(seq_len, seq_len) @ (seq_len, d_v) = (seq_len, d_v)