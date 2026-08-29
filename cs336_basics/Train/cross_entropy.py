import torch
from torch import Tensor


def cross_entropy_loss(
    logits: Tensor,
    targets: Tensor,
) -> Tensor:
    """
    多类交叉熵（数值稳定版），对 batch 取平均。

    Args:
        logits: (batch_size, num_classes)，未 softmax 的分数
        targets: (batch_size,)，每个元素是 [0, num_classes-1] 的类别下标

    Returns:
        标量张量：平均交叉熵
    """
    logsumexp = torch.logsumexp(logits, dim=-1, keepdim=True)
    log_probs = logits - logsumexp
    nll = -log_probs.gather(dim=-1, index=targets.unsqueeze(-1).long()).squeeze(-1)
    return nll.mean()