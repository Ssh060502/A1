import torch
from collections.abc import Iterable
def run_gradient_clipping(parameters: Iterable[torch.nn.Parameter], max_l2_norm: float) -> None:
    eps = 1e-6
    params = list(parameters)
    grads = [p.grad for p in params if p.grad is not None]
    if not grads:
        return
    with torch.no_grad():
        total_norm = torch.norm(torch.stack([g.norm(2) for g in grads]), 2)
        # 先对每一个g求L2，记作标量ri，再对所有ri求L2
        clip_coef = max_l2_norm / (total_norm + eps)
        if clip_coef < 1.0:
            for g in grads:
                g.mul_(clip_coef)

        # torch_norm > M, clip_coef < 1.0，进入缩放
        # torch_norm < M, clip_coef > 1.0，不进入缩放