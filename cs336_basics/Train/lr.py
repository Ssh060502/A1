import math

def lr_cosine_with_warmup(
    it: int,
    max_learning_rate: float,
    min_learning_rate: float,
    warmup_iters: int,
    cosine_cycle_iters: int,
) -> float:
    """
    线性 warmup + 余弦退火 + 之后常数最小学习率。

    it: 当前迭代步（从 0 开始，与你们测试里 range(25) 一致）
    warmup_iters: Tw
    cosine_cycle_iters: Tc（余弦段结束步，含该步）
    """
    alpha_max = max_learning_rate
    alpha_min = min_learning_rate
    Tw = warmup_iters
    Tc = cosine_cycle_iters

    if it < Tw:
        return (it / Tw) * alpha_max

    if it <= Tc:
        denom = Tc - Tw
        if denom == 0:
            return alpha_min
        progress = (it - Tw) / denom
        return alpha_min + 0.5 * (1.0 + math.cos(progress * math.pi)) * (
            alpha_max - alpha_min
        )

    return alpha_min