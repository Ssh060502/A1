import torch
from torch import Tensor, nn

def softmax_with_temperature(logits: Tensor, temperature: float = 1.0, dim: int = -1) -> Tensor:
    if temperature <= 0:
        raise ValueError("temperature must be > 0")
    return torch.softmax(logits / temperature, dim=dim)

def sample_top_p(probs: Tensor, top_p: float = 1.0) -> Tensor:
    if not (0 < top_p <= 1.0):
        raise ValueError("top_p must be in (0, 1]")

    # Fast path: no truncation
    if top_p >= 1.0:
        return torch.multinomial(probs, num_samples=1).squeeze(-1)

    sorted_probs, sorted_idx = torch.sort(probs, dim=-1, descending=True)
    cumsum_probs = torch.cumsum(sorted_probs, dim=-1)

    # Keep prefix whose cumulative prob <= top_p
    keep_mask = cumsum_probs <= top_p
    # Always keep at least one token
    keep_mask[..., 0] = True
    first_over_p = (~keep_mask).float().cumsum(dim=-1) == 1
    # 找到第一个大于p的element
    keep_mask = keep_mask | first_over_p
    # 把这个element和keep_mask合并

    filtered_probs = torch.where(keep_mask, sorted_probs, torch.zeros_like(sorted_probs))
    # 在keep_mask里True的位置取sorted_probs(原值），False的位置取0
    denom = filtered_probs.sum(dim=-1, keepdim=True)
    filtered_probs = filtered_probs / denom

    # Sample in sorted space, then map back to original vocab ids
    sample_in_sorted = torch.multinomial(filtered_probs, num_samples=1)
    # 随机抽取一个排序后的位置
    sampled_idx = torch.gather(sorted_idx, dim=-1, index=sample_in_sorted).squeeze(-1)
    # 位置对位置的映射，index为排序后的位置，映射之前的位置，sampled_idx是排序前的位置索引
    return sampled_idx


def sample_next_token(logits: Tensor, temperature: float = 1.0, top_p: float = 1.0) -> Tensor:
    probs = softmax_with_temperature(logits, temperature=temperature, dim=-1)
    return sample_top_p(probs, top_p=top_p)

@torch.no_grad()
def decode(
    model: nn.Module,
    prompt_tokens: Tensor,
    max_new_tokens: int,
    *,
    eos_token_id: int | None = None,
    temperature: float = 1.0,
    top_p: float = 1.0,
    context_length: int | None = None,
) -> Tensor:
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens must be >= 0")

    was_1d = prompt_tokens.dim() == 1
    if was_1d:
        tokens = prompt_tokens.unsqueeze(0)  # (1, T)
    elif prompt_tokens.dim() == 2:
        tokens = prompt_tokens  # (B, T)
    else:
        raise ValueError("prompt_tokens must have shape (seq,) or (batch, seq)")

    if tokens.dtype != torch.long:
        tokens = tokens.long()

    device = next(model.parameters()).device
    tokens = tokens.to(device)

    model.eval()
    finished = torch.zeros(tokens.size(0), dtype=torch.bool, device=device)

    for _ in range(max_new_tokens):
        model_input = tokens if context_length is None else tokens[:, -context_length:]
        logits = model(model_input)              # (B, T_cur, V)
        next_token_logits = logits[:, -1, :]    # (B, V)
        next_token = sample_next_token(
            next_token_logits, temperature=temperature, top_p=top_p
        )                                        # (B,)

        if eos_token_id is not None:
            eos_fill = torch.full_like(next_token, eos_token_id)
            next_token = torch.where(finished, eos_fill, next_token)
            finished = finished | (next_token == eos_token_id)

        tokens = torch.cat([tokens, next_token.unsqueeze(-1)], dim=-1)

        if eos_token_id is not None and torch.all(finished):
            break

    return tokens.squeeze(0) if was_1d else tokens