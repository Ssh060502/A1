import numpy as np
import torch

def get_batch(
    dataset: np.ndarray,
    batch_size: int,
    context_length: int,
    device: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    if dataset.ndim != 1:
        raise ValueError("dataset must be a 1D numpy array")
    if batch_size <= 0:
        raise ValueError("batch_size must be > 0")
    if context_length <= 0:
        raise ValueError("context_length must be > 0")
    if len(dataset) < context_length + 1:
        raise ValueError("dataset is too short for requested context_length")

    max_start = len(dataset) - context_length - 1
    starts = torch.randint(0, max_start + 1, (batch_size,))

    x = torch.stack(
        [torch.from_numpy(dataset[s : s + context_length]) for s in starts.tolist()],
        dim=0,
    ).long()

    y = torch.stack(
        [torch.from_numpy(dataset[s + 1 : s + context_length + 1]) for s in starts.tolist()],
        dim=0,
    ).long()

    return x.to(device), y.to(device)