import numpy as np
import torch
from torch import Tensor
from torch import nn
import Dataloader, AdamW, cross_entropy, save
from typing import Any, Callable, Iterable, Optional

class Train(nn.Module):
    def __init__(self, logits, targets, iteration, model: nn.Module, dataset: np.ndarray, batch_size: int, context_length: int, device: str, params: Iterable[Tensor], 
                 lr: float = 1e-3, betas: tuple[float, float] = (0.9, 0.999), eps: float = 1e-8, weight_decay: float = 0.01):
        super().__init__()
        self.dataloader = Dataloader.get_batch(dataset, batch_size, context_length, device)
        self.model = model
        self.optimizer = AdamW(model.parameters(), lr, betas, eps, weight_decay)
        self.loss_function = cross_entropy.cross_entropy_loss(logits, targets)
        self.save = save.save_checkpoint(model, self.optimizer, iteration)
    def forward(self, iteration):
        optim = self.optimizer
        for data in self.dataloader:
            self.model(data)
            optim.zero_grad()
            loss = self.loss_function
            loss.backward()
            optim.step()
        self.save

        
            
            