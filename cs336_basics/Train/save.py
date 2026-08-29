import torch
from torch import nn
from torch import optim

def save_checkpoint(model: nn.Module, optimizer: optim.Optimizer, iteration, out):  
    checkpoint = {
        "model" : model.state_dict(),
        "optimizer" : optimizer.state_dict(),
        "iteration" : iteration
    }
    torch.save(checkpoint, out)



