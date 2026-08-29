import torch
from torch import nn
from torch import optim

def load_checkpoint(src, model : nn.Module, optimizer : optim.Optimizer):
    checkpoint = torch.load(src, map_location="cpu")
    model.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    return int(checkpoint["iteration"])