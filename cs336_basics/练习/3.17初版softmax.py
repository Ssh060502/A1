import torch

def softmax(x : torch.Tensor, i) -> torch.Tensor:
    m = max(x)
    new = tensor
    for j in x:
        j = j - m
        new.add(j)
    result = 0
    for n in new:
        result += torch.exp(n)
    aim = torch.exp(new[i])
    return aim / result
    
# 逻辑错误，分子应该是一个张量，而不是一个值
# result = 张量/求和张量，返回[0,1]的分布张量
    

