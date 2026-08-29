import torch
import math
from torch import nn
from cs336_basics.transformerlm import TransformerLM
from BPE import train_bpe
from BPE.tokenizer import Tokenizer

def build_model(vocab_size: int, context_length: int, d_model: int, num_layers: int, num_heads: int, d_ff: int, rope_theta: float):
    
    return TransformerLM(
        vocab_size=vocab_size,
        context_length=context_length,
        d_model=d_model,
        num_layers=num_layers,
        num_heads=num_heads,
        d_ff=d_ff,
        rope_theta=rope_theta
    )

def tempsoftmax(x: torch.Tensor, temp: int):
    # 思路：整体处理，用dim处理同一行的值
    nu = torch.exp(x(dim=-1)/temp)
    de = torch.exp(torch.sum(x, dim=-1)/temp)
    return nu/de

def Top_p(x: torch.Tensor, temp: int, p: int):
    # 思路：整体处理，sum加同一行的值，但是因为需要if判断，so不知道怎么用
    result = tempsoftmax(x, temp)


def main():
    voacb, merge = train_bpe.train_bpe(
        input_path="data/TinyStoriesV2-GPT4-valid.txt",
        vocab_size=300,
        special_tokens=["<|endoftext|>"],
        desired_num_chunks=4,
    )
    tokenizer = Tokenizer(voacb, merge, special_tokens="<|endoftext|>")

    a = input()
    ids = tokenizer.encode(a)

    model = build_model()
    result = model(ids)
    so = Top_p(result)
    return tokenizer.decode(so)



