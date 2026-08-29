from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import torch

# 保证能从 cs336_basics 根导入 BPE / Train / decoding
_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from BPE import train_bpe as train_bpe_mod
from BPE.tokenizer import Tokenizer
from Train import AdamW, cross_entropy, Dataloader, lr
from transformerlm import TransformerLM
import decoding

def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    repo_root = _HERE.parent
    data_path = repo_root / "data" / "TinyStoriesV2-GPT4-valid.txt"
    if not data_path.is_file():
        raise FileNotFoundError(f"找不到语料: {data_path}")

    # 1) BPE
    vocab, merge = train_bpe_mod.train_bpe(
        input_path=str(data_path),
        vocab_size=300,
        special_tokens=["<|endoftext|>"],
        desired_num_chunks=4,
    )

    # 2) Tokenizer（special_tokens 用 list，与 __init__ 一致）
    tokenizer = Tokenizer(vocab, merge, special_tokens=["<|endoftext|>"])
    vocab_size = len(tokenizer.vocab)

    # 3) 造一小段训练用 token 序列（演示用：读文件前一段再 encode）
    raw = data_path.read_text(encoding="utf-8", errors="replace")[:500_000]
    train_ids = tokenizer.encode(raw)
    if len(train_ids) < 512:
        train_ids = train_ids * (512 // len(train_ids) + 1)
    train_data = np.asarray(train_ids, dtype=np.int64)

    # 4) 模型（vocab_size 必须与 tokenizer 一致）
    context_length = 64
    batch_size = 4
    model = TransformerLM(
        vocab_size=vocab_size,
        context_length=context_length,
        d_model=256,
        num_layers=2,
        num_heads=8,
        d_ff=512,
        rope_theta=10000.0,
    ).to(device)

    optimizer = AdamW.AdamW(
        model.parameters(),
        lr=1e-3,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=0.01,
    )

    max_lr = 1e-3
    min_lr = 1e-4
    warmup_iters = 2
    cosine_cycle_iters = 10

    # 5) 训练若干步
    n_train_steps = 5
    for it in range(n_train_steps):
        cur_lr = lr.lr_cosine_with_warmup(
            it=it,
            max_learning_rate=max_lr,
            min_learning_rate=min_lr,
            warmup_iters=warmup_iters,
            cosine_cycle_iters=cosine_cycle_iters,
        )
        for group in optimizer.param_groups:
            group["lr"] = cur_lr

        x, y = Dataloader.get_batch(
            train_data, batch_size, context_length, device
        )
        logits = model(x)
        loss = cross_entropy.cross_entropy_loss(
            logits.view(-1, logits.size(-1)), y.view(-1)
        )

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        print(f"[train] step={it} loss={loss.item():.4f} lr={cur_lr:.6e}")

    # 6) 生成：prompt 用 token id 张量，不要用 Embedding 输出
    prompt = "hello world"
    ids = tokenizer.encode(prompt)
    prompt_tokens = torch.tensor(ids, dtype=torch.long, device=device)

    eos_id = None
    for tid, piece in tokenizer.vocab.items():
        if piece == b"<|endoftext|>":
            eos_id = tid
            break

    out_ids = decoding.decode(
        model,
        prompt_tokens,
        max_new_tokens=20,
        eos_token_id=eos_id,
        temperature=0.9,
        top_p=0.95,
        context_length=context_length,
    )

    # decode 可能返回 1D 或 2D
    if out_ids.dim() == 2:
        flat = out_ids[0].tolist()
    else:
        flat = out_ids.tolist()

    text = tokenizer.decode(flat)
    print("[gen]", repr(text))


if __name__ == "__main__":
    main()