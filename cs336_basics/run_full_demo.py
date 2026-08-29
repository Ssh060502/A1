"""
端到端：BPE → train/valid.bin → 训练 → 生成

依赖：仓库根目录运行
  python run_full_pipeline.py <子命令> ...

子命令：
  prepare  --workdir ... --raw_train ... --raw_valid ...
  train    --train_bin ... --valid_bin ... --out_dir ... [--vocab_size_path ...]
  generate --workdir ... --ckpt ... --prompt "..."
  all      --workdir ... --raw_train ... --raw_valid ...   （= prepare + train）

说明：
- 不重新定义 Transformer，只 import cs336_basics.transformerlm.TransformerLM
- BPE 通过把 cs336_basics/BPE 加入 sys.path，复用你现有的 train_bpe / tokenizer / pretokenization
"""
from __future__ import annotations

import argparse
import pickle
import struct
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch import nn

# ---------------- 路径 ----------------
REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

BPE_DIR = REPO_ROOT / "cs336_basics" / "BPE"
if str(BPE_DIR) not in sys.path:
    sys.path.insert(0, str(BPE_DIR))

import BPE.train_bpe as train_bpe_mod  # noqa: E402
from BPE.tokenizer import Tokenizer  # noqa: E402

from cs336_basics.transformerlm import TransformerLM  # noqa: E402
from cs336_basics.Train import Dataloader, AdamW, cross_entropy, save, load, lr  # noqa: E402
from cs336_basics.Train.experiment_logger import ExperimentLogger  # noqa: E402
from cs336_basics import decoding  # noqa: E402

SPECIAL_TOKENS = ["<|endoftext|>"]
# ================= 作业 7.2.1 默认结构 =================
def default_model_kwargs(vocab_size: int) -> dict:
    return dict(
        vocab_size=vocab_size,
        context_length=256,
        d_model=512,
        num_layers=4,
        num_heads=16,
        d_ff=1344,
        rope_theta=10000.0,
    )

def total_tokens_to_iters(batch_size: int, context_length: int, target_tokens: int = 327_680_000) -> int:
    denom = batch_size * context_length
    return max(1, target_tokens // denom)

def build_model(**kwargs) -> nn.Module:
    return TransformerLM(**kwargs)

@torch.no_grad()
def estimate_loss(
    model: nn.Module,
    dataset: np.ndarray,
    batch_size: int,
    context_length: int,
    device: str,
    eval_steps: int,
) -> float:
    model.eval()
    losses: list[float] = []
    for _ in range(eval_steps):
        x, y = Dataloader.get_batch(dataset, batch_size, context_length, device)
        logits = model(x)
        loss = cross_entropy.cross_entropy_loss(
            logits.view(-1, logits.size(-1)), y.view(-1)
        )
        losses.append(loss.item())
    model.train()
    return float(np.mean(losses))


def save_bpe_artifacts(workdir: Path, vocab, merge, special_tokens: list[str]) -> None:
    path = workdir / "bpe_artifacts.pkl"
    payload = {
        "vocab": vocab,
        "merge": merge,
        "special_tokens": list(special_tokens),
    }
    with path.open("wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"[prepare] saved BPE artifacts -> {path}")

def load_bpe_artifacts(workdir: Path) -> tuple[dict, list, list[str]]:
    path = workdir / "bpe_artifacts.pkl"
    if not path.is_file():
        raise FileNotFoundError(f"缺少 {path}，请先运行 prepare")
    with path.open("rb") as f:
        payload = pickle.load(f)
    return payload["vocab"], payload["merge"], list(payload.get("special_tokens", SPECIAL_TOKENS))

def _write_token_bin_uint16(path: Path, token_ids: list[int]) -> None:
    if any(t < 0 or t > 65535 for t in token_ids):
        raise ValueError("token id 超出 uint16：请缩小词表或改成 int32 存盘逻辑")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        for t in token_ids:
            f.write(struct.pack("<H", int(t)))

def tokenize_file_to_bin(raw_path: Path, out_bin: Path, tokenizer: Tokenizer) -> None:
    ids: list[int] = []
    with raw_path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            ids.extend(tokenizer.encode(line + "\n"))
    _write_token_bin_uint16(out_bin, ids)

def cmd_prepare(args: argparse.Namespace) -> None:
    workdir = Path(args.workdir)
    workdir.mkdir(parents=True, exist_ok=True)

    raw_train = Path(args.raw_train)
    raw_valid = Path(args.raw_valid)
    if not raw_train.is_file() or not raw_valid.is_file():
        raise FileNotFoundError("raw_train / raw_valid 必须是存在的文本文件路径")

    vocab, merge = train_bpe_mod.train_bpe(
        input_path=str(raw_train),
        vocab_size=args.vocab_size,
        special_tokens=SPECIAL_TOKENS,
        desired_num_chunks=args.desired_num_chunks,
    )
    tokenizer = Tokenizer(vocab, merge, special_tokens=SPECIAL_TOKENS)

    save_bpe_artifacts(workdir, vocab, merge, SPECIAL_TOKENS)

    vs_path = workdir / "vocab_size.txt"
    vs_path.write_text(str(len(tokenizer.vocab)), encoding="utf-8")
    print(f"[prepare] vocab_size={len(tokenizer.vocab)} -> {vs_path}")

    train_bin = workdir / "train.bin"
    valid_bin = workdir / "valid.bin"
    print(f"[prepare] tokenize train -> {train_bin}")
    tokenize_file_to_bin(raw_train, train_bin, tokenizer)
    print(f"[prepare] tokenize valid -> {valid_bin}")
    tokenize_file_to_bin(raw_valid, valid_bin, tokenizer)

def cmd_train(args: argparse.Namespace) -> None:
    device = args.device
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    vocab_size = args.vocab_size
    if args.vocab_size_path is not None:
        vocab_size = int(Path(args.vocab_size_path).read_text(encoding="utf-8").strip())

    mk = default_model_kwargs(vocab_size)
    context_length = mk["context_length"]

    np_dtype = (
        np.uint16
        if args.dtype == "uint16"
        else (np.int32 if args.dtype == "int32" else np.int64)
    )
    train_data = np.memmap(args.train_bin, dtype=np_dtype, mode="r")
    valid_data = np.memmap(args.valid_bin, dtype=np_dtype, mode="r")

    model = build_model(**mk).to(device)

    optimizer = AdamW.AdamW(
        model.parameters(),
        lr=args.lr,
        betas=tuple(args.betas),
        eps=args.eps,
        weight_decay=args.weight_decay,
    )

    run_name = args.run_name or datetime.now().strftime("run_%Y%m%d_%H%M%S")
    logger = ExperimentLogger(out_dir=str(out_dir), run_name=run_name, config=vars(args))
    print(f"[logger] run dir: {logger.run_dir}")

    start_it = 0
    if args.resume is not None and Path(args.resume).exists():
        start_it = load.load_checkpoint(args.resume, model, optimizer)
        print(f"[resume] {args.resume} -> start_it={start_it}")

    max_iters = args.max_iters
    if max_iters is None:
        max_iters = total_tokens_to_iters(args.batch_size, context_length)
    cosine_cycle = args.cosine_cycle_iters
    if cosine_cycle is None:
        cosine_cycle = max_iters

    for it in range(start_it, max_iters):
        cur_lr = lr.lr_cosine_with_warmup(
            it=it,
            max_learning_rate=args.lr,
            min_learning_rate=args.min_lr,
            warmup_iters=args.warmup_iters,
            cosine_cycle_iters=cosine_cycle,
        )
        for g in optimizer.param_groups:
            g["lr"] = cur_lr

        x, y = Dataloader.get_batch(train_data, args.batch_size, context_length, device)
        logits = model(x)
        loss = cross_entropy.cross_entropy_loss(
            logits.view(-1, logits.size(-1)), y.view(-1)
        )

        optimizer.zero_grad()
        loss.backward()
        if args.grad_clip and args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()

        tokens_seen = (it + 1) * args.batch_size * context_length

        if it % args.log_every == 0:
            print(f"[iter {it:6d}] train_loss={loss.item():.4f} lr={cur_lr:.6e}")
            logger.log(
                step=it,
                split="train",
                loss=loss.item(),
                lr=cur_lr,
                tokens_seen=tokens_seen,
            )

        if it % args.eval_every == 0:
            val_loss = estimate_loss(
                model,
                valid_data,
                args.batch_size,
                context_length,
                device,
                args.eval_steps,
            )
            print(f"[iter {it:6d}] valid_loss={val_loss:.4f}")
            logger.log(
                step=it,
                split="valid",
                loss=val_loss,
                lr=cur_lr,
                tokens_seen=tokens_seen,
            )

        if it > 0 and it % args.save_every == 0:
            ckpt = out_dir / f"ckpt_{it}.pt"
            save.save_checkpoint(model, optimizer, it, str(ckpt))
            print(f"[save] {ckpt}")

    final_ckpt = out_dir / "ckpt_final.pt"
    save.save_checkpoint(model, optimizer, max_iters, str(final_ckpt))
    print(f"[done] {final_ckpt}")

    logger.finalize(final_step=max_iters)


def cmd_generate(args: argparse.Namespace) -> None:
    device = args.device
    workdir = Path(args.workdir)

    vocab, merge, specials = load_bpe_artifacts(workdir)
    tokenizer = Tokenizer(vocab, merge, special_tokens=specials)
    vocab_size = len(tokenizer.vocab)

    mk = default_model_kwargs(vocab_size)
    model = build_model(**mk).to(device)
    optimizer = AdamW.AdamW(model.parameters(), lr=1e-4)
    load.load_checkpoint(args.ckpt, model, optimizer)

    ids = tokenizer.encode(args.prompt)
    prompt_tokens = torch.tensor(ids, dtype=torch.long, device=device)

    eos_id = None
    for tid, piece in tokenizer.vocab.items():
        if piece == b"<|endoftext|>":
            eos_id = tid
            break

    out = decoding.decode(
        model,
        prompt_tokens,
        max_new_tokens=args.max_new_tokens,
        eos_token_id=eos_id,
        temperature=args.temperature,
        top_p=args.top_p,
        context_length=mk["context_length"],
    )

    if out.dim() == 2:
        flat = out[0].tolist()
    else:
        flat = out.tolist()

    text = tokenizer.decode(flat)
    print(text)


def cmd_all(args: argparse.Namespace) -> None:
    workdir = Path(args.workdir)
    p_args = argparse.Namespace(
        workdir=str(workdir),
        raw_train=args.raw_train,
        raw_valid=args.raw_valid,
        vocab_size=args.vocab_size,
        desired_num_chunks=args.desired_num_chunks,
    )
    cmd_prepare(p_args)

    t_args = argparse.Namespace(
        train_bin=str(workdir / "train.bin"),
        valid_bin=str(workdir / "valid.bin"),
        out_dir=str(workdir / "ckpts"),
        vocab_size=args.vocab_size,
        vocab_size_path=str(workdir / "vocab_size.txt"),
        dtype="uint16",
        batch_size=args.batch_size,
        max_iters=args.max_iters,
        lr=args.lr,
        min_lr=args.min_lr,
        warmup_iters=args.warmup_iters,
        cosine_cycle_iters=args.cosine_cycle_iters,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
        log_every=args.log_every,
        eval_every=args.eval_every,
        eval_steps=args.eval_steps,
        save_every=args.save_every,
        resume=args.resume,
        run_name=args.run_name,
        device=args.device,
    )
    if t_args.max_iters is None:
        t_args.max_iters = total_tokens_to_iters(t_args.batch_size, 256)
    if t_args.cosine_cycle_iters is None:
        t_args.cosine_cycle_iters = t_args.max_iters

    cmd_train(t_args)

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="BPE → train.bin → train LM → generate")
    sub = p.add_subparsers(dest="cmd", required=True)

    # ---- prepare ----
    sp = sub.add_parser("prepare", help="train BPE + save tokenizer artifacts + write train/valid.bin")
    sp.add_argument("--workdir", type=str, required=True)
    sp.add_argument("--raw_train", type=str, required=True)
    sp.add_argument("--raw_valid", type=str, required=True)
    sp.add_argument("--vocab_size", type=int, default=10_000)
    sp.add_argument("--desired_num_chunks", type=int, default=4)
    sp.set_defaults(func=cmd_prepare)

    # ---- train ----
    st = sub.add_parser("train", help="train TransformerLM on memmapped token bins")
    st.add_argument("--train_bin", type=str, required=True)
    st.add_argument("--valid_bin", type=str, required=True)
    st.add_argument("--out_dir", type=str, required=True)
    st.add_argument("--vocab_size", type=int, default=10_000)
    st.add_argument("--vocab_size_path", type=str, default=None)
    st.add_argument("--dtype", type=str, default="uint16", choices=["uint16", "int32", "int64"])
    st.add_argument("--batch_size", type=int, default=32)
    st.add_argument("--max_iters", type=int, default=None)
    st.add_argument("--lr", type=float, default=3e-4)
    st.add_argument("--min_lr", type=float, default=3e-5)
    st.add_argument("--warmup_iters", type=int, default=200)
    st.add_argument("--cosine_cycle_iters", type=int, default=None)
    st.add_argument("--betas", type=float, nargs=2, default=(0.9, 0.999))
    st.add_argument("--eps", type=float, default=1e-8)
    st.add_argument("--weight_decay", type=float, default=0.1)
    st.add_argument("--grad_clip", type=float, default=1.0)
    st.add_argument("--log_every", type=int, default=50)
    st.add_argument("--eval_every", type=int, default=200)
    st.add_argument("--eval_steps", type=int, default=20)
    st.add_argument("--save_every", type=int, default=500)
    st.add_argument("--resume", type=str, default=None)
    st.add_argument("--run_name", type=str, default=None)
    st.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    st.set_defaults(func=cmd_train)

    # ---- generate ----
    sg = sub.add_parser("generate", help="load ckpt + same BPE + decoding.decode")
    sg.add_argument("--workdir", type=str, required=True, help="directory with bpe_artifacts.pkl")
    sg.add_argument("--ckpt", type=str, required=True)
    sg.add_argument("--prompt", type=str, required=True)
    sg.add_argument("--max_new_tokens", type=int, default=128)
    sg.add_argument("--temperature", type=float, default=0.9)
    sg.add_argument("--top_p", type=float, default=0.95)
    sg.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    sg.set_defaults(func=cmd_generate)

    # ---- all ----
    sa = sub.add_parser("all", help="prepare then train (same workdir layout)")
    sa.add_argument("--workdir", type=str, required=True)
    sa.add_argument("--raw_train", type=str, required=True)
    sa.add_argument("--raw_valid", type=str, required=True)
    sa.add_argument("--vocab_size", type=int, default=10_000)
    sa.add_argument("--desired_num_chunks", type=int, default=4)
    sa.add_argument("--batch_size", type=int, default=32)
    sa.add_argument("--max_iters", type=int, default=None)
    sa.add_argument("--lr", type=float, default=3e-4)
    sa.add_argument("--min_lr", type=float, default=3e-5)
    sa.add_argument("--warmup_iters", type=int, default=200)
    sa.add_argument("--cosine_cycle_iters", type=int, default=None)
    sa.add_argument("--weight_decay", type=float, default=0.1)
    sa.add_argument("--grad_clip", type=float, default=1.0)
    sa.add_argument("--log_every", type=int, default=50)
    sa.add_argument("--eval_every", type=int, default=200)
    sa.add_argument("--eval_steps", type=int, default=20)
    sa.add_argument("--save_every", type=int, default=500)
    sa.add_argument("--resume", type=str, default=None)
    sa.add_argument("--run_name", type=str, default=None)
    sa.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    sa.set_defaults(func=cmd_all)

    return p

def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)

if __name__ == "__main__":
    main()