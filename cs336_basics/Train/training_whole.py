import argparse
import os
from pathlib import Path
from datetime import datetime
import numpy as np
import torch
from torch import nn
from cs336_basics.Train import Dataloader, AdamW, cross_entropy, save, load, lr
from cs336_basics.Train.experiment_logger import ExperimentLogger
from cs336_basics.transformerlm import TransformerLM

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CS336 training loop")

    # data
    parser.add_argument("--train_data", type=str, required=True, help="Path to train.bin/.npy (token ids)")
    parser.add_argument("--valid_data", type=str, required=True, help="Path to valid.bin/.npy (token ids)")
    parser.add_argument("--dtype", type=str, default="uint16", choices=["uint16", "int32", "int64"])

    # model
    parser.add_argument("--vocab_size", type=int, required=True)
    parser.add_argument("--context_length", type=int, default=256)
    parser.add_argument("--d_model", type=int, default=512)
    parser.add_argument("--num_layers", type=int, default=8)
    parser.add_argument("--num_heads", type=int, default=8)
    parser.add_argument("--d_ff", type=int, default=2048)
    parser.add_argument("--rope_theta", type=float, default=10000.0)

    # optimization
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--max_iters", type=int, default=5000)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--min_lr", type=float, default=3e-5)
    parser.add_argument("--warmup_iters", type=int, default=200)
    parser.add_argument("--cosine_cycle_iters", type=int, default=5000)
    parser.add_argument("--betas", type=float, nargs=2, default=(0.9, 0.999))
    parser.add_argument("--eps", type=float, default=1e-8)
    parser.add_argument("--weight_decay", type=float, default=0.1)
    parser.add_argument("--grad_clip", type=float, default=1.0)

    # logging / eval / ckpt
    parser.add_argument("--log_every", type=int, default=50)
    parser.add_argument("--eval_every", type=int, default=200)
    parser.add_argument("--eval_steps", type=int, default=20)
    parser.add_argument("--save_every", type=int, default=500)
    parser.add_argument("--out_dir", type=str, default="checkpoints")
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--run_name", type=str, default=None, help="Optional custom run name")

    # device
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")

    return parser.parse_args()

def build_model(args: argparse.Namespace) -> nn.Module:
    return TransformerLM(
        vocab_size=args.vocab_size,
        context_length=args.context_length,
        d_model=args.d_model,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        d_ff=args.d_ff,
        rope_theta=args.rope_theta,
    )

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
    losses = []
    for _ in range(eval_steps):
        x, y = Dataloader.get_batch(dataset, batch_size, context_length, device)
        logits = model(x)
        loss = cross_entropy.cross_entropy_loss(logits.view(-1, logits.size(-1)), y.view(-1))
        losses.append(loss.item())
    model.train()
    return float(np.mean(losses))

def main() -> None:
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    run_name = datetime.now().strftime("run_%Y%m%d_%H%M%S")
    logger = ExperimentLogger(out_dir=args.out_dir, run_name=run_name, config=vars(args))
    print(f"[logger] run dir: {logger.run_dir}")

    np_dtype = np.uint16 if args.dtype == "uint16" else (np.int32 if args.dtype == "int32" else np.int64)
    train_data = np.memmap(args.train_data, dtype=np_dtype, mode="r")
    valid_data = np.memmap(args.valid_data, dtype=np_dtype, mode="r")

    model = build_model(args).to(args.device)

    optimizer = AdamW.AdamW(
        model.parameters(),
        lr=args.lr,
        betas=tuple(args.betas),
        eps=args.eps,
        weight_decay=args.weight_decay,
    )

    start_it = 0
    if args.resume is not None and Path(args.resume).exists():
        start_it = load.load_checkpoint(args.resume, model, optimizer)
        print(f"[resume] loaded from {args.resume}, start iteration = {start_it}")

    for it in range(start_it, args.max_iters):
        cur_lr = lr.lr_cosine_with_warmup(
            it=it,
            max_learning_rate=args.lr,
            min_learning_rate=args.min_lr,
            warmup_iters=args.warmup_iters,
            cosine_cycle_iters=args.cosine_cycle_iters,
        )
        for group in optimizer.param_groups:
            group["lr"] = cur_lr

        x, y = Dataloader.get_batch(train_data, args.batch_size, args.context_length, args.device)
        logits = model(x)
        loss = cross_entropy.cross_entropy_loss(logits.view(-1, logits.size(-1)), y.view(-1))

        optimizer.zero_grad()
        loss.backward()
        if args.grad_clip is not None and args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()

        tokens_seen = (it + 1) * args.batch_size * args.context_length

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
                model=model,
                dataset=valid_data,
                batch_size=args.batch_size,
                context_length=args.context_length,
                device=args.device,
                eval_steps=args.eval_steps,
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
            ckpt_path = os.path.join(args.out_dir, f"ckpt_{it}.pt")
            save.save_checkpoint(model, optimizer, it, ckpt_path)
            print(f"[save] {ckpt_path}")

    final_ckpt = os.path.join(args.out_dir, "ckpt_final.pt")
    save.save_checkpoint(model, optimizer, args.max_iters, final_ckpt)
    print(f"[done] final checkpoint saved to {final_ckpt}")

    logger.finalize(final_step=args.max_iters)