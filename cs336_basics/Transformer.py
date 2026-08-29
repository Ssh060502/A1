from BPE import train_bpe
from BPE.tokenizer import Tokenizer
from cs336_basics.transformerlm import TransformerLM
from cs336_basics import decoding
from cs336_basics.embedding import Embedding
from Train import AdamW, cross_entropy, Dataloader, lr

def main():
    voacb, merge = train_bpe.train_bpe(
        input_path="data/TinyStoriesV2-GPT4-valid.txt",
        vocab_size=300,
        special_tokens=["<|endoftext|>"],
        desired_num_chunks=4,
    )
    tokenizer = Tokenizer(voacb, merge, special_tokens="<|endoftext|>")

    ids = tokenizer.encode("hello world")

    model = TransformerLM(vocab_size=10000, context_length=256, 
                        d_model=512, num_layers=4, 
                        num_heads=16, d_ff=1344, rope_theta=10000)
    
    optimizer = AdamW(
        model.parameters(),
        lr=1e-3,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=0.01
    )

    for it in range(5):
        # LR schedule
        cur_lr = lr.lr_cosine_with_warmup(
            it=it,
            max_learning_rate=args.lr,
            min_learning_rate=args.min_lr,
            warmup_iters=args.warmup_iters,
            cosine_cycle_iters=args.cosine_cycle_iters,
        )
        for group in optimizer.param_groups:
            group["lr"] = cur_lr

        # train step
        x, y = Dataloader.get_batch(train_data, args.batch_size, args.context_length, args.device)
        logits = model(x)
        loss = cross_entropy.cross_entropy_loss(logits.view(-1, logits.size(-1)), y.view(-1))

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    
    emb = Embedding(10000, 512)
    prompt_token = emb(ids)
    index = decoding.decode(model, prompt_token, 10)
    return tokenizer.decode(index)