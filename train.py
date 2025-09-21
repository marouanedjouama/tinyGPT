import torch
import torch.nn as nn
from transformer.model import Transformer
import numpy as np
import random
import os
from time import time
import tiktoken
from copy import deepcopy
from nn_modules.utils import count_parameters, update_ema
from pathlib import Path
from loguru import logger
from datetime import datetime
from contextlib import nullcontext


device = "cuda" if torch.cuda.is_available() else "cpu"
seed = 42
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)


BASE_DIR = Path(__file__).resolve().parent
checkpoints_dir = os.path.join(BASE_DIR, "checkpoints")
os.makedirs(checkpoints_dir, exist_ok=True)
logging_dir = os.path.join(BASE_DIR, "logs")
os.makedirs(logging_dir, exist_ok=True)


# train w/ mixed precision: faster, less mem consumption
grad_scaler = torch.amp.GradScaler(device)
dtype = "float16"  # 'float32', 'bfloat16'
ptdtype = {
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
}[dtype]
forward_pass_context = (
    nullcontext()
    if device == "cpu"
    else torch.autocast(device_type=device, dtype=ptdtype)
)


# train hyperparams
steps = 2500
batch_size = 64
grad_accum_steps = 2
lr = 3e-4
wd = 1e-4
betas = (0.9, 0.99)
ema_decay = 0.9
log_freq = 100
eval_freq = 500
eval_batches = batch_size * 2
clip_norm = True
save_checkpoint = True

dataset = "shakespeare_char" # "shakespeare" or "shakespeare_char"
enc = tiktoken.get_encoding("gpt2")


# model hyperparams
args = dict(
    act_fn="gelu",
    bias=True,
    dim=384,
    n_layers=6,
    n_heads=6,
    vocab_size=enc.n_vocab if dataset == "shakespeer" else 65,
    ffn_dim_multiplier=4,
    max_seq_len=256,
    dropout=0.2,
)


# data
data_dir = os.path.join(BASE_DIR, "data")
dataset_dir = os.path.join(data_dir, dataset)

def get_batch(split, num_batches=1):
    # We recreate np.memmap every batch to avoid a memory leak, as per
    # https://stackoverflow.com/questions/45132940/numpy-memmap-memory-usage-want-to-iterate-once/61472122#61472122
    if split == "train":
        data = np.memmap(
            os.path.join(dataset_dir, "train.bin"), dtype=np.uint16, mode="r"
        )
    else:
        data = np.memmap(os.path.join(dataset_dir, "val.bin"), dtype=np.uint16, mode="r")

    ix = torch.randint(len(data) - args["max_seq_len"], (batch_size * num_batches,))
    x = torch.stack(
        [torch.tensor((data[i : i + args["max_seq_len"]]).astype(np.int64)) for i in ix]
    )
    y = torch.stack(
        [
            torch.tensor((data[i + 1 : i + 1 + args["max_seq_len"]]).astype(np.int64))
            for i in ix
        ]
    )
    if device == "cuda":
        # pin arrays x,y, which allows us to move them to GPU asynchronously (non_blocking=True)
        x, y = x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(
            device, non_blocking=True
        )
    else:
        x, y = x.to(device), y.to(device)
    return x, y


# model
model = Transformer(args).to(device)
ema = deepcopy(model).to(device)  # Create an EMA of the model for use after training
for p in ema.parameters():
    p.requires_grad = False
ema.eval()  # EMA model should always be in eval mode


opt = torch.optim.AdamW(
    model.parameters(), lr=lr, betas=betas, weight_decay=wd, fused=True
)
loss_fn = nn.CrossEntropyLoss()


# configure logging
logger.remove()
logger.add(
    sink=lambda msg: print(msg, end=""),
    format="{message}",
)
timestamp = datetime.now().strftime("%Y_%m_%d_%H%M%S")
logging_path = os.path.join(logging_dir, f"{timestamp}.log")
logger.add(logging_path, format="{time:YYYY-MM-DD HH:mm:ss} | {level} | {message}")

logger.info("=====================================================")
logger.info("training setup:")
logger.info(f"  - num model parameters: {count_parameters(model):,}")
logger.info(f"  - steps: {steps}")
logger.info(f"  - batch_size: {batch_size}")
logger.info(f"  - grad_accum_steps: {grad_accum_steps}")
logger.info(f"  - dtype: {dtype}")
logger.info(f"  - lr: {lr}")
logger.info(f"  - wd: {wd}")
logger.info(f"  - betas: {betas}")
logger.info(f"  - clip_norm: {clip_norm}")
logger.info("=====================================================")
logger.info("model params:")
logger.info(f'  - act_fn: {args["act_fn"]}')
logger.info(f'  - bias: {args["bias"]}')
logger.info(f'  - dim: {args["dim"]}')
logger.info(f'  - n_layers: {args["n_layers"]}')
logger.info(f'  - n_heads: {args["n_heads"]}')
logger.info(f'  - vocab_size: {args["vocab_size"]}')
logger.info(f'  - ffn_dim_multiplier: {args["ffn_dim_multiplier"]}')
logger.info(f'  - max_seq_len: {args["max_seq_len"]}')
logger.info(f'  - dropout: {args["dropout"]}')
logger.info("=====================================================")


# training loop
best_loss = float("inf")
running_loss = 0.0
for step in range(steps):
    model.train()
    start_time = time()

    for _ in range(grad_accum_steps):

        X, Y = get_batch("train")
        with forward_pass_context:
            output = model(X)
            
            # reshape for cross entropy loss
            output = output.view(-1, args["vocab_size"])  # (N, C)
            Y = Y.view(-1)  # (C,)
            loss = loss_fn(output, Y)

        running_loss += loss.item()
        loss /= grad_accum_steps
        # loss.backward()
        grad_scaler.scale(loss).backward()

        
    grad_scaler.unscale_(opt)
    max_norm = 1.0 if clip_norm else float("inf")
    total_norm = nn.utils.clip_grad_norm_(model.parameters(), max_norm)

    # opt.step()
    grad_scaler.step(opt)
    grad_scaler.update()
    opt.zero_grad()
    update_ema(ema, model, ema_decay)

    # loggingg
    if (step + 1) % log_freq == 0:

        avg_loss = running_loss / (log_freq * grad_accum_steps)
        step_time = (time() - start_time) / (log_freq * grad_accum_steps)
        logger.info(
            f"step [{step + 1}/{steps}] | avg Loss: {avg_loss:.4f} | norm: {total_norm:.3f} |  step time: {step_time:.5f}s"
        )
        running_loss = 0.0
        start_time = time()

    # evaluation loop
    if (step + 1) % eval_freq == 0:

        model.eval()
        test_loss = 0.0
        logger.info("Evaluating...")
        with torch.no_grad():
            X, Y = get_batch("test", num_batches=eval_batches)
            X_chunks = X.chunk(eval_batches, 0)
            Y_chunks = Y.chunk(eval_batches, 0)

            for X, Y in zip(X_chunks, Y_chunks):

                with forward_pass_context:
                    output = model(X)

                    # reshape for cross entropy loss
                    output = output.view(-1, args["vocab_size"])  # (N, C)
                    Y = Y.view(-1)  # (C,)
                    loss = loss_fn(output, Y)

                test_loss += loss.item()


        avg_loss = test_loss / eval_batches
        logger.info(f"test Loss: {avg_loss:.4f} ")


        if save_checkpoint and avg_loss < best_loss:
            logger.info("saving checkpoint ...")
            
            best_loss = avg_loss
            checkpoint_path = os.path.join(
                checkpoints_dir, f"model_{dataset}.pth"
            )

            checkpoint = {
                "model_state_dict": model.state_dict(),
                "ema_state_dict": ema.state_dict(),
                "opt_state_dict": opt.state_dict(),
                "args": args,
                "step": step,
                "best_loss": best_loss,
            }

            torch.save(checkpoint, checkpoint_path)
            logger.info(f"checkpoint saved to {checkpoint_path}")

logger.info("training complete.")