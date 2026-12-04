"""Training loop: mixed precision, AdamW, cosine LR with warmup, resumable checkpoints.

Examples (PowerShell, on your PC, from the human-chess-bot folder):
    python -m hcb.train --data E:\\human-chess-bot\\data\\shards --out E:\\human-chess-bot\\runs\\smoke --steps 2000
    python -m hcb.train --data ... --out ... --resume      (continue after a stop)
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from hcb.dataset import iter_epoch, list_shards
from hcb.model import HumanChessNet, count_params

POLICY_WEIGHT_VALUE = 0.5  # loss = policy CE + 0.5 * value MSE (design §5.3)


def lr_at(step: int, total: int, base_lr: float, warmup: int) -> float:
    if step < warmup:
        return base_lr * (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return base_lr * 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))


def atomic_save(obj, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


@torch.no_grad()
def evaluate(model, val_shards, batch_size, device, max_batches, seed=0):
    model.eval()
    n = correct1 = correct5 = 0
    value_se = 0.0
    for b, (batch, _) in enumerate(iter_epoch(val_shards, batch_size, seed, 0, shuffle=False)):
        if b >= max_batches:
            break
        planes, cond, move, result = [t.to(device) for t in batch]
        logits, value = model(planes, cond)
        top5 = logits.topk(5, dim=1).indices
        correct1 += (top5[:, 0] == move).sum().item()
        correct5 += (top5 == move[:, None]).any(dim=1).sum().item()
        value_se += ((value - result) ** 2).sum().item()
        n += move.numel()
    model.train()
    if n == 0:
        return None
    return {"val_top1": correct1 / n, "val_top5": correct5 / n, "val_value_mse": value_se / n, "val_positions": n}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True, help="shards folder containing train/ and val/")
    ap.add_argument("--out", type=Path, required=True, help="run folder (checkpoints, log)")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--channels", type=int, default=128)
    ap.add_argument("--blocks", type=int, default=12)
    ap.add_argument("--checkpoint-every", type=int, default=2000)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--val-batches", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-amp", action="store_true", help="disable mixed precision")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available())
                          else ("cpu" if args.device == "auto" else args.device))
    use_amp = device.type == "cuda" and not args.no_amp
    print(f"device={device} amp={use_amp}")

    train_shards = list_shards(args.data / "train")
    val_shards = list_shards(args.data / "val")
    if not train_shards:
        raise SystemExit(f"no train shards in {args.data / 'train'}")

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out / "checkpoints"
    log_path = out / "log.csv"

    model = HumanChessNet(channels=args.channels, blocks=args.blocks).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    step, epoch, batch_in_epoch = 0, 0, 0
    latest = ckpt_dir / "latest.pt"
    if args.resume and latest.exists():
        state = torch.load(latest, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        scaler.load_state_dict(state["scaler"])
        step, epoch, batch_in_epoch = state["step"], state["epoch"], state["batch_in_epoch"]
        print(f"resumed at step {step} (epoch {epoch}, batch {batch_in_epoch})")
    elif log_path.exists() and not args.resume:
        raise SystemExit(f"{log_path} exists; use --resume or a new --out folder")

    print(f"params={count_params(model):,}")
    (out / "config.json").write_text(json.dumps(vars(args), default=str, indent=2))

    new_log = not log_path.exists()
    log_f = open(log_path, "a", newline="")
    writer = csv.writer(log_f)
    if new_log:
        writer.writerow(["step", "epoch", "loss", "policy_loss", "value_loss", "train_top1", "lr", "elapsed_s"])

    model.train()
    t0 = time.time()
    running = {"loss": 0.0, "policy": 0.0, "value": 0.0, "top1": 0.0, "n": 0}

    while step < args.steps:
        for batch, b in iter_epoch(train_shards, args.batch, args.seed, epoch, start_batch=batch_in_epoch):
            if step >= args.steps:
                break
            planes, cond, move, result = [t.to(device, non_blocking=True) for t in batch]
            lr = lr_at(step, args.steps, args.lr, args.warmup)
            for g in opt.param_groups:
                g["lr"] = lr

            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits, value = model(planes, cond)
                policy_loss = F.cross_entropy(logits.float(), move)
                value_loss = F.mse_loss(value.float(), result)
                loss = policy_loss + POLICY_WEIGHT_VALUE * value_loss

            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()

            step += 1
            batch_in_epoch = b + 1
            top1 = (logits.argmax(1) == move).float().mean().item()
            running["loss"] += loss.item()
            running["policy"] += policy_loss.item()
            running["value"] += value_loss.item()
            running["top1"] += top1
            running["n"] += 1

            if step % 50 == 0:
                n = running["n"]
                elapsed = time.time() - t0
                writer.writerow([step, epoch, running["loss"] / n, running["policy"] / n,
                                 running["value"] / n, running["top1"] / n, lr, round(elapsed, 1)])
                log_f.flush()
                print(f"step {step} loss {running['loss']/n:.3f} policy {running['policy']/n:.3f} "
                      f"value {running['value']/n:.3f} top1 {running['top1']/n:.3f} lr {lr:.2e} "
                      f"{elapsed:.0f}s", flush=True)
                running = {"loss": 0.0, "policy": 0.0, "value": 0.0, "top1": 0.0, "n": 0}

            if args.eval_every and step % args.eval_every == 0 and val_shards:
                metrics = evaluate(model, val_shards, args.batch, device, args.val_batches, args.seed)
                if metrics:
                    print(f"  eval step {step}: {metrics}", flush=True)
                    with open(out / "eval.jsonl", "a") as f:
                        f.write(json.dumps({"step": step, **metrics}) + "\n")

            if step % args.checkpoint_every == 0 or step == args.steps:
                state = {
                    "model": model.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(),
                    "step": step, "epoch": epoch, "batch_in_epoch": batch_in_epoch,
                    "config": {"channels": args.channels, "blocks": args.blocks},
                }
                atomic_save(state, ckpt_dir / f"step_{step:07d}.pt")
                atomic_save(state, latest)
                print(f"checkpoint saved at step {step}", flush=True)
        else:
            # Epoch finished normally.
            epoch += 1
            batch_in_epoch = 0

    log_f.close()
    print("done")


if __name__ == "__main__":
    main()
