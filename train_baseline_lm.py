import argparse
import json
import math
import os
import random
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F

from jepa_model.backbone import Qwen4HybridBackbone
from jepa_model.config import ModelConfig
from jepa_model.data import build_code_dataloader
from jepa_model.optim import build_muon_adamw_optimizers


class BaselineByteLM(nn.Module):
    """Matched-backbone (~6.8M param) Next-Byte Causal LM reference using the exact Qwen 4 3:1 hybrid."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.byte_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        nn.init.normal_(self.byte_emb.weight, mean=0.0, std=0.02)
        self.backbone = Qwen4HybridBackbone(cfg)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size)

    def forward(self, byte_ids: torch.Tensor):
        x = self.byte_emb(byte_ids)
        h = self.backbone(x)  # (B, L, D)
        with torch.amp.autocast(device_type=h.device.type, enabled=False):
            logits = F.linear(h.float(), self.lm_head.weight.float(), self.lm_head.bias.float())
        return logits, h


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def cosine_lr(step: int, total_steps: int, warmup_steps: int, max_lr: float, min_lr: float) -> float:
    if step < warmup_steps:
        return max_lr * float(step + 1) / float(max(1, warmup_steps))
    progress = min(max(float(step - warmup_steps) / float(max(1, total_steps - warmup_steps)), 0.0), 1.0)
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Matched Next-Byte Causal LM Reference Baseline")
    p.add_argument("--d-model", type=int, default=256)
    p.add_argument("--num-layers", type=int, default=8)
    p.add_argument(
        "--dataset",
        type=str,
        default="codeparrot",
        choices=["codeparrot", "stack-smol-xs", "stdlib", "stdlib-train", "stdlib-eval"],
    )
    p.add_argument("--seq-len", type=int, default=512)
    # Effective batch size = 64 (matches JEPA's 32x2), with micro-batch 16 to fit raw 512B backbone on T4
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--num-workers", type=int, default=(0 if os.name == "nt" else 2))
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--muon-lr", type=float, default=0.008)
    p.add_argument("--muon-min-lr", type=float, default=0.0008)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--min-lr", type=float, default=3e-5)
    p.add_argument("--warmup-steps", type=int, default=150)
    p.add_argument("--wandb-project", type=str, default="byte-text-jepa-stability")
    p.add_argument("--wandb-run-name", type=str, default="")
    p.add_argument("--wandb-mode", type=str, default="online", choices=["online", "offline", "disabled"])
    p.add_argument("--log-every", type=int, default=25)
    p.add_argument("--save-every", type=int, default=1000)
    p.add_argument("--output-dir", type=str, default="./checkpoints_baseline")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    num_heads = max(4, args.d_model // 32)
    num_kv_heads = max(2, num_heads // 2)
    ffn_hidden = int(round((args.d_model * 8 / 3) / 16) * 16)
    mcfg = ModelConfig(
        d_model=args.d_model,
        num_layers=args.num_layers,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=32,
        ffn_hidden=ffn_hidden,
        backbone_chunk_size=64,  # 512 bytes / 64 = 8 WY chunks
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    model = BaselineByteLM(mcfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"BaselineByteLM | device={device} | params={n_params:,} | eff_bs={args.batch_size * args.grad_accum}")

    opts = build_muon_adamw_optimizers(model, muon_lr=args.muon_lr, adamw_lr=args.lr, adamw_wd=0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    wandb_run = None
    if args.wandb_mode != "disabled":
        import wandb

        wandb_run = wandb.init(
            project=args.wandb_project,
            name=args.wandb_run_name or f"baseline-lm-{mcfg.num_layers}L-d{mcfg.d_model}-{args.dataset}",
            mode=args.wandb_mode,
            config={"arch": "baseline_lm", "model": asdict(mcfg), "args": vars(args), "params": n_params},
        )

    loader = build_code_dataloader(
        dataset_name=args.dataset,
        seq_len_bytes=args.seq_len,
        batch_size=args.batch_size,
        seed=args.seed,
        num_workers=args.num_workers,
    )
    data_iter = iter(loader)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.train()

    t_global = time.perf_counter()
    t_log = t_global
    bytes_since_log = 0

    for step in range(1, args.steps + 1):
        lr_a = cosine_lr(step - 1, args.steps, args.warmup_steps, args.lr, args.min_lr)
        lr_m = cosine_lr(step - 1, args.steps, args.warmup_steps, args.muon_lr, args.muon_min_lr)
        for opt in opts:
            lr_val = lr_m if opt.__class__.__name__ == "Muon" else lr_a
            for pg in opt.param_groups:
                pg["lr"] = lr_val
            opt.zero_grad(set_to_none=True)

        ce_accum = 0.0
        for _ in range(args.grad_accum):
            try:
                byte_ids = next(data_iter)
            except StopIteration:
                data_iter = iter(loader)
                byte_ids = next(data_iter)
            byte_ids = byte_ids.to(device, non_blocking=True)
            bytes_since_log += int(byte_ids.numel())

            with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits, _ = model(byte_ids[:, :-1])
            loss = F.cross_entropy(logits.reshape(-1, 256), byte_ids[:, 1:].reshape(-1))
            scaler.scale(loss / args.grad_accum).backward()
            ce_accum += float(loss.item()) / args.grad_accum

        for opt in opts:
            scaler.unscale_(opt)
        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
        for opt in opts:
            scaler.step(opt)
        scaler.update()

        if step == 1 or step % args.log_every == 0 or step == args.steps:
            now = time.perf_counter()
            bpb = ce_accum / math.log(2.0)
            bps = bytes_since_log / max(1e-6, now - t_log)
            wall_min = (now - t_global) / 60.0
            print(
                f"step {step:4d}/{args.steps} | ce={ce_accum:.4f} bpb={bpb:.3f} | "
                f"gnorm={grad_norm:.2f} | {bps/1e3:.1f} KB/s | wall={wall_min:.1f}m",
                flush=True,
            )
            if wandb_run is not None:
                log_d: Dict[str, float] = {
                    "baseline/ce": ce_accum,
                    "baseline/bpb": bpb,
                    "opt/grad_norm_total": grad_norm,
                    "perf/bytes_per_sec": bps,
                    "perf/wall_clock_min": wall_min,
                }
                if device.type == "cuda":
                    log_d["perf/vram_mb"] = torch.cuda.max_memory_allocated() / (1024 * 1024)
                wandb_run.log(log_d, step=step)
            t_log = now
            bytes_since_log = 0

        if step % args.save_every == 0 or step == args.steps:
            ckpt_path = out_dir / f"baseline_lm_step{step}.pt"
            torch.save(
                {
                    "arch": "baseline_lm",
                    "step": step,
                    "wall_clock_sec": time.perf_counter() - t_global,
                    "model_config": asdict(mcfg),
                    "model_state_dict": model.state_dict(),
                },
                ckpt_path,
            )
            print(f"Saved checkpoint: {ckpt_path}", flush=True)

    if wandb_run is not None:
        wandb_run.finish()


if __name__ == "__main__":
    main()
