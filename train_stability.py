import argparse
import json
import math
import os
import random
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from jepa_model.config import ModelConfig, TrainConfig
from jepa_model.data import build_code_dataloader, format_chunked_bytes
from jepa_model.losses import (
    DualAxisSIGReg,
    compute_stability_diagnostics,
    hnet_ratio_loss,
    multi_horizon_jepa_loss,
    ncm_probe_loss,
    vicreg_var_cov_loss,
)
from jepa_model.model import ByteTextJEPA
from jepa_model.optim import Muon, build_muon_adamw_optimizers, partition_muon_and_adamw_params


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def cosine_lr(step: int, total_steps: int, warmup_steps: int, max_lr: float, min_lr: float) -> float:
    if step < warmup_steps:
        return max_lr * float(step + 1) / float(max(1, warmup_steps))
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(max(progress, 0.0), 1.0)
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def cosine_ema_decay(step: int, total_steps: int, start: float, end: float) -> float:
    progress = min(max(float(step) / float(max(1, total_steps)), 0.0), 1.0)
    return end - 0.5 * (end - start) * (1.0 + math.cos(math.pi * progress))


def sample_horizons(rng: random.Random, n_max: int, num_rand: int) -> List[int]:
    horizons = [1]
    if n_max >= 2 and num_rand > 0:
        pool = list(range(2, n_max + 1))
        k = min(num_rand, len(pool))
        horizons.extend(sorted(rng.sample(pool, k)))
    return horizons


def module_grad_norm(module: nn.Module) -> float:
    total_sq = 0.0
    for p in module.parameters():
        if p.grad is not None:
            param_norm = float(p.grad.detach().float().norm(2).item())
            total_sq += param_norm * param_norm
    return math.sqrt(total_sq)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Byte-Level Causal Text-JEPA v0.1 Stability Test")
    # Model overrides
    p.add_argument("--d-model", type=int, default=256)
    p.add_argument("--num-layers", type=int, default=8)
    p.add_argument("--d-byte", type=int, default=128)
    p.add_argument("--target-compression", type=float, default=6.0)
    # Data & batch
    p.add_argument("--dataset", type=str, default="codeparrot", choices=["codeparrot", "stack-smol-xs", "stdlib"])
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--num-workers", type=int, default=(0 if os.name == "nt" else 2))
    # Training
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--optimizer", type=str, default="muon", choices=["muon", "adamw"])
    p.add_argument("--lr", type=float, default=3e-4, help="AdamW learning rate (and non-2D params under Muon)")
    p.add_argument("--min-lr", type=float, default=3e-5)
    p.add_argument("--muon-lr", type=float, default=0.015, help="Muon learning rate for 2D hidden matrices")
    p.add_argument("--muon-min-lr", type=float, default=0.0015)
    p.add_argument("--warmup-steps", type=int, default=150)
    p.add_argument("--n-max", type=int, default=8)
    p.add_argument("--num-rand-horizons", type=int, default=2)
    p.add_argument("--sigreg-weight", type=float, default=0.25)
    p.add_argument("--sigreg-slices", type=int, default=512)
    p.add_argument("--vicreg-var-weight", type=float, default=1.0)
    p.add_argument("--vicreg-cov-weight", type=float, default=0.1)
    p.add_argument("--router-ratio-weight", type=float, default=0.5)
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--no-ncm-probe", action="store_true")
    # W&B & logging
    p.add_argument("--wandb-project", type=str, default="byte-text-jepa-stability")
    p.add_argument("--wandb-run-name", type=str, default="")
    p.add_argument("--wandb-mode", type=str, default="online", choices=["online", "offline", "disabled"])
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--diag-every", type=int, default=50)
    p.add_argument("--viz-every", type=int, default=250)
    p.add_argument("--save-every", type=int, default=1000)
    p.add_argument("--output-dir", type=str, default="./checkpoints")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    # Build configs
    num_heads = max(4, args.d_model // 32)
    num_kv_heads = max(2, num_heads // 2)
    ffn_hidden = int(round((args.d_model * 8 / 3) / 16) * 16)
    mcfg = ModelConfig(
        d_byte=args.d_byte,
        byte_num_heads=args.d_byte // 32,
        d_model=args.d_model,
        num_layers=args.num_layers,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=32,
        ffn_hidden=ffn_hidden,
        target_compression_ratio=args.target_compression,
    )
    tcfg = TrainConfig(
        dataset=args.dataset,
        seq_len_bytes=args.seq_len,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum,
        total_steps=args.steps,
        lr=args.lr,
        min_lr=args.min_lr,
        warmup_steps=args.warmup_steps,
        use_amp_fp16=(not args.no_amp),
        n_max=args.n_max,
        num_rand_horizons=args.num_rand_horizons,
        sigreg_weight=args.sigreg_weight,
        sigreg_num_slices=args.sigreg_slices,
        vicreg_var_weight=args.vicreg_var_weight,
        vicreg_cov_weight=args.vicreg_cov_weight,
        router_ratio_weight=args.router_ratio_weight,
        enable_ncm_probe=(not args.no_ncm_probe),
        wandb_project=args.wandb_project,
        wandb_run_name=args.wandb_run_name,
        wandb_mode=args.wandb_mode,
        log_every=args.log_every,
        diag_every=args.diag_every,
        viz_every=args.viz_every,
        save_every=args.save_every,
        output_dir=args.output_dir,
        seed=args.seed,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = tcfg.use_amp_fp16 and device.type == "cuda"
    print(f"Device: {device} | AMP FP16 (T4-safe): {use_amp}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    model = ByteTextJEPA(mcfg, include_ncm=tcfg.enable_ncm_probe).to(device)
    param_counts = model.count_parameters()
    print("Parameter counts:", json.dumps(param_counts, indent=2))

    sigreg = DualAxisSIGReg(
        num_slices=tcfg.sigreg_num_slices,
        num_knots=tcfg.sigreg_num_knots,
        t_max=tcfg.sigreg_t_max,
    ).to(device)

    # Separate optimizers guarantee zero coupling between Phase 1 JEPA core and Phase 2 stop-grad probe
    core_optimizers: List[torch.optim.Optimizer] = []
    muon_opt: Optional[Muon] = None
    if args.optimizer == "muon":
        muon_params, adamw_params = partition_muon_and_adamw_params(model)
        print(
            f"Optimizer: Muon ({sum(p.numel() for p in muon_params):,} params, lr={args.muon_lr}) + "
            f"AdamW ({sum(p.numel() for p in adamw_params):,} params, lr={tcfg.lr})"
        )
        muon_opt = Muon(muon_params, lr=args.muon_lr, momentum=0.95, weight_decay=0.01)
        adamw_opt = torch.optim.AdamW(
            adamw_params,
            lr=tcfg.lr,
            betas=(0.9, 0.95),
            weight_decay=tcfg.weight_decay,
        )
        core_optimizers = [muon_opt, adamw_opt]
    else:
        print(f"Optimizer: AdamW ({param_counts['core_total']:,} params, lr={tcfg.lr})")
        adamw_opt = torch.optim.AdamW(
            model.core_parameters(),
            lr=tcfg.lr,
            betas=(0.9, 0.95),
            weight_decay=tcfg.weight_decay,
        )
        core_optimizers = [adamw_opt]

    ncm_optimizers: List[torch.optim.Optimizer] = (
        build_muon_adamw_optimizers(
            model.ncm_decoder,
            muon_lr=args.muon_lr,
            adamw_lr=tcfg.ncm_probe_lr,
        )
        if (tcfg.enable_ncm_probe and model.ncm_decoder is not None)
        else []
    )

    scaler_core = torch.amp.GradScaler("cuda", enabled=use_amp)
    scaler_ncm = torch.amp.GradScaler("cuda", enabled=use_amp)

    # W&B initialization
    wandb_run = None
    if tcfg.wandb_mode != "disabled":
        import wandb

        wandb_run = wandb.init(
            project=tcfg.wandb_project,
            name=tcfg.wandb_run_name or f"jepa-v0.1-{mcfg.num_layers}L-d{mcfg.d_model}-{tcfg.dataset}",
            mode=tcfg.wandb_mode,
            config={
                "model": asdict(mcfg),
                "train": asdict(tcfg),
                "params": param_counts,
                "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
            },
        )

    loader = build_code_dataloader(
        dataset_name=tcfg.dataset,
        seq_len_bytes=tcfg.seq_len_bytes,
        batch_size=tcfg.batch_size,
        seed=tcfg.seed,
        num_workers=args.num_workers,
    )
    data_iter = iter(loader)
    horizon_rng = random.Random(tcfg.seed + 777)

    out_dir = Path(tcfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model.train()
    t_start = time.perf_counter()
    bytes_since_log = 0
    chunks_since_log = 0

    for step in range(1, tcfg.total_steps + 1):
        lr = cosine_lr(step - 1, tcfg.total_steps, tcfg.warmup_steps, tcfg.lr, tcfg.min_lr)
        for pg in adamw_opt.param_groups:
            pg["lr"] = lr
        muon_lr = cosine_lr(
            step - 1, tcfg.total_steps, tcfg.warmup_steps, args.muon_lr, args.muon_min_lr
        )
        if muon_opt is not None:
            for pg in muon_opt.param_groups:
                pg["lr"] = muon_lr

        for opt in core_optimizers:
            opt.zero_grad(set_to_none=True)
        for opt in ncm_optimizers:
            opt.zero_grad(set_to_none=True)

        accum_metrics: Dict[str, float] = {}
        last_out = None
        last_bytes = None
        last_ncm_logits = None

        horizons = sample_horizons(horizon_rng, tcfg.n_max, tcfg.num_rand_horizons)

        for micro in range(tcfg.grad_accum_steps):
            try:
                byte_ids = next(data_iter)
            except StopIteration:
                data_iter = iter(loader)
                byte_ids = next(data_iter)

            byte_ids = byte_ids.to(device, non_blocking=True)
            bytes_since_log += int(byte_ids.numel())

            # --- Phase 1 Pure Latent JEPA Core ---
            with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                out = model(byte_ids, horizons=horizons)

            # Mandatory FP32 losses (SIGReg, VICReg var/cov, router ratio, JEPA pred)
            loss_pred, pred_metrics = multi_horizon_jepa_loss(
                out, cosine_weight=tcfg.cosine_loss_weight
            )
            loss_sig_b, loss_sig_s = sigreg(out.h_online, out.chunk_out.valid_mask)
            loss_var, loss_cov = vicreg_var_cov_loss(out.h_online, out.chunk_out.valid_mask)
            loss_ratio = hnet_ratio_loss(
                out.chunk_out.boundary_probs,
                out.chunk_out.boundary_mask,
                target_compression_ratio=mcfg.target_compression_ratio,
            )

            loss_core = (
                loss_pred
                + tcfg.sigreg_weight * (loss_sig_b + loss_sig_s)
                + tcfg.vicreg_var_weight * loss_var
                + tcfg.vicreg_cov_weight * loss_cov
                + tcfg.router_ratio_weight * loss_ratio
            )

            if not torch.isfinite(loss_core):
                raise RuntimeError(
                    f"Non-finite core loss at step {step}: total={loss_core.item()}, "
                    f"pred={loss_pred.item()}, sig_b={loss_sig_b.item()}, sig_s={loss_sig_s.item()}, "
                    f"ratio={loss_ratio.item()}"
                )

            scaler_core.scale(loss_core / tcfg.grad_accum_steps).backward()

            # --- Online Stop-Gradient NCM Probe (ZERO gradient into JEPA core) ---
            probe_metrics: Dict[str, float] = {}
            if tcfg.enable_ncm_probe and model.ncm_decoder is not None:
                with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                    byte_logits, jbp_logits = model.ncm_decoder(
                        out.h_online.detach(),
                        out.chunk_out.byte_to_chunk.detach(),
                        byte_ids,
                        valid_mask=out.chunk_out.valid_mask.detach(),
                    )
                loss_probe, probe_metrics = ncm_probe_loss(
                    byte_logits,
                    jbp_logits,
                    byte_ids,
                    out.chunk_out.boundary_mask.detach(),
                )
                if torch.isfinite(loss_probe):
                    scaler_ncm.scale(loss_probe / tcfg.grad_accum_steps).backward()
                last_ncm_logits = byte_logits.detach()

            chunks_since_log += int(out.chunk_out.chunk_counts.sum().item())
            last_out = out
            last_bytes = byte_ids

            # Accumulate scalar metrics
            step_scalars = {
                "loss/total": float(loss_core.item()),
                "loss/pred_total": float(loss_pred.item()),
                "loss/sigreg_batch": float(loss_sig_b.item()),
                "loss/sigreg_seq": float(loss_sig_s.item()),
                "loss/vicreg_var": float(loss_var.item()),
                "loss/vicreg_cov": float(loss_cov.item()),
                "loss/router_ratio": float(loss_ratio.item()),
                **pred_metrics,
                **probe_metrics,
            }
            for k, v in step_scalars.items():
                accum_metrics[k] = accum_metrics.get(k, 0.0) + v / tcfg.grad_accum_steps

        # Optimizer step (JEPA core: Muon + AdamW, or AdamW only)
        for opt in core_optimizers:
            scaler_core.unscale_(opt)
        grad_norm_byte = module_grad_norm(model.byte_frontend)
        grad_norm_backbone = module_grad_norm(model.backbone)
        grad_norm_head = module_grad_norm(model.horizon_head)
        grad_norm_total = float(
            torch.nn.utils.clip_grad_norm_(model.core_parameters(), tcfg.grad_clip).item()
        )
        for opt in core_optimizers:
            scaler_core.step(opt)
        scaler_core.update()

        # EMA update of target frontend + backbone
        ema_decay = cosine_ema_decay(step, tcfg.total_steps, tcfg.ema_decay_start, tcfg.ema_decay_end)
        model.update_ema(ema_decay)

        # Optimizer step (stop-grad NCM probe: Muon + AdamW)
        if ncm_optimizers:
            for opt in ncm_optimizers:
                scaler_ncm.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.ncm_parameters(), tcfg.grad_clip)
            for opt in ncm_optimizers:
                scaler_ncm.step(opt)
            scaler_ncm.update()

        # Logging
        should_log = (step == 1) or (step % tcfg.log_every == 0) or (step == tcfg.total_steps)
        should_diag = (step == 1) or (step % tcfg.diag_every == 0) or (step == tcfg.total_steps)
        should_viz = (step == 1) or (step % tcfg.viz_every == 0) or (step == tcfg.total_steps)

        if should_log or should_diag:
            elapsed = max(1e-6, time.perf_counter() - t_start)
            log_dict: Dict[str, object] = {
                **accum_metrics,
                "opt/lr": lr,
                "opt/muon_lr": muon_lr if muon_opt is not None else 0.0,
                "opt/ema_decay": ema_decay,
                "opt/grad_norm_total": grad_norm_total,
                "opt/grad_norm_byte": grad_norm_byte,
                "opt/grad_norm_backbone": grad_norm_backbone,
                "opt/grad_norm_head": grad_norm_head,
                "opt/max_horizon_sampled": max(horizons),
                "perf/bytes_per_sec": bytes_since_log / elapsed,
                "perf/chunks_per_sec": chunks_since_log / elapsed,
            }
            if device.type == "cuda":
                log_dict["perf/vram_mb"] = torch.cuda.max_memory_allocated() / (1024 * 1024)

            if should_diag and last_out is not None:
                diag = compute_stability_diagnostics(last_out)
                log_dict.update(diag)

                # Online NCM zero-concept & predictive next-chunk ablation (verifies real JEPA bpb gain)
                if tcfg.enable_ncm_probe and model.ncm_decoder is not None and last_bytes is not None:
                    with torch.no_grad():
                        with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                            z_logits, _ = model.ncm_decoder(
                                torch.zeros_like(last_out.h_online),
                                last_out.chunk_out.byte_to_chunk,
                                last_bytes,
                                valid_mask=last_out.chunk_out.valid_mask,
                            )
                        zero_bpb = float(
                            F.cross_entropy(z_logits.reshape(-1, 256), last_bytes.reshape(-1)).item()
                        ) / math.log(2.0)
                        log_dict["probe/zero_concept_bpb"] = zero_bpb
                        if "probe/byte_bpb" in accum_metrics:
                            log_dict["probe/jepa_recon_gain_bpb"] = zero_bpb - accum_metrics["probe/byte_bpb"]

                        if 1 in last_out.preds_by_horizon:
                            pred_shifted = torch.cat(
                                [last_out.h_online[:, :1, :], last_out.preds_by_horizon[1]], dim=1
                            )
                            with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                                p_logits, _ = model.ncm_decoder(
                                    pred_shifted.detach(),
                                    last_out.chunk_out.byte_to_chunk,
                                    last_bytes,
                                    valid_mask=last_out.chunk_out.valid_mask,
                                )
                            mask_k1 = last_out.chunk_out.byte_to_chunk >= 1
                            if mask_k1.any():
                                pred_bpb = float(
                                    F.cross_entropy(p_logits[mask_k1], last_bytes[mask_k1]).item()
                                ) / math.log(2.0)
                                log_dict["probe/predictive_next_chunk_bpb"] = pred_bpb
                                log_dict["probe/jepa_pred_gain_bpb"] = zero_bpb - pred_bpb

            if should_viz and wandb_run is not None and last_out is not None and last_bytes is not None:
                import wandb

                rows = []
                n_show = min(4, last_bytes.shape[0])
                for idx in range(n_show):
                    chunked_str = format_chunked_bytes(
                        last_bytes[idx], last_out.chunk_out.boundary_mask[idx], max_bytes=240
                    )
                    decoded_str = ""
                    if last_ncm_logits is not None:
                        pred_b = last_ncm_logits[idx, :240].argmax(dim=-1).cpu().tolist()
                        decoded_str = bytes(pred_b).decode("utf-8", errors="replace").replace("\n", "\\n")
                    rows.append([step, idx, chunked_str, decoded_str])
                log_dict["viz/learned_chunks"] = wandb.Table(
                    columns=["step", "sample", "chunked_code", "ncm_probe_argmax"],
                    data=rows,
                )

            if wandb_run is not None:
                wandb_run.log(log_dict, step=step)

            # Concise console summary
            msg = (
                f"step {step:4d}/{tcfg.total_steps} | "
                f"loss={accum_metrics['loss/total']:.4f} "
                f"pred={accum_metrics['loss/pred_total']:.4f} "
                f"sigB={accum_metrics['loss/sigreg_batch']:.4f} "
                f"sigS={accum_metrics['loss/sigreg_seq']:.4f} "
                f"var={accum_metrics['loss/vicreg_var']:.3f} "
                f"cov={accum_metrics['loss/vicreg_cov']:.3f} "
                f"ratio={accum_metrics['loss/router_ratio']:.4f}"
            )
            if "probe/byte_bpb" in accum_metrics:
                msg += f" | probe_bpb={accum_metrics['probe/byte_bpb']:.3f}"
            if should_diag and "geom/effective_rank" in log_dict:
                msg += (
                    f" | effRank={log_dict['geom/effective_rank']:.1f}/{mcfg.d_model} "
                    f"docSNR={log_dict.get('geom/doc_mean_snr', 0.0):.2f} "
                    f"comp={log_dict['router/compression_ratio']:.2f}B/c "
                    f"gainCopy={log_dict.get('diag/gain_over_copy_h1', 0.0):.3f} "
                    f"retAcc={log_dict.get('diag/same_pos_retrieval_acc', 0.0):.3f} "
                    f"xDocCos={log_dict.get('geom/cos_sim_cross_doc_same_pos', 0.0):.3f}"
                )
                if "probe/jepa_recon_gain_bpb" in log_dict:
                    msg += (
                        f" jepaGain={log_dict['probe/jepa_recon_gain_bpb']:+.3f}bpb"
                        f" predGain={log_dict.get('probe/jepa_pred_gain_bpb', 0.0):+.3f}bpb"
                    )
            print(msg, flush=True)

            t_start = time.perf_counter()
            bytes_since_log = 0
            chunks_since_log = 0

        if step % tcfg.save_every == 0 or step == tcfg.total_steps:
            ckpt_path = out_dir / f"jepa_v0.1_step{step}.pt"
            torch.save(
                {
                    "step": step,
                    "model_config": asdict(mcfg),
                    "train_config": asdict(tcfg),
                    "model_state_dict": model.state_dict(),
                    "core_opt_state_dicts": [opt.state_dict() for opt in core_optimizers],
                },
                ckpt_path,
            )
            print(f"Saved checkpoint: {ckpt_path}", flush=True)

    if wandb_run is not None:
        wandb_run.finish()


if __name__ == "__main__":
    main()
