import argparse
import difflib
import math
from pathlib import Path
from typing import List

import torch
import torch.nn.functional as F

from jepa_model.config import ModelConfig
from jepa_model.data import StreamingCodeByteDataset, build_code_dataloader
from jepa_model.model import ByteTextJEPA
from jepa_model.ncm_decoder import MultiscaleRVQVAE, NextScaleNCMGenerator
from jepa_model.optim import build_muon_adamw_optimizers


def decode_utf8(byte_ids: List[int]) -> str:
    return bytes(byte_ids).decode("utf-8", errors="replace")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Phase 2 Paper-Faithful NCM (Multiscale RVQ-VAE + Next-Scale Parallel Transformer)"
    )
    p.add_argument("--checkpoint", type=str, required=True, help="Frozen Phase 1 JEPA checkpoint (.pt)")
    p.add_argument("--dataset", type=str, default="codeparrot", choices=["codeparrot", "stack-smol-xs", "stdlib"])
    p.add_argument("--seq-len", type=int, default=256, help="Byte sequence length (must be divisible by 16)")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--rvq-steps", type=int, default=600, help="Stage 2A: Multiscale RVQ-VAE training steps")
    p.add_argument("--ncm-steps", type=int, default=1500, help="Stage 2B: Next-Scale Transformer training steps")
    p.add_argument("--rvq-dim", type=int, default=192)
    p.add_argument("--codebook-size", type=int, default=512)
    p.add_argument("--gen-dim", type=int, default=256)
    p.add_argument("--gen-layers", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-3, help="AdamW lr for non-2D/conv/head params")
    p.add_argument("--muon-lr", type=float, default=0.015, help="Muon lr for 2D hidden weight matrices")
    p.add_argument("--num-eval-samples", type=int, default=4)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--save-path", type=str, default="checkpoints/ncm_phase2.pt")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    assert args.seq_len % 16 == 0, "--seq-len must be divisible by coarsest stride 16"
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    # 1. Load & permanently freeze Phase 1 JEPA core
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    mcfg = ModelConfig(**ckpt["model_config"])
    jepa = ByteTextJEPA(mcfg, include_ncm=False).to(device)
    jepa.load_state_dict(ckpt["model_state_dict"], strict=False)
    jepa.eval()
    for p in jepa.parameters():
        p.requires_grad_(False)
    print(f"Loaded & froze JEPA core from {args.checkpoint} (step={ckpt.get('step', '?')})")

    strides = (16, 4, 1)
    rvq = MultiscaleRVQVAE(
        vocab_size=256,
        dim=args.rvq_dim,
        codebook_size=args.codebook_size,
        strides=strides,
    ).to(device)
    ncm_gen = NextScaleNCMGenerator(
        jepa_dim=mcfg.d_model,
        rvq_dim=args.rvq_dim,
        codebook_size=args.codebook_size,
        strides=strides,
        seq_len_bytes=args.seq_len,
        gen_dim=args.gen_dim,
        num_layers=args.gen_layers,
    ).to(device)

    print(
        f"NCM params | RVQ-VAE: {sum(p.numel() for p in rvq.parameters()):,} | "
        f"Next-Scale Generator: {sum(p.numel() for p in ncm_gen.parameters()):,}"
    )

    loader = build_code_dataloader(args.dataset, args.seq_len, args.batch_size, seed=args.seed, num_workers=0)
    data_iter = iter(loader)

    # =========================================================================
    # Stage 2A: Train Multiscale RVQ-VAE Tokenizer (strides 16 -> 4 -> 1)
    # =========================================================================
    print(f"\n=== Stage 2A: Training Multiscale RVQ-VAE ({args.rvq_steps} steps, strides={strides}) ===")
    rvq_opts = build_muon_adamw_optimizers(rvq, muon_lr=args.muon_lr, adamw_lr=args.lr)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    rvq.train()

    for step in range(1, args.rvq_steps + 1):
        try:
            b_ids = next(data_iter)
        except StopIteration:
            data_iter = iter(loader)
            b_ids = next(data_iter)
        b_ids = b_ids.to(device)

        for opt in rvq_opts:
            opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits_per_scale, commit_loss, _, utils = rvq(b_ids)
        # Per-scale reconstruction supervision forces S0 and S1 to carry real structure (no S2 lookup cheat!)
        scale_weights = (0.30, 0.35, 0.35)
        scale_ces = [
            F.cross_entropy(l_s.reshape(-1, 256), b_ids.reshape(-1)) for l_s in logits_per_scale
        ]
        recon_ce = sum(w * ce for w, ce in zip(scale_weights, scale_ces))
        loss = recon_ce + 0.25 * commit_loss

        scaler.scale(loss).backward()
        for opt in rvq_opts:
            scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(rvq.parameters(), 1.0)
        for opt in rvq_opts:
            scaler.step(opt)
        scaler.update()

        if step == 1 or step % 100 == 0 or step == args.rvq_steps:
            bpb_str = "/".join(f"{float(ce.item())/math.log(2.0):.2f}" for ce in scale_ces)
            util_str = "/".join(f"{u*100:.0f}%" for u in utils)
            print(
                f"  [2A RVQ] step {step:4d}/{args.rvq_steps} | bpb(S0/S1/S2)={bpb_str} "
                f"commit={commit_loss.item():.4f} util(S0/S1/S2)={util_str}"
            )

    # Freeze RVQ-VAE permanently for Stage 2B
    rvq.eval()
    for p in rvq.parameters():
        p.requires_grad_(False)

    # =========================================================================
    # Stage 2B: Train Next-Scale Parallel Transformer on Frozen JEPA Concepts
    # =========================================================================
    print(f"\n=== Stage 2B: Training Next-Scale NCM Generator ({args.ncm_steps} steps, Muon+AdamW) ===")
    gen_opts = build_muon_adamw_optimizers(ncm_gen, muon_lr=args.muon_lr, adamw_lr=args.lr)
    scaler_gen = torch.amp.GradScaler("cuda", enabled=use_amp)
    ncm_gen.train()

    for step in range(1, args.ncm_steps + 1):
        # Cosine LR decay for Stage 2B
        prog = float(step - 1) / float(max(1, args.ncm_steps))
        lr_scale = 0.1 + 0.45 * (1.0 + math.cos(math.pi * prog))
        for opt in gen_opts:
            base = args.muon_lr if opt.__class__.__name__ == "Muon" else args.lr
            for pg in opt.param_groups:
                pg["lr"] = base * lr_scale

        try:
            b_ids = next(data_iter)
        except StopIteration:
            data_iter = iter(loader)
            b_ids = next(data_iter)
        b_ids = b_ids.to(device)

        with torch.no_grad():
            with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                chunk_out = jepa.byte_frontend(b_ids)
                h_jepa = jepa.backbone(chunk_out.chunks, valid_mask=chunk_out.valid_mask)
                target_indices, cum_states, _, _, _ = rvq.encode_multiscale(b_ids)

        for opt in gen_opts:
            opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits_per_scale = ncm_gen(
                h_jepa.detach(),
                chunk_out.valid_mask,
                cum_states,
                chunk_end_indices=chunk_out.chunk_end_indices,
            )

        scale_losses = [
            F.cross_entropy(logits_s.reshape(-1, args.codebook_size), tgt_s.reshape(-1))
            for logits_s, tgt_s in zip(logits_per_scale, target_indices)
        ]
        loss_gen = sum(scale_losses) / len(scale_losses)

        scaler_gen.scale(loss_gen).backward()
        for opt in gen_opts:
            scaler_gen.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(ncm_gen.parameters(), 1.0)
        for opt in gen_opts:
            scaler_gen.step(opt)
        scaler_gen.update()

        if step == 1 or step % 100 == 0 or step == args.ncm_steps:
            s_str = " ".join(f"S{i}={l.item():.3f}" for i, l in enumerate(scale_losses))
            print(f"  [2B NCM] step {step:4d}/{args.ncm_steps} | loss={loss_gen.item():.3f} ({s_str})")

    # Save Phase 2 NCM checkpoint
    save_path = Path(args.save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "jepa_checkpoint": args.checkpoint,
            "strides": strides,
            "seq_len": args.seq_len,
            "rvq_state_dict": rvq.state_dict(),
            "ncm_gen_state_dict": ncm_gen.state_dict(),
        },
        save_path,
    )
    print(f"Saved Phase 2 NCM checkpoint: {save_path}")

    # =========================================================================
    # Visual & Quantitative Evaluation: 3-Step Parallel Coarse-to-Fine Decoding!
    # =========================================================================
    ncm_gen.eval()
    eval_ds = StreamingCodeByteDataset(dataset_name=args.dataset, seq_len_bytes=args.seq_len, seed=9999)
    eval_samples = []
    for s in eval_ds:
        eval_samples.append(s)
        if len(eval_samples) >= max(32, args.num_eval_samples):
            break
    eval_batch = torch.stack(eval_samples, dim=0).to(device)

    with torch.no_grad():
        chunk_out = jepa.byte_frontend(eval_batch)
        h_jepa = jepa.backbone(chunk_out.chunks, valid_mask=chunk_out.valid_mask)

        # 1. Real JEPA concepts -> 3-step parallel NCM decode (with exact byte-position alignment)
        gen_bytes, _ = ncm_gen.generate_parallel(
            h_jepa,
            chunk_out.valid_mask,
            rvq,
            temperature=args.temperature,
            chunk_end_indices=chunk_out.chunk_end_indices,
        )
        # 2. Zero-concept ablation -> proves how much comes purely from JEPA concepts!
        zero_bytes, _ = ncm_gen.generate_parallel(
            torch.zeros_like(h_jepa),
            chunk_out.valid_mask,
            rvq,
            temperature=args.temperature,
            chunk_end_indices=chunk_out.chunk_end_indices,
        )

    exact_acc = float((gen_bytes == eval_batch).float().mean().item())
    zero_acc = float((zero_bytes == eval_batch).float().mean().item())
    edit_sims = [
        difflib.SequenceMatcher(None, decode_utf8(eval_batch[i].tolist()), decode_utf8(gen_bytes[i].tolist())).ratio()
        for i in range(eval_batch.shape[0])
    ]

    print("\n" + "=" * 90)
    print(f"PARALLEL COARSE-TO-FINE NCM DECODING ({len(strides)} scale steps, NO byte-by-byte loop)")
    print(
        f"Exact Byte Acc: {exact_acc*100:.1f}% (vs Zero-Concept Ablation: {zero_acc*100:.1f}%) | "
        f"Mean Edit Sim: {sum(edit_sims)/len(edit_sims):.3f}"
    )
    print("=" * 90)
    for i in range(args.num_eval_samples):
        print(f"\n--- Sample {i + 1} (edit_sim={edit_sims[i]:.3f}) ---")
        print("[ORIGINAL]\n" + decode_utf8(eval_batch[i].tolist())[:240])
        print("[3-STEP PARALLEL NCM DECODED]\n" + decode_utf8(gen_bytes[i].tolist())[:240])


if __name__ == "__main__":
    main()
