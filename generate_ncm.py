import argparse
import ast
import difflib
import math
from pathlib import Path
from typing import List

import torch
import torch.nn.functional as F

from jepa_model.config import ModelConfig
from jepa_model.data import StreamingCodeByteDataset, build_code_dataloader
from jepa_model.losses import ncm_probe_loss
from jepa_model.model import ByteTextJEPA


def decode_utf8(byte_ids: List[int]) -> str:
    return bytes(byte_ids).decode("utf-8", errors="replace")


def finetune_ncm_on_frozen_jepa(
    model: ByteTextJEPA,
    dataset: str,
    steps: int,
    batch_size: int,
    seq_len: int,
    lr: float,
    device: torch.device,
) -> None:
    """Phase 2 standalone NCM training on permanently frozen JEPA core."""
    if steps <= 0:
        return
    assert model.ncm_decoder is not None
    # Freeze JEPA core permanently
    model.byte_frontend.eval()
    model.backbone.eval()
    model.horizon_head.eval()
    for p in model.core_parameters():
        p.requires_grad_(False)

    model.ncm_decoder.train()
    opt = torch.optim.AdamW(model.ncm_parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.01)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    loader = build_code_dataloader(dataset, seq_len, batch_size, seed=1234, num_workers=0)
    data_iter = iter(loader)

    print(f"Fine-tuning frozen-core Upside-Down NCM Decoder for {steps} steps (lr={lr}) ...")
    for step in range(1, steps + 1):
        try:
            b_ids = next(data_iter)
        except StopIteration:
            data_iter = iter(loader)
            b_ids = next(data_iter)
        b_ids = b_ids.to(device)

        with torch.no_grad():
            with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                chunk_out = model.byte_frontend(b_ids)
                h = model.backbone(chunk_out.chunks, valid_mask=chunk_out.valid_mask)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            b_logits, j_logits = model.ncm_decoder(
                h.detach(),
                chunk_out.byte_to_chunk,
                b_ids,
                valid_mask=chunk_out.valid_mask,
            )
        loss, metrics = ncm_probe_loss(b_logits, j_logits, b_ids, chunk_out.boundary_mask)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.ncm_parameters(), 1.0)
        scaler.step(opt)
        scaler.update()

        if step == 1 or step % 100 == 0 or step == steps:
            print(
                f"  [NCM Phase 2] step {step:4d}/{steps} | bpb={metrics['probe/byte_bpb']:.3f} "
                f"jbp_f1={metrics['probe/jbp_f1']:.3f}"
            )
    model.ncm_decoder.eval()


@torch.no_grad()
def closed_loop_generate(
    model: ByteTextJEPA,
    prompt_str: str,
    num_chunks: int = 16,
    temperature: float = 0.7,
    top_p: float = 0.9,
    device: torch.device = torch.device("cpu"),
) -> str:
    """Prompt -> Frozen JEPA -> Predict next concept y_hat_{k+1} -> NCM+JBP decode -> repeat."""
    assert model.ncm_decoder is not None
    model.eval()
    cur_bytes = list(prompt_str.encode("utf-8", errors="ignore"))

    for _ in range(num_chunks):
        b_tensor = torch.tensor([cur_bytes[-512:]], device=device, dtype=torch.long)
        chunk_out = model.byte_frontend(b_tensor)
        h = model.backbone(chunk_out.chunks, valid_mask=chunk_out.valid_mask)
        k_last = int(chunk_out.chunk_counts[0].item()) - 1
        # Predict next concept state y_hat_{k_last + 1}
        next_concept = model.horizon_head(h[:, k_last : k_last + 1, :], horizon=1)  # (1, 1, D)

        # Render 1 chunk conditioned on next_concept, warmed up on recent prefix bytes
        new_bytes, _ = model.ncm_decoder.generate_from_concepts(
            concepts=next_concept,
            temperature=temperature,
            top_p=top_p,
            max_bytes_per_chunk=16,
            max_total_bytes=16,
            prefix_bytes=b_tensor,
            prefix_concepts=h,
            prefix_byte_to_chunk=chunk_out.byte_to_chunk,
        )
        cur_bytes.extend(new_bytes)

    return decode_utf8(cur_bytes)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Visual & Quantitative Upside-Down NCM Decoding Eval")
    p.add_argument("--checkpoint", type=str, required=True, help="Path to saved JEPA checkpoint (.pt)")
    p.add_argument("--dataset", type=str, default="codeparrot", choices=["codeparrot", "stack-smol-xs", "stdlib"])
    p.add_argument("--finetune-ncm-steps", type=int, default=0, help="Optional Phase 2 frozen-JEPA NCM training steps")
    p.add_argument("--finetune-batch-size", type=int, default=64)
    p.add_argument("--finetune-lr", type=float, default=1e-3)
    p.add_argument("--num-recon-samples", type=int, default=4)
    p.add_argument("--gen-chunks", type=int, default=16)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--seed", type=int, default=9999)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(args.checkpoint, map_location="cpu")
    cfg = ModelConfig(**ckpt["model_config"])
    model = ByteTextJEPA(cfg, include_ncm=True).to(device)
    missing, unexpected = model.load_state_dict(ckpt["model_state_dict"], strict=False)
    print(f"Loaded {args.checkpoint} (step={ckpt.get('step', '?')}) | missing={len(missing)} unexpected={len(unexpected)}")

    if args.finetune_ncm_steps > 0:
        finetune_ncm_on_frozen_jepa(
            model,
            dataset=args.dataset,
            steps=args.finetune_ncm_steps,
            batch_size=args.finetune_batch_size,
            seq_len=512,
            lr=args.finetune_lr,
            device=device,
        )

    model.eval()
    ds = StreamingCodeByteDataset(dataset_name=args.dataset, seq_len_bytes=256, seed=args.seed)
    samples = []
    for s in ds:
        samples.append(s)
        if len(samples) >= args.num_recon_samples:
            break

    print("\n" + "=" * 90)
    print("1. FREE-RUNNING NCM CONCEPT RECONSTRUCTION (NO TEACHER FORCING, GREEDY + JBP)")
    print("=" * 90)
    sims = []
    chunk_ratios = []
    for idx, sample in enumerate(samples):
        b_tensor = sample.unsqueeze(0).to(device)
        with torch.no_grad():
            chunk_out = model.byte_frontend(b_tensor)
            h = model.backbone(chunk_out.chunks, valid_mask=chunk_out.valid_mask)
            k_real = int(chunk_out.chunk_counts[0].item())
            recon_bytes, recon_bounds = model.ncm_decoder.generate_from_concepts(
                h[:, :k_real, :],
                temperature=0.0,
                max_bytes_per_chunk=24,
                max_total_bytes=320,
            )
        orig_text = decode_utf8(sample.tolist())
        recon_text = decode_utf8(recon_bytes)
        sim = difflib.SequenceMatcher(None, orig_text, recon_text).ratio()
        sims.append(sim)
        chunk_ratios.append(len(recon_bytes) / max(1, len(sample)))

        print(f"\n--- Sample {idx + 1} | chunks={k_real} | edit_sim={sim:.3f} | len_ratio={chunk_ratios[-1]:.2f} ---")
        print("[ORIGINAL]\n" + orig_text[:220])
        print("[NCM RECONSTRUCTED]\n" + recon_text[:220])

    print(f"\n>>> Mean Free-Running Edit Similarity: {sum(sims)/len(sims):.3f}")

    print("\n" + "=" * 90)
    print(f"2. CLOSED-LOOP LATENT ROLLOUT + NCM GENERATION ({args.gen_chunks} chunks, T={args.temperature})")
    print("=" * 90)
    prompts = [
        "def fibonacci(n):\n    ",
        "import torch\nimport torch.nn as nn\n\nclass ",
        "def parse_config(path):\n    with open(path, 'r') as f:\n        ",
    ]
    valid_ast = 0
    for p_idx, prompt in enumerate(prompts):
        gen = closed_loop_generate(
            model,
            prompt_str=prompt,
            num_chunks=args.gen_chunks,
            temperature=args.temperature,
            device=device,
        )
        # Check if any prefix/lines parse cleanly as Python
        syntax_ok = False
        try:
            ast.parse(gen)
            syntax_ok = True
        except SyntaxError:
            # Try trimming incomplete final line
            lines = gen.splitlines()
            if len(lines) > 1:
                try:
                    ast.parse("\n".join(lines[:-1]))
                    syntax_ok = True
                except SyntaxError:
                    pass
        valid_ast += int(syntax_ok)
        print(f"\n--- Prompt {p_idx + 1} (ast_valid={syntax_ok}) ---")
        print(gen)

    print(f"\n>>> AST Syntax Validity (trimmed final line): {valid_ast}/{len(prompts)}")


if __name__ == "__main__":
    main()
