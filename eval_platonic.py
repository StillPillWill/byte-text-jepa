import argparse
import glob
import math
import os
import random
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F

from jepa_model.config import ModelConfig
from jepa_model.data import StreamingCodeByteDataset
from jepa_model.model import ByteTextJEPA


def linear_cka(X: torch.Tensor, Y: torch.Tensor) -> float:
    """Linear Centered Kernel Alignment (CKA) between X (N, D1) and Y (N, D2) in FP32."""
    X = X.float()
    Y = Y.float()
    X = X - X.mean(dim=0, keepdim=True)
    Y = Y - Y.mean(dim=0, keepdim=True)
    # Using feature-space formulation: ||Y^T X||_F^2 / (||X^T X||_F * ||Y^T Y||_F)
    ytx = Y.T @ X
    xtx = X.T @ X
    yty = Y.T @ Y
    hsic_xy = (ytx * ytx).sum()
    hsic_xx = (xtx * xtx).sum().clamp(min=1e-12)
    hsic_yy = (yty * yty).sum().clamp(min=1e-12)
    return float((hsic_xy / torch.sqrt(hsic_xx * hsic_yy)).item())


def mutual_knn(X: torch.Tensor, Y: torch.Tensor, k: int = 10) -> float:
    """Mutual k-NN alignment (Platonic Representation Hypothesis metric, Huh et al. 2024)."""
    X = F.normalize(X.float(), p=2, dim=-1, eps=1e-8)
    Y = F.normalize(Y.float(), p=2, dim=-1, eps=1e-8)
    N = X.shape[0]
    k = min(k, N - 1)

    sim_x = X @ X.T
    sim_y = Y @ Y.T
    sim_x.fill_diagonal_(-1e9)
    sim_y.fill_diagonal_(-1e9)

    nn_x = sim_x.topk(k, dim=-1).indices  # (N, k)
    nn_y = sim_y.topk(k, dim=-1).indices  # (N, k)

    # Count shared neighbors per sample
    matches = (nn_x.unsqueeze(-1) == nn_y.unsqueeze(-2)).any(dim=-1).float().mean(dim=-1)
    return float(matches.mean().item())


def ridge_r2(X: torch.Tensor, Y: torch.Tensor, alpha: float = 10.0) -> float:
    """Out-of-sample Ridge regression R^2 predicting Y from X (80/20 split)."""
    X = X.float()
    Y = Y.float()
    N = X.shape[0]
    n_train = int(0.8 * N)
    X_tr, X_te = X[:n_train], X[n_train:]
    Y_tr, Y_te = Y[:n_train], Y[n_train:]

    x_mean = X_tr.mean(dim=0, keepdim=True)
    y_mean = Y_tr.mean(dim=0, keepdim=True)
    X_tr = X_tr - x_mean
    X_te = X_te - x_mean
    Y_tr = Y_tr - y_mean
    Y_te = Y_te - y_mean

    D = X_tr.shape[1]
    A = X_tr.T @ X_tr + alpha * torch.eye(D, device=X.device, dtype=torch.float32)
    B = X_tr.T @ Y_tr
    W = torch.linalg.solve(A, B)
    Y_pred = X_te @ W

    ss_res = (Y_te - Y_pred).pow(2).sum()
    ss_tot = Y_te.pow(2).sum().clamp(min=1e-12)
    return float((1.0 - ss_res / ss_tot).item())


def collect_eval_snippets(dataset: str, seq_len: int, num_samples: int, seed: int) -> Tuple[torch.Tensor, List[str]]:
    """Collect held-out UTF-8 Python code windows and their decoded strings."""
    ds = StreamingCodeByteDataset(dataset_name=dataset, seq_len_bytes=seq_len, seed=seed)
    byte_tensors: List[torch.Tensor] = []
    texts: List[str] = []
    for sample in ds:
        byte_tensors.append(sample)
        texts.append(bytes(sample.tolist()).decode("utf-8", errors="replace"))
        if len(byte_tensors) >= num_samples:
            break
    return torch.stack(byte_tensors, dim=0), texts


@torch.no_grad()
def extract_baseline_lm_features_and_bpb(
    model,
    byte_batch: torch.Tensor,
    device: torch.device,
    batch_size: int = 16,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Extract mean-pooled hidden states (N, D) and exact next-byte bpb for BaselineByteLM."""
    model.eval()
    N = byte_batch.shape[0]
    pooled_list = []
    ce_sum = 0.0
    n_toks = 0
    for i in range(0, N, batch_size):
        b_ids = byte_batch[i : i + batch_size].to(device)
        logits, h = model(b_ids[:, :-1])
        pooled_list.append(h.float().mean(dim=1).cpu())
        ce_sum += float(
            F.cross_entropy(logits.reshape(-1, 256), b_ids[:, 1:].reshape(-1), reduction="sum").item()
        )
        n_toks += int(b_ids[:, 1:].numel())
    return torch.cat(pooled_list, dim=0), {"lm_bpb": (ce_sum / max(1, n_toks)) / math.log(2.0)}


@torch.no_grad()
def extract_jepa_features_and_bpb(
    model: ByteTextJEPA,
    byte_batch: torch.Tensor,
    device: torch.device,
    batch_size: int = 32,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Extract mean-pooled JEPA concept vectors (N, D) + current-chunk & predictive next-chunk bpb."""
    model.eval()
    N = byte_batch.shape[0]
    pooled_list = []

    recon_ce_sum = 0.0
    recon_tokens = 0
    zero_recon_ce_sum = 0.0
    fut_ce_sum = 0.0
    zero_fut_ce_sum = 0.0
    fut_tokens = 0
    zo_ret_h1_list = []

    for i in range(0, N, batch_size):
        b_ids = byte_batch[i : i + batch_size].to(device)
        out = model(b_ids)
        h = out.h_online.float()  # (B, K, D)
        valid = out.chunk_out.valid_mask.float()  # (B, K)

        # Mean-pool valid chunk concepts per snippet
        pooled = (h * valid.unsqueeze(-1)).sum(dim=1) / valid.sum(dim=1, keepdim=True).clamp(min=1.0)
        pooled_list.append(pooled.cpu())

        # Zero-overlap h=1 retrieval accuracy on eval batch
        B_cur = b_ids.shape[0]
        if B_cur >= 2 and (0, 1) in out.preds_by_pair:
            labels = torch.arange(B_cur, device=device)
            p_n = F.normalize(out.preds_by_pair[(0, 1)].float(), p=2, dim=-1, eps=1e-6)
            t_n = F.normalize(out.y_future_blocks[:, 0, :].float(), p=2, dim=-1, eps=1e-6)
            zo_ret_h1_list.append(float((torch.matmul(p_n, t_n.T).argmax(dim=-1) == labels).float().mean().item()))

        if model.ncm_decoder is not None:
            logits_cur, _ = model.ncm_decoder(
                out.h_online, out.chunk_out.byte_to_chunk, b_ids, valid_mask=out.chunk_out.valid_mask
            )
            recon_ce_sum += float(
                F.cross_entropy(logits_cur.reshape(-1, 256), b_ids.reshape(-1), reduction="sum").item()
            )
            logits_zero, _ = model.ncm_decoder(
                torch.zeros_like(out.h_online),
                out.chunk_out.byte_to_chunk,
                b_ids,
                valid_mask=out.chunk_out.valid_mask,
            )
            zero_recon_ce_sum += float(
                F.cross_entropy(logits_zero.reshape(-1, 256), b_ids.reshape(-1), reduction="sum").item()
            )
            recon_tokens += int(b_ids.numel())

        if model.future_probe is not None and (0, 1) in out.preds_by_pair:
            M = out.num_blocks
            blk_len = out.block_len_bytes
            pred_blocks = torch.stack([out.preds_by_pair[(j - 1, j)] for j in range(1, M)], dim=1)
            fut_bytes = b_ids[:, blk_len : M * blk_len]
            b2blk = (
                torch.arange(M - 1, device=device, dtype=torch.long)
                .repeat_interleave(blk_len)
                .unsqueeze(0)
                .expand(B_cur, -1)
            )
            logits_f, _ = model.future_probe(pred_blocks, b2blk, fut_bytes)
            logits_fz, _ = model.future_probe(torch.zeros_like(pred_blocks), b2blk, fut_bytes)
            fut_ce_sum += float(
                F.cross_entropy(logits_f.reshape(-1, 256), fut_bytes.reshape(-1), reduction="sum").item()
            )
            zero_fut_ce_sum += float(
                F.cross_entropy(logits_fz.reshape(-1, 256), fut_bytes.reshape(-1), reduction="sum").item()
            )
            fut_tokens += int(fut_bytes.numel())

    metrics: Dict[str, float] = {}
    if zo_ret_h1_list:
        metrics["zo_ret_h1"] = sum(zo_ret_h1_list) / len(zo_ret_h1_list)
    if recon_tokens > 0:
        recon_bpb = (recon_ce_sum / recon_tokens) / math.log(2.0)
        zero_bpb = (zero_recon_ce_sum / recon_tokens) / math.log(2.0)
        metrics["recon_bpb"] = recon_bpb
        metrics["zero_recon_bpb"] = zero_bpb
        metrics["jepa_recon_gain_bpb"] = zero_bpb - recon_bpb
    if fut_tokens > 0:
        fut_bpb = (fut_ce_sum / fut_tokens) / math.log(2.0)
        zero_fbpb = (zero_fut_ce_sum / fut_tokens) / math.log(2.0)
        metrics["future_block_bpb"] = fut_bpb
        metrics["zero_future_bpb"] = zero_fbpb
        metrics["jepa_pred_gain_bpb"] = zero_fbpb - fut_bpb

    return torch.cat(pooled_list, dim=0), metrics


@torch.no_grad()
def extract_hf_layer_features(
    model_name: str,
    texts: List[str],
    device: torch.device,
    batch_size: int = 16,
) -> Dict[str, torch.Tensor]:
    """Extract mean-pooled hidden states at early, mid, and late layers of a HuggingFace model."""
    from transformers import AutoModel, AutoTokenizer

    print(f"Loading reference model: {model_name} ...")
    tok = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token or tok.unk_token

    dtype = torch.float16 if device.type == "cuda" else torch.float32
    hf_model = AutoModel.from_pretrained(
        model_name,
        torch_dtype=dtype,
        output_hidden_states=True,
        trust_remote_code=True,
    ).to(device)
    hf_model.eval()

    # Probe layer count
    sample_enc = tok(texts[:2], return_tensors="pt", padding=True, truncation=True, max_length=256).to(device)
    sample_out = hf_model(**sample_enc)
    num_hs = len(sample_out.hidden_states)  # embedding + L layers
    # Pick early (~20%), mid (~50%), late (~85%), and final (100%)
    layer_indices = sorted(
        set(
            [
                max(1, int(0.2 * (num_hs - 1))),
                max(1, int(0.5 * (num_hs - 1))),
                max(1, int(0.85 * (num_hs - 1))),
                num_hs - 1,
            ]
        )
    )
    feats: Dict[str, List[torch.Tensor]] = {f"L{idx}/{num_hs - 1}": [] for idx in layer_indices}

    for i in range(0, len(texts), batch_size):
        enc = tok(
            texts[i : i + batch_size],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=256,
        ).to(device)
        out = hf_model(**enc)
        mask = enc["attention_mask"].float().unsqueeze(-1)  # (B, T, 1)
        denom = mask.sum(dim=1).clamp(min=1.0)
        for idx in layer_indices:
            hs = out.hidden_states[idx].float()
            pooled = (hs * mask).sum(dim=1) / denom
            feats[f"L{idx}/{num_hs - 1}"].append(pooled.cpu())

    del hf_model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {k: torch.cat(v, dim=0) for k, v in feats.items()}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Platonic Representation Alignment Eval for Byte-Text-JEPA")
    p.add_argument(
        "--checkpoints",
        nargs="+",
        default=[],
        help="Paths or globs to saved JEPA checkpoints (e.g. checkpoints/jepa_v0.1_step*.pt)",
    )
    p.add_argument(
        "--ref-models",
        nargs="+",
        default=["Qwen/Qwen2.5-Coder-0.5B", "galilai-group/platonic-jepa-wiki-bert-l"],
        help="HuggingFace reference models to compare against",
    )
    p.add_argument(
        "--dataset",
        type=str,
        default="codeparrot",
        choices=["codeparrot", "stack-smol-xs", "stdlib", "stdlib-train", "stdlib-eval"],
    )
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--num-samples", type=int, default=256)
    p.add_argument("--knn-k", type=int, default=10)
    p.add_argument("--seed", type=int, default=9999)
    p.add_argument("--wandb-project", type=str, default="")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Expand globs
    ckpt_paths: List[str] = []
    for pat in args.checkpoints:
        matches = sorted(glob.glob(pat))
        ckpt_paths.extend(matches if matches else [pat])

    print(f"Collecting {args.num_samples} held-out Python snippets from '{args.dataset}' (seed={args.seed}) ...")
    byte_batch, texts = collect_eval_snippets(args.dataset, args.seq_len, args.num_samples, args.seed)

    # Extract reference model representations once
    ref_feats: Dict[str, Dict[str, torch.Tensor]] = {}
    for ref_name in args.ref_models:
        try:
            ref_feats[ref_name] = extract_hf_layer_features(ref_name, texts, device)
        except Exception as e:
            print(f"[WARN] Could not load reference model '{ref_name}': {e}")

    # Evaluate random-init baseline + every checkpoint (auto-detects JEPA vs BaselineByteLM)
    eval_entries = []
    base_cfg = ModelConfig()
    for path in ckpt_paths:
        first_ckpt = torch.load(path, map_location="cpu")
        if first_ckpt.get("arch") != "baseline_lm":
            base_cfg = ModelConfig(**first_ckpt["model_config"])
            break

    torch.manual_seed(0)
    rand_model = ByteTextJEPA(base_cfg, include_ncm=True).to(device)
    eval_entries.append(("random_init", "jepa", rand_model))

    for path in ckpt_paths:
        ckpt = torch.load(path, map_location="cpu")
        cfg = ModelConfig(**ckpt["model_config"])
        if ckpt.get("arch") == "baseline_lm":
            from train_baseline_lm import BaselineByteLM

            m = BaselineByteLM(cfg)
            m.load_state_dict(ckpt["model_state_dict"])
            label = f"lm_s{ckpt.get('step', Path(path).stem)}"
            eval_entries.append((label, "baseline_lm", m.to(device)))
        else:
            has_ncm = "ncm_decoder.byte_head.weight" in ckpt["model_state_dict"]
            m = ByteTextJEPA(cfg, include_ncm=has_ncm)
            m.load_state_dict(ckpt["model_state_dict"], strict=False)
            label = f"jepa_s{ckpt.get('step', Path(path).stem)}"
            eval_entries.append((label, "jepa", m.to(device)))

    wandb_run = None
    if args.wandb_project:
        import wandb

        wandb_run = wandb.init(project=args.wandb_project, name="platonic-alignment-eval")

    print("\n" + "=" * 96)
    print(f"{'Checkpoint':<14} | {'Ref Model':<36} | {'Layer':<8} | {'CKA':>6} | {'mKNN@10':>7} | {'RidgeR2':>7}")
    print("=" * 96)

    for label, kind, model in eval_entries:
        if kind == "baseline_lm":
            jepa_feats, bpb_metrics = extract_baseline_lm_features_and_bpb(model, byte_batch, device)
        else:
            jepa_feats, bpb_metrics = extract_jepa_features_and_bpb(model, byte_batch, device)
        bpb_str = " ".join(f"{k}={v:.3f}" for k, v in bpb_metrics.items())
        if bpb_str:
            print(f"[{label}] {bpb_str}")

        for ref_name, layer_dict in ref_feats.items():
            short_ref = ref_name.split("/")[-1][:35]
            for layer_name, r_feats in layer_dict.items():
                cka = linear_cka(jepa_feats, r_feats)
                mknn = mutual_knn(jepa_feats, r_feats, k=args.knn_k)
                r2 = ridge_r2(jepa_feats, r_feats)
                print(
                    f"{label:<14} | {short_ref:<36} | {layer_name:<8} | {cka:6.3f} | {mknn:7.3f} | {r2:7.3f}"
                )
                if wandb_run is not None:
                    wandb_run.log(
                        {
                            f"platonic/{short_ref}/{layer_name}/cka": cka,
                            f"platonic/{short_ref}/{layer_name}/mknn": mknn,
                            f"platonic/{short_ref}/{layer_name}/ridge_r2": r2,
                            **{f"eval/{k}": v for k, v in bpb_metrics.items()},
                        }
                    )
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Also compute direct alignment between the two reference models themselves (upper-bound anchor!)
    ref_names = list(ref_feats.keys())
    if len(ref_names) >= 2:
        r1_name, r2_name = ref_names[0], ref_names[1]
        r1_last = list(ref_feats[r1_name].items())[-1]
        r2_last = list(ref_feats[r2_name].items())[-1]
        cka = linear_cka(r1_last[1], r2_last[1])
        mknn = mutual_knn(r1_last[1], r2_last[1], k=args.knn_k)
        print("-" * 96)
        print(
            f"REF-vs-REF     | {r1_name.split('/')[-1]} ({r1_last[0]}) vs {r2_name.split('/')[-1]} ({r2_last[0]}) "
            f"| CKA={cka:.3f} | mKNN@{args.knn_k}={mknn:.3f}"
        )

    print("=" * 96)
    if wandb_run is not None:
        wandb_run.finish()


if __name__ == "__main__":
    main()
