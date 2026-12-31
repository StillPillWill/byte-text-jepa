"""Zero-PyTorch background W&B + GPU telemetry + live sample monitor for Zig+CUDA RTX 3090 runs."""
import argparse
import json
import re
import subprocess
import time
from pathlib import Path

import wandb


def poll_gpu_telemetry() -> dict:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,temperature.gpu,power.draw,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3,
        ).strip().splitlines()[0]
        util, temp, power, mem_used, mem_tot = [float(x.strip()) for x in out.split(",")]
        return {
            "sys/gpu_util_pct": util,
            "sys/gpu_temp_c": temp,
            "sys/gpu_power_w": power,
            "sys/vram_smi_gb": mem_used / 1024.0,
            "sys/vram_total_gb": mem_tot / 1024.0,
        }
    except Exception:
        return {}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--jsonl", type=str, default="metrics.jsonl")
    p.add_argument("--log-file", type=str, default="train_live.log")
    p.add_argument("--project", type=str, default="byte-text-jepa-3090")
    p.add_argument("--name", type=str, default="jepa-v5.1-hnet-rev-3090")
    p.add_argument("--id", type=str, default=None, help="Optional W&B run ID for exact resume")
    p.add_argument("--min-step", type=int, default=0, help="Only log steps >= min-step (clean cutover for new arch)")
    args = p.parse_args()

    run = wandb.init(
        project=args.project,
        name=args.name,
        id=args.id,
        resume="allow" if args.id else None,
        tags=["v5.1", "reversed-hnet", "qsa-sqrt32", "fineweb-edu", "rtx3090"],
        config={
            "arch": "v5.1 EMA Multi-Horizon Byte-JEPA (124.4M) + Reversed H-Net 4L DeltaNet Adaptive Decoder (3.97M)",
            "dataset": "FineWeb-Edu (12.0 GB raw UTF-8 bytes)",
            "seq_len": 2048,
            "blocks": "16 x 128B (1n/2n/4n/8n, 240-pool hard negs)",
            "qsa_scale": "sqrt(32) = 5.6569 (RMSNorm QK-Norm parity)",
            "decoder": "Causal H-Net Dechunker + 4L DeltaNet (d=256) + Selective Commit Gate (tau=1.80, aux_w=0.25)",
            "start_step": args.min_step,
        },
    )

    # Clean dashboard metric definitions (auto-summary min/max in W&B UI)
    wandb.define_metric("global_step")
    wandb.define_metric("*", step_metric="global_step")
    for k in ("dec/bpb", "dec/sel_bpb", "val/dec_bpb", "val/sel_bpb", "loss/nce", "val/nce"):
        wandb.define_metric(k, summary="min")
    for k in ("diag/zo_ret_h1", "diag/indoc_h1", "val/zo_ret_h1", "val/indoc_h1", "dec/commit_rate", "val/commit_rate"):
        wandb.define_metric(k, summary="max")

    path = Path(args.jsonl)
    log_path = Path(args.log_file)
    pos = 0
    log_pos = log_path.stat().st_size if log_path.is_file() else 0
    last_telem = 0.0
    last_step = args.min_step

    sample_rows = []
    cur_sample = {}

    try:
        while True:
            if path.is_file():
                with path.open("r", encoding="utf-8") as f:
                    f.seek(pos)
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            rec = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        step = int(rec.pop("step", last_step))
                        if step < args.min_step:
                            continue
                        rec.pop("stage", None)
                        rec.pop("ncm/pred_bpb", None)  # legacy RVQ-NCM alias; use dec/bpb instead
                        rec["global_step"] = step
                        last_step = max(last_step, step)
                        now = time.time()
                        if now - last_telem >= 15.0:
                            rec.update(poll_gpu_telemetry())
                            last_telem = now
                        run.log(rec, step=step)
                    pos = f.tell()

            # Tail live H-Net adaptive text samples into a W&B Table!
            if log_path.is_file():
                with log_path.open("r", encoding="utf-8", errors="replace") as lf:
                    lf.seek(log_pos)
                    for line in lf:
                        m = re.search(r"\[LIVE REVERSED H-NET ADAPTIVE SAMPLE \(avgEmit=([0-9.]+)B/JEPA-step", line)
                        if m:
                            cur_sample = {"step": last_step, "avg_emit": float(m.group(1))}
                        elif cur_sample and "PROMPT   :" in line:
                            cur_sample["prompt"] = line.split("PROMPT   :", 1)[1].strip()
                        elif cur_sample and "TRUE NEXT:" in line:
                            cur_sample["true_next"] = line.split("TRUE NEXT:", 1)[1].strip()
                        elif cur_sample and "HNET-REV :" in line:
                            cur_sample["generated"] = line.split("HNET-REV :", 1)[1].strip()
                            sample_rows.append([
                                cur_sample["step"],
                                cur_sample["avg_emit"],
                                cur_sample.get("prompt", ""),
                                cur_sample.get("true_next", ""),
                                cur_sample["generated"],
                            ])
                            tbl = wandb.Table(
                                columns=["step", "avg_emit_bytes", "prompt", "true_next", "hnet_rev_generated"],
                                data=sample_rows[-40:],
                            )
                            run.log({"samples/hnet_rev": tbl, "global_step": last_step}, step=last_step)
                            cur_sample = {}
                    log_pos = lf.tell()

            time.sleep(2.0)
    except KeyboardInterrupt:
        pass
    finally:
        run.finish()


if __name__ == "__main__":
    main()
