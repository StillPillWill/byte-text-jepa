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
        tags=["v12", "x1-flow-matching", "block-dfm", "qsa-first", "fineweb-edu", "rtx3090"],
        config={
            "arch": "v12 Split-Backbone x1-Flow-Matching Byte-JEPA (119.6M) + 4B Block-Masked DFM Decoder (7.8M)",
            "dataset": "FineWeb-Edu sample-10BT (0xFF doc-separated UTF-8 bytes)",
            "seq_len": 2048,
            "targets": "swept prefix-inclusive EMA targets, ctx=[256,1024]B, n=[32,1024]B, x1-FM MSE + Logit-Normal tau",
            "qsa_scale": "sqrt(32) = 5.6569 (QSA-first [1 QSA + 3 DeltaNet] x 4)",
            "decoder": "4B Block-Masked DFM (tau=0.02+0.94u^2): (s(t), y_hat(t+32)) -> 4 slots x 8B = 32B parallel",
            "horizon_amp": 0.35,
            "pred_lr_mult": 1.5,
            "start_step": args.min_step,
        },
    )

    # Clean dashboard metric definitions (0_key/* sorts to the very top as the primary overview tab in W&B)
    wandb.define_metric("global_step")
    wandb.define_metric("*", step_metric="global_step")
    for k in (
        "0_key/val_bpb", "0_key/val_jepa_loss", "0_key/train_fm_loss", "0_key/train_dec_bpb", "0_key/ms_per_step",
        "val/bpb", "val/span_bpb", "dec/bpb_train", "loss/jepa", "val/jepa_loss",
    ):
        wandb.define_metric(k, summary="min")
    for k in (
        "0_key/val_forecast_gain", "0_key/val_jepa_vs_copy", "0_key/val_docswap_gap",
        "0_key/eff_rank", "0_key/sens_ratio",
        "val/forecast_gain", "collapse/eff_rank", "sens/ratio",
    ):
        wandb.define_metric(k, summary="max")

    path = Path(args.jsonl)
    log_path = Path(args.log_file)
    pos = 0
    log_pos = 0
    last_telem = 0.0
    last_step = args.min_step

    sample_rows = []
    cur_sample = {}
    val_step_seen = args.min_step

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
                        rec.pop("ncm/pred_bpb", None)
                        # Mirror the core decision metrics into top-level `0_key/` tab
                        if "val/bpb" in rec:
                            rec["0_key/val_bpb"] = rec["val/bpb"]
                        if "val/forecast_gain" in rec:
                            rec["0_key/val_forecast_gain"] = rec["val/forecast_gain"]
                        if "val/jepa_loss" in rec:
                            rec["0_key/val_jepa_loss"] = rec["val/jepa_loss"]
                            if "val/copy_loss" in rec:
                                rec["0_key/val_jepa_vs_copy"] = rec["val/copy_loss"] - rec["val/jepa_loss"]
                            if "val/jepa_docswap" in rec:
                                rec["0_key/val_docswap_gap"] = rec["val/jepa_docswap"] - rec["val/jepa_loss"]
                        if "loss/jepa" in rec:
                            rec["0_key/train_fm_loss"] = rec["loss/jepa"]
                        if "dec/bpb_train" in rec:
                            rec["0_key/train_dec_bpb"] = rec["dec/bpb_train"]
                        if "collapse/eff_rank" in rec:
                            rec["0_key/eff_rank"] = rec["collapse/eff_rank"]
                        if "sens/ratio" in rec:
                            rec["0_key/sens_ratio"] = rec["sens/ratio"]
                        if "perf/gpu_ms_total" in rec:
                            rec["0_key/ms_per_step"] = rec["perf/gpu_ms_total"]

                        rec["global_step"] = step
                        last_step = max(last_step, step)
                        now = time.time()
                        if now - last_telem >= 15.0:
                            rec.update(poll_gpu_telemetry())
                            last_telem = now
                        run.log(rec, step=step)
                    pos = f.tell()

            # Tail live v12 [VAL]/[GEN] text samples into 0_key/samples W&B Table!
            if log_path.is_file():
                with log_path.open("r", encoding="utf-8", errors="replace") as lf:
                    lf.seek(log_pos)
                    for line in lf:
                        mv = re.search(r"\[VAL\]\s+step\s+(\d+)", line)
                        if mv:
                            val_step_seen = int(mv.group(1))
                        mg = re.search(r"\[GEN\]\s+\d+\s+bytes in\s+\d+\s+steps\s+\(avg\s+([0-9.]+)\s+B/step", line)
                        if mg:
                            cur_sample = {"step": val_step_seen, "avg_emit": float(mg.group(1))}
                        elif cur_sample and "PROMPT(end):" in line:
                            cur_sample["prompt"] = line.split("PROMPT(end):", 1)[1].strip()
                        elif cur_sample and "TRUE NEXT" in line and ":" in line:
                            cur_sample["true_next"] = line.split(":", 1)[1].strip()
                        elif cur_sample and "GENERATED" in line and ":" in line:
                            cur_sample["generated"] = line.split(":", 1)[1].strip()
                            if cur_sample["step"] >= args.min_step:
                                sample_rows.append([
                                    cur_sample["step"],
                                    cur_sample["avg_emit"],
                                    cur_sample.get("prompt", ""),
                                    cur_sample.get("true_next", ""),
                                    cur_sample["generated"],
                                ])
                                tbl = wandb.Table(
                                    columns=["step", "avg_emit_bytes", "prompt", "true_next", "generated"],
                                    data=sample_rows[-40:],
                                )
                                run.log({"0_key/samples": tbl, "global_step": max(last_step, cur_sample["step"])}, step=max(last_step, cur_sample["step"]))
                            cur_sample = {}
                    log_pos = lf.tell()

            time.sleep(2.0)
    except KeyboardInterrupt:
        pass
    finally:
        run.finish()


if __name__ == "__main__":
    main()
