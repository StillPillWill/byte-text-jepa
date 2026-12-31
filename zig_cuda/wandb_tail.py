"""Zero-PyTorch background W&B + GPU telemetry monitor for Zig+CUDA RTX 3090 runs."""
import argparse
import json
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
    p.add_argument("--project", type=str, default="byte-text-jepa-3090")
    p.add_argument("--name", type=str, default="zig-cuda-190m-3090")
    p.add_argument("--id", type=str, default=None, help="Optional W&B run ID for exact resume")
    args = p.parse_args()

    run = wandb.init(project=args.project, name=args.name, id=args.id, resume="allow")
    path = Path(args.jsonl)
    pos = 0
    last_telem = 0.0
    last_step = 0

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
                        rec.pop("stage", None)
                        last_step = max(last_step, step)
                        now = time.time()
                        if now - last_telem >= 15.0:
                            rec.update(poll_gpu_telemetry())
                            last_telem = now
                        run.log(rec, step=step)
                    pos = f.tell()
            time.sleep(2.0)
    except KeyboardInterrupt:
        pass
    finally:
        run.finish()


if __name__ == "__main__":
    main()
