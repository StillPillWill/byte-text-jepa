"""Zero-PyTorch background W&B syncer that tails Zig's metrics.jsonl and logs live to W&B."""
import argparse
import json
import time
from pathlib import Path

import wandb


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--jsonl", type=str, default="metrics.jsonl")
    p.add_argument("--project", type=str, default="byte-text-jepa-3090")
    p.add_argument("--name", type=str, default="zig-cuda-3090")
    args = p.parse_args()

    run = wandb.init(project=args.project, name=args.name)
    path = Path(args.jsonl)
    pos = 0
    try:
        while True:
            if path.is_file():
                with path.open("r", encoding="utf-8") as f:
                    f.seek(pos)
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        rec = json.loads(line)
                        step = rec.pop("step", None)
                        run.log(rec, step=step)
                    pos = f.tell()
            time.sleep(2.0)
    except KeyboardInterrupt:
        pass
    finally:
        run.finish()


if __name__ == "__main__":
    main()
