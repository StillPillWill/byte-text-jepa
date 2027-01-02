"""Zero-PyTorch instant-start streaming dataset feeder for Zig+CUDA Byte-Text-JEPA.

Streams ungated HuggingFace text/code datasets directly to flat raw UTF-8 .bin files
so the RTX 3090 starts training in <3 seconds (as soon as --ready-mb is flushed)
while the rest of the dataset continues streaming in the background!

Hot-swappable presets:
    wikitext103  (default): Salesforce/wikitext / wikitext-103-raw-v1 (~515 MB train, 1.1 MB val)
    wikitext2             : Salesforce/wikitext / wikitext-2-raw-v1
    fineweb_edu           : HuggingFaceFW/fineweb-edu / sample-10BT (multi-GB)
    codeparrot            : codeparrot/codeparrot-clean (Python code)
    custom                : pass --hf-repo, --hf-config, --text-field

Usage:
    python3 stream_dataset.py --dataset wikitext103 --train-out train_stream.bin --val-out val_stream.bin
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

# D10: documents end with 0xFF, a byte that never occurs in valid UTF-8, so the trainer can find document
# boundaries exactly and mask out context/target pairs that cross one. (Previously documents were joined with "\n".)
DOC_SEP = b"\xff"

from datasets import load_dataset

PRESETS = {
    "wikitext103": {
        "repo": "Salesforce/wikitext",
        "config": "wikitext-103-raw-v1",
        "text_field": "text",
        "has_val_split": True,
        "default_max_mb": 0,  # 0 = stream full WikiText-103 (~515 MB)
    },
    "wikitext2": {
        "repo": "Salesforce/wikitext",
        "config": "wikitext-2-raw-v1",
        "text_field": "text",
        "has_val_split": True,
        "default_max_mb": 0,
    },
    "fineweb_edu": {
        "repo": "HuggingFaceFW/fineweb-edu",
        "config": "sample-10BT",
        "text_field": "text",
        "has_val_split": False,
        "default_max_mb": 12288,
    },
    "codeparrot": {
        "repo": "codeparrot/codeparrot-clean",
        "config": None,
        "text_field": "content",
        "has_val_split": False,
        "default_max_mb": 4096,
    },
}


def stream_split(repo: str, config: str | None, split: str, text_field: str):
    kwargs = {"split": split, "streaming": True}
    if config:
        return load_dataset(repo, config, **kwargs)
    return load_dataset(repo, **kwargs)


def write_validation_split(
    repo: str, config: str | None, text_field: str, val_out: Path, max_val_bytes: int
) -> int:
    if val_out.is_file() and val_out.stat().st_size >= 256 * 1024:
        print(f"[stream] Reusing existing val file {val_out} ({val_out.stat().st_size / 1e6:.2f} MB)", flush=True)
        return val_out.stat().st_size

    tmp = val_out.with_suffix(".bin.part")
    written = 0
    ds = stream_split(repo, config, "validation", text_field)
    with tmp.open("wb") as f:
        for row in ds:
            text = (row.get(text_field) or "").strip()
            if not text:
                continue
            raw = text.encode("utf-8", errors="ignore") + DOC_SEP
            f.write(raw)
            written += len(raw)
            if max_val_bytes > 0 and written >= max_val_bytes:
                break
        f.flush()
    tmp.replace(val_out)
    print(f"[stream] Wrote validation split {val_out} ({written / 1e6:.2f} MB)", flush=True)
    return written


def main() -> None:
    p = argparse.ArgumentParser(description="Instant-start background streaming UTF-8 dataset feeder")
    p.add_argument("--dataset", type=str, default="fineweb_edu", choices=list(PRESETS.keys()) + ["custom"])
    p.add_argument("--hf-repo", type=str, default="")
    p.add_argument("--hf-config", type=str, default="")
    p.add_argument("--text-field", type=str, default="text")
    p.add_argument("--train-out", type=str, default="train_stream.bin")
    p.add_argument("--val-out", type=str, default="val_stream.bin")
    p.add_argument("--max-mb", type=int, default=-1, help="Max train MB (0 = full dataset, -1 = preset default)")
    p.add_argument("--val-mb", type=int, default=32, help="Max val MB for datasets without dedicated val split")
    p.add_argument("--ready-mb", type=int, default=8, help="Flush & mark ready after this many MB so GPU starts ASAP")
    p.add_argument("--overwrite", action="store_true", help="Re-stream even if train_stream.bin already exists")
    args = p.parse_args()

    if args.dataset == "custom":
        if not args.hf_repo:
            raise ValueError("--hf-repo is required when --dataset custom")
        repo = args.hf_repo
        config = args.hf_config or None
        text_field = args.text_field
        has_val = False
        default_max = 4096
    else:
        preset = PRESETS[args.dataset]
        repo = preset["repo"]
        config = preset["config"]
        text_field = preset["text_field"]
        has_val = preset["has_val_split"]
        default_max = preset["default_max_mb"]

    max_mb = default_max if args.max_mb < 0 else args.max_mb
    max_train_bytes = max_mb * 1024 * 1024 if max_mb > 0 else 0
    max_val_bytes = args.val_mb * 1024 * 1024
    ready_bytes = args.ready_mb * 1024 * 1024

    train_path = Path(args.train_out)
    val_path = Path(args.val_out)
    ready_flag = Path(str(train_path) + ".ready")

    print(f"[stream] Dataset={args.dataset} ({repo} / {config or 'default'}) -> {train_path}", flush=True)
    t0 = time.perf_counter()

    # 1. Dedicated held-out validation split first (WikiText-103 val is ~1.1 MB -> <1s!)
    if has_val:
        write_validation_split(repo, config, text_field, val_path, max_val_bytes)

    if train_path.is_file() and not args.overwrite and train_path.stat().st_size >= ready_bytes:
        print(
            f"[stream] Reusing existing {train_path} ({train_path.stat().st_size / (1024*1024):.1f} MB) — ready immediately!",
            flush=True,
        )
        ready_flag.write_text(json.dumps({"dataset": args.dataset, "bytes": train_path.stat().st_size}))
        return

    # 2. Stream training split directly to train_stream.bin with frequent 1 MB flushes so Zig mmap expands live!
    train_written = 0
    val_written = 0
    since_flush = 0
    marked_ready = False
    docs = 0

    ds_train = stream_split(repo, config, "train", text_field)
    val_fh = None if has_val else val_path.open("wb")
    try:
        with train_path.open("wb") as f_tr:
            for row in ds_train:
                text = row.get(text_field) or ""
                if not text or text.isspace():
                    continue
                raw = text.encode("utf-8", errors="ignore") + DOC_SEP
                docs += 1

                if val_fh is not None and val_written < max_val_bytes:
                    h = int.from_bytes(hashlib.blake2b(raw[:128], digest_size=4).digest(), "little")
                    if (h % 50) == 0:
                        val_fh.write(raw)
                        val_written += len(raw)
                        if val_written % (1024 * 1024) < len(raw):
                            val_fh.flush()
                        continue

                f_tr.write(raw)
                train_written += len(raw)
                since_flush += len(raw)

                if since_flush >= 256 * 1024:  # flush every 256 KB so Zig mmap sees growing file immediately
                    f_tr.flush()
                    since_flush = 0

                if not marked_ready and train_written >= ready_bytes:
                    f_tr.flush()
                    if val_fh is not None:
                        val_fh.flush()
                    ready_flag.write_text(json.dumps({"dataset": args.dataset, "bytes": train_written}))
                    marked_ready = True
                    print(
                        f"[stream] READY in {time.perf_counter() - t0:.1f}s "
                        f"({train_written / (1024*1024):.1f} MB buffered — GPU can train now while streaming continues!)",
                        flush=True,
                    )

                if docs % 50000 == 0:
                    dt = max(time.perf_counter() - t0, 1e-3)
                    print(
                        f"[stream] docs={docs:,} | train={train_written / (1024*1024):.1f} MB "
                        f"| rate={train_written / (1024*1024*dt):.1f} MB/s",
                        flush=True,
                    )

                if max_train_bytes > 0 and train_written >= max_train_bytes:
                    break

            f_tr.flush()
            if not marked_ready:
                ready_flag.write_text(json.dumps({"dataset": args.dataset, "bytes": train_written}))
    finally:
        if val_fh is not None:
            val_fh.close()

    dt = time.perf_counter() - t0
    print(
        f"[stream] Completed {args.dataset} in {dt:.1f}s | train={train_written / (1024*1024):.1f} MB ({train_path})",
        flush=True,
    )


if __name__ == "__main__":
    main()
