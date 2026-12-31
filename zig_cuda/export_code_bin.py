"""Export HuggingFace codeparrot/codeparrot-clean into leak-free train + held-out val raw UTF-8 .bin files.

Usage (RTX 3090 190M full run):
    python3 export_code_bin.py --train-out codeparrot_train.bin --val-out codeparrot_val.bin --train-mb 4096 --val-mb 64
"""
import argparse
import hashlib
import time

from datasets import load_dataset


def main() -> None:
    p = argparse.ArgumentParser(description="Export leak-free train/val flat UTF-8 byte datasets for Zig mmap")
    p.add_argument("--train-out", type=str, default="codeparrot_train.bin")
    p.add_argument("--val-out", type=str, default="codeparrot_val.bin")
    p.add_argument("--train-mb", type=int, default=4096, help="Train file size in MB (default 4096 MB = 4 GB)")
    p.add_argument("--val-mb", type=int, default=64, help="Held-out val file size in MB (default 64 MB)")
    p.add_argument("--val-mod", type=int, default=50, help="1-in-N documents routed deterministically to val")
    p.add_argument("--min-doc-bytes", type=int, default=512, help="Skip tiny/empty snippets")
    args = p.parse_args()

    max_train = args.train_mb * 1024 * 1024
    max_val = args.val_mb * 1024 * 1024
    train_written = 0
    val_written = 0
    docs_seen = 0
    t0 = time.perf_counter()

    ds = load_dataset("codeparrot/codeparrot-clean", split="train", streaming=True)
    with open(args.train_out, "wb") as f_tr, open(args.val_out, "wb") as f_va:
        for sample in ds:
            text = sample.get("content", "")
            if not text:
                continue
            raw = (text + "\n\n").encode("utf-8", errors="ignore")
            if len(raw) < args.min_doc_bytes:
                continue
            docs_seen += 1

            # Deterministic document-level hash split (zero byte leakage between train & val!)
            h = int.from_bytes(hashlib.blake2b(raw[:256], digest_size=4).digest(), "little")
            is_val = (h % args.val_mod) == 0

            if is_val:
                if val_written < max_val:
                    f_va.write(raw)
                    val_written += len(raw)
            else:
                if train_written < max_train:
                    f_tr.write(raw)
                    train_written += len(raw)

            if docs_seen % 25000 == 0:
                dt = time.perf_counter() - t0
                print(
                    f"[export] docs={docs_seen:,} | train={train_written / 1e6:.1f}/{max_train / 1e6:.0f} MB "
                    f"| val={val_written / 1e6:.1f}/{max_val / 1e6:.0f} MB | {(train_written + val_written) / (1e6 * max(dt, 1e-3)):.1f} MB/s",
                    flush=True,
                )

            if train_written >= max_train and val_written >= max_val:
                break

    dt = time.perf_counter() - t0
    print(
        f"[export] Done in {dt:.1f}s | train={train_written / (1024*1024):.1f} MB ({args.train_out}) "
        f"| val={val_written / (1024*1024):.1f} MB ({args.val_out})",
        flush=True,
    )


if __name__ == "__main__":
    main()
