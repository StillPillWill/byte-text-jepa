"""Export HuggingFace codeparrot/codeparrot-clean into a flat raw UTF-8 .bin file for Zig mmap."""
import argparse
from datasets import load_dataset


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=str, default="codeparrot.bin")
    p.add_argument("--max-mb", type=int, default=512, help="Max megabytes of raw UTF-8 Python code to write")
    args = p.parse_args()

    max_bytes = args.max_mb * 1024 * 1024
    written = 0
    ds = load_dataset("codeparrot/codeparrot-clean", split="train", streaming=True)
    with open(args.out, "wb") as f:
        for sample in ds:
            text = sample.get("content", "")
            if not text:
                continue
            raw = (text + "\n\n").encode("utf-8", errors="ignore")
            f.write(raw)
            written += len(raw)
            if written >= max_bytes:
                break
    print(f"Wrote {written / (1024*1024):.1f} MB to {args.out}")


if __name__ == "__main__":
    main()
