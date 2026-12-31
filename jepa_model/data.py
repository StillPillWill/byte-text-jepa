import os
import random
import sys
from pathlib import Path
from typing import Iterator, List

import torch
from torch.utils.data import DataLoader, IterableDataset


def _collect_stdlib_python_files(split: str = "all") -> List[bytes]:
    """Collect local Python stdlib .py files as an instant zero-network fallback dataset.

    split:
      - "all": all collected files (up to 600)
      - "train": first 80% of files (strictly disjoint from "eval")
      - "eval": last 20% of files (strictly held-out for local validation)
    """
    stdlib_dir = Path(os.__file__).resolve().parent
    docs: List[bytes] = []
    for py_file in sorted(stdlib_dir.rglob("*.py")):
        try:
            raw = py_file.read_bytes()
            if len(raw) >= 512:
                docs.append(raw)
        except OSError:
            continue
        if len(docs) >= 600:
            break
    if not docs:
        raise RuntimeError(f"No .py files found in stdlib directory: {stdlib_dir}")
    cut = max(1, int(0.8 * len(docs)))
    if split == "train":
        return docs[:cut]
    if split == "eval":
        return docs[cut:]
    return docs


class StreamingCodeByteDataset(IterableDataset):
    """Streams pure code documents as raw UTF-8 byte windows with randomized start offsets.

    Supported datasets:
      - "codeparrot": codeparrot/codeparrot-clean (ungated streaming Python code, default)
      - "stack-smol-xs": bigcode/the-stack-smol-xs (data/python, ungated)
      - "stdlib": local Python standard library source files (zero network, great for tests)
    """

    def __init__(
        self,
        dataset_name: str = "codeparrot",
        seq_len_bytes: int = 512,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.dataset_name = dataset_name
        self.seq_len_bytes = seq_len_bytes
        self.seed = seed
        self._stdlib_cache: List[bytes] = []

    def _iter_raw_docs(self, rng: random.Random) -> Iterator[bytes]:
        if self.dataset_name in ("stdlib", "stdlib-train", "stdlib-eval"):
            split = "all" if self.dataset_name == "stdlib" else self.dataset_name.split("-")[1]
            if not self._stdlib_cache:
                self._stdlib_cache = _collect_stdlib_python_files(split=split)
            while True:
                order = list(range(len(self._stdlib_cache)))
                rng.shuffle(order)
                for idx in order:
                    yield self._stdlib_cache[idx]
            return

        # HuggingFace streaming code datasets (ungated)
        from datasets import load_dataset

        epoch = 0
        while True:
            if self.dataset_name == "codeparrot":
                ds = load_dataset(
                    "codeparrot/codeparrot-clean",
                    split="train",
                    streaming=True,
                )
                text_key = "content"
            elif self.dataset_name == "stack-smol-xs":
                ds = load_dataset(
                    "bigcode/the-stack-smol-xs",
                    data_dir="data/python",
                    split="train",
                    streaming=True,
                )
                text_key = "content"
            else:
                raise ValueError(
                    f"Unknown dataset '{self.dataset_name}'. Choose from 'codeparrot', 'stack-smol-xs', 'stdlib'."
                )

            ds = ds.shuffle(seed=self.seed + epoch, buffer_size=1000)
            for sample in ds:
                text = sample.get(text_key, "")
                if not text:
                    continue
                raw = text.encode("utf-8", errors="ignore")
                if len(raw) >= self.seq_len_bytes + 32:
                    yield raw
            epoch += 1

    def __iter__(self) -> Iterator[torch.Tensor]:
        worker_info = torch.utils.data.get_worker_info()
        worker_seed = self.seed + (worker_info.id if worker_info is not None else 0) * 1009
        rng = random.Random(worker_seed)

        for raw in self._iter_raw_docs(rng):
            if len(raw) < self.seq_len_bytes:
                continue
            # Sample 1-4 random windows from longer files with randomized start offsets
            # (randomizing start offsets independently breaks any absolute-BOS clock cue)
            max_start = len(raw) - self.seq_len_bytes
            n_windows = min(4, max(1, len(raw) // (self.seq_len_bytes * 2)))
            for _ in range(n_windows):
                start = rng.randint(0, max_start)
                window = raw[start : start + self.seq_len_bytes]
                yield torch.tensor(list(window), dtype=torch.long)


def build_code_dataloader(
    dataset_name: str,
    seq_len_bytes: int,
    batch_size: int,
    seed: int = 42,
    num_workers: int = 0,
) -> DataLoader:
    ds = StreamingCodeByteDataset(
        dataset_name=dataset_name,
        seq_len_bytes=seq_len_bytes,
        seed=seed,
    )
    kwargs = dict(
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=True,
    )
    if num_workers > 0:
        kwargs["prefetch_factor"] = 4
        kwargs["persistent_workers"] = True
        kwargs["multiprocessing_context"] = "spawn"
    return DataLoader(ds, **kwargs)


def format_chunked_bytes(byte_ids: torch.Tensor, boundary_mask: torch.Tensor, max_bytes: int = 240) -> str:
    """Format a byte sequence with '|' markers at learned H-Net chunk boundaries for W&B inspection."""
    ids = byte_ids[:max_bytes].detach().cpu().tolist()
    bmask = boundary_mask[:max_bytes].detach().cpu().tolist()
    pieces: List[str] = []
    buf = bytearray()
    for byte_val, is_end in zip(ids, bmask):
        buf.append(int(byte_val))
        if is_end:
            s = buf.decode("utf-8", errors="replace").replace("\n", "\\n").replace("\r", "")
            pieces.append(s)
            buf.clear()
    if buf:
        pieces.append(buf.decode("utf-8", errors="replace").replace("\n", "\\n"))
    return " | ".join(pieces)
