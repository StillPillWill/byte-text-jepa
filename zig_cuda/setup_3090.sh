#!/usr/bin/env bash
set -euo pipefail

# =============================================================================
# Turnkey Instant-Start RTX 3090 (Ampere sm_86, 24 GB) Launch Script
#   - Pure Zig + CUDA ~192M Byte-Text-JEPA (122M) + Scaled 4-Scale NCM (70M)
#   - Streaming WikiText-103 download (starts training in <3s while streaming!)
#   - Online W&B + GPU telemetry logging (zero PyTorch)
#   - Frequent Google Drive checkpoints (every 500 steps) + automatic resume
#   - Hot-swappable live_config.kv (edit LR/loss/dataset mid-run, zero restart!)
# =============================================================================

cd "$(dirname "$0")"

DATASET="${JEPA_DATASET:-wikitext103}"
PRESET="${JEPA_PRESET:-190m}"
WANDB_PROJECT="${WANDB_PROJECT:-byte-text-jepa-3090}"
WANDB_NAME="${WANDB_NAME:-jepa-190m-${DATASET}-3090}"

echo "=== 1. Checking RTX 3090 GPU, CUDA, and Disk ==="
nvidia-smi --query-gpu=name,memory.total,compute_cap,driver_version --format=csv
nvcc --version | tail -n 2
df -h .

echo "=== 2. Installing Zig 0.13.0 (if missing) ==="
if ! command -v zig >/dev/null 2>&1; then
    curl -sSL https://ziglang.org/download/0.13.0/zig-linux-x86_64-0.13.0.tar.xz -o /tmp/zig.tar.xz
    tar -xf /tmp/zig.tar.xz -C /opt
    ln -sf /opt/zig-linux-x86_64-0.13.0/zig /usr/local/bin/zig
    rm -f /tmp/zig.tar.xz
fi
zig version

echo "=== 3. Installing zero-PyTorch helpers (datasets, requests, wandb) ==="
python3 -m pip install -q datasets requests wandb

echo "=== 4. Building jepa_train (ReleaseFast, sm_86, BF16 Tensor Cores) ==="
zig build -Doptimize=ReleaseFast -Dcuda_arch=sm_86

echo "=== 5. Checking Google Drive OAuth & W&B ==="
if [[ -n "${JEPA_DRIVE_FOLDER:-}" ]]; then
    python3 gdrive_backup.py --check || echo "[warn] Drive check failed — verify RL_DRIVE_* env vars"
else
    echo "[warn] Set RL_DRIVE_CLIENT_ID, RL_DRIVE_CLIENT_SECRET, RL_DRIVE_REFRESH_TOKEN, JEPA_DRIVE_FOLDER for Drive backup!"
fi

echo "=== 6. Starting Instant-Start Background Streaming Feeder (${DATASET}) ==="
nohup python3 stream_dataset.py --dataset "${DATASET}" --train-out train_stream.bin --val-out val_stream.bin --ready-mb 8 > stream_dataset.log 2>&1 &
echo "  Streaming PID=$! (tail -f stream_dataset.log)"

echo "=== 7. Starting Background Online W&B + GPU Telemetry Monitor ==="
nohup python3 wandb_tail.py --project "${WANDB_PROJECT}" --name "${WANDB_NAME}" > wandb_tail.log 2>&1 &
echo "  W&B Tail PID=$! (tail -f wandb_tail.log)"

echo "=== 8. Ready! Launching 50-step GPU Kernel Smoke Test ==="
./zig-out/bin/jepa_train --preset "${PRESET}" --stage bench --no-gdrive

echo ""
echo "================================================================================"
echo "  READY TO TRAIN IMMEDIATELY (WikiText-103 streaming in background!)"
echo "================================================================================"
echo "Launch full 192M run (auto-resumes from Drive/local, saves every 500 steps):"
echo "  tmux new -s jepa './zig-out/bin/jepa_train --preset ${PRESET} --stage all'"
echo ""
echo "Hot-swap LR, temperature, checkpoint interval, or dataset LIVE mid-run:"
echo "  nano live_config.kv"
echo ""
echo "Hot-swap dataset stream anytime (e.g. switch to FineWeb-Edu or CodeParrot):"
echo "  python3 stream_dataset.py --dataset fineweb_edu --train-out fineweb.bin --val-out fineweb_val.bin &"
echo "  # then set train_bin=fineweb.bin in live_config.kv!"
echo "================================================================================"
