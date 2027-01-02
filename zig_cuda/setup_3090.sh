#!/usr/bin/env bash
set -euo pipefail

# =============================================================================
# Turnkey Instant-Start RTX 3090 (Ampere sm_86, 24 GB) Launch Script (v18.2)
#   - Pure Zig + CUDA ~69.2M Byte-Text-JEPA (50.3M All-QSA JEPA + 18.9M 2+4L All-QSA StateDecoder)
#   - Streaming FineWeb-Edu (HuggingFaceFW/fineweb-edu sample-10BT, starts training in <5s!)
#   - Online W&B + GPU telemetry logging (zero PyTorch)
#   - Automatic checkpoints every 500 steps + optional Google Drive backup
#   - Hot-swappable live_config.kv (widen n_max 32->64->128->256 or tune LR mid-run, zero restart!)
# =============================================================================

cd "$(dirname "$0")"

DATASET="${JEPA_DATASET:-fineweb_edu}"
PRESET="${JEPA_PRESET:-70m}"
STEPS="${JEPA_STEPS:-40000}"
BS="${JEPA_BS:-32}"
GRAD_ACCUM="${JEPA_GRAD_ACCUM:-4}"
WANDB_PROJECT="${WANDB_PROJECT:-byte-text-jepa-3090}"
WANDB_NAME="${WANDB_NAME:-jepa-${PRESET}-${DATASET}-3090}"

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

echo "=== 4. Running CUDA Kernel Unit Tests (15 tests, sm_86) + Watchdog Selftest ==="
python3 watchdog.py --selftest
nvcc -O2 -arch=sm_86 -allow-unsupported-compiler -I kernels \
    tests/gpu/test_flow.cu kernels/sweep_ops.cu kernels/jepa_ops.cu \
    kernels/elementwise.cu kernels/deltanet.cu kernels/hnet_router.cu \
    -lcublas -o /tmp/test_flow_sm86
/tmp/test_flow_sm86

echo "=== 5. Building jepa_train (ReleaseFast, sm_86, BF16 Tensor Cores) ==="
zig build -Doptimize=ReleaseFast -Dcuda_arch=sm_86
./zig-out/bin/jepa_train --preset "${PRESET}" --branch-test --no-gdrive

echo "=== 6. Checking Google Drive OAuth & W&B ==="
if [[ -n "${JEPA_DRIVE_FOLDER:-}" ]]; then
    python3 gdrive_backup.py --check || echo "[warn] Drive check failed — verify RL_DRIVE_* env vars"
else
    echo "[info] Optional Drive backup disabled (set RL_DRIVE_* + JEPA_DRIVE_FOLDER to enable)."
fi

echo "=== 7. Starting Instant-Start Background Streaming Feeder (${DATASET}) ==="
nohup python3 stream_dataset.py --dataset "${DATASET}" --train-out train_stream.bin --val-out val_stream.bin --ready-mb 8 > stream_dataset.log 2>&1 &
echo "  Streaming PID=$! (tail -f stream_dataset.log)"

echo "=== 8. Starting Background Online W&B + GPU Telemetry Monitor ==="
nohup python3 wandb_tail.py --project "${WANDB_PROJECT}" --name "${WANDB_NAME}" > wandb_tail.log 2>&1 &
echo "  W&B Tail PID=$! (tail -f wandb_tail.log)"

echo ""
echo "================================================================================"
echo "  READY TO TRAIN ${PRESET} ON RTX 3090 (${DATASET} streaming in background!)"
echo "================================================================================"
echo "Launching detached tmux session 'jepa'..."
GDRIVE_FLAG=""
if [[ -z "${JEPA_DRIVE_FOLDER:-}" ]]; then
    GDRIVE_FLAG="--no-gdrive"
fi
CMD="./zig-out/bin/jepa_train --preset ${PRESET} --train-bin train_stream.bin --val-bin val_stream.bin --steps ${STEPS} --bs ${BS} --grad-accum ${GRAD_ACCUM} ${GDRIVE_FLAG} 2>&1 | tee -a train_3090.log"
if command -v tmux >/dev/null 2>&1; then
    tmux kill-session -t jepa 2>/dev/null || true
    tmux new-session -d -s jepa "${CMD}"
    echo "  Started in tmux session 'jepa'! Attach with: tmux attach -t jepa"
else
    nohup bash -c "${CMD}" > /dev/null 2>&1 &
    echo "  Started in background PID=$! Tail with: tail -f train_3090.log"
fi
echo ""
echo "Hot-swap n_max (32 -> 64 -> 128 -> 256), LR, or ckpt interval LIVE mid-run:"
echo "  nano live_config.kv"
echo "================================================================================"
