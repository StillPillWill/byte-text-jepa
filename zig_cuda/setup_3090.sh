#!/usr/bin/env bash
set -euo pipefail

# One-command RTX 3090 (Ampere sm_86) setup & build script for Zig + CUDA Byte-Text-JEPA
echo "=== Checking GPU & CUDA ==="
nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv
nvcc --version

# Install Zig 0.13.0 if not already on PATH
if ! command -v zig >/dev/null 2>&1; then
    echo "=== Installing Zig 0.13.0 (linux-x86_64) ==="
    curl -sSL https://ziglang.org/download/0.13.0/zig-linux-x86_64-0.13.0.tar.xz -o /tmp/zig.tar.xz
    tar -xf /tmp/zig.tar.xz -C /opt
    ln -sf /opt/zig-linux-x86_64-0.13.0/zig /usr/local/bin/zig
fi
zig version

echo "=== Building jepa_train for RTX 3090 (sm_86) ==="
cd "$(dirname "$0")"
zig build -Doptimize=ReleaseFast -Dcuda_arch=sm_86

echo "=== Built ./zig-out/bin/jepa_train ==="
echo "To export 512 MB of Python code for zero-copy mmap:"
echo "  python3 export_code_bin.py --out codeparrot.bin --max-mb 512"
echo "Then run:"
echo "  ./zig-out/bin/jepa_train"
