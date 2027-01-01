#!/usr/bin/env bash
# One-shot test + benchmark suite for a rented GPU box. Needs no dataset, no Drive, no W&B.
#   cd zig_cuda && bash tests/gpu/run_3090_suite.sh
# Everything goes to zig_cuda/suite_results/ (summary.txt is the part to read; copy the folder back).
# Expected wall time on a 3090: ~15 min (most of it is compiling).
set -uo pipefail
cd "$(dirname "$0")/../.."
PRESET="${JEPA_PRESET:-190m}"
OUT=suite_results
mkdir -p "$OUT"
exec > >(tee "$OUT/summary.txt") 2>&1
section() { echo; echo "=== $1 ($(date +%T)) ==="; }
declare -A RESULT
record() { RESULT["$1"]="$2"; echo ">>> $1: $2"; }

section "1. Machine"
nvidia-smi --query-gpu=name,memory.total,memory.used,compute_cap,driver_version,clocks.max.sm,power.limit --format=csv
nvcc --version | tail -n 2
nproc; free -g | head -2; df -h . | tail -1

section "2. Build kernel tests (sm_86)"
F="-O3 --use_fast_math -Wno-deprecated-gpu-targets -I kernels -arch=sm_86"
nvcc $F tests/gpu/test_sweep.cu -o "$OUT/test_sweep" && record build_test_sweep ok || record build_test_sweep FAIL
nvcc $F tests/gpu/test_attn_gemm.cu kernels/attn_gemm.cu kernels/qsa_attn.cu -o "$OUT/test_attn_gemm" -lcublas \
    && record build_test_attn ok || record build_test_attn FAIL
nvcc $F tests/gpu/bench_kernels.cu kernels/deltanet.cu kernels/jepa_ops.cu kernels/elementwise.cu -o "$OUT/bench_kernels" -lcublas \
    && record build_bench ok || record build_bench FAIL

section "3. Kernel correctness + kernel benchmarks"
"$OUT/test_sweep" && record test_sweep PASS || record test_sweep FAIL
"$OUT/test_attn_gemm" && record test_attn_gemm PASS || record test_attn_gemm FAIL
"$OUT/bench_kernels" && record bench_kernels PASS || record bench_kernels FAIL
python3 -I watchdog.py --selftest > "$OUT/watchdog_selftest.txt" 2>&1 && record watchdog_selftest PASS || record watchdog_selftest FAIL

section "4. Build trainer"
if ! command -v zig >/dev/null 2>&1; then
    Z_URL=https://ziglang.org/download/0.13.0/zig-linux-x86_64-0.13.0.tar.xz
    if command -v curl >/dev/null 2>&1; then curl -sSL "$Z_URL" -o /tmp/zig.tar.xz; else wget -q "$Z_URL" -O /tmp/zig.tar.xz; fi
    tar -xf /tmp/zig.tar.xz -C /opt && ln -sf /opt/zig-linux-x86_64-0.13.0/zig /usr/local/bin/zig
fi
zig version
zig build -Doptimize=ReleaseFast -Dcuda_arch=sm_86 && record build_trainer ok || record build_trainer FAIL

# 20-step bench runs on random bytes (no dataset), no checkpoint writes. Metric steps (1, 10, 20) print a [perf]
# line with GPU ms per phase. Step 10 and 20 are the representative ones (step 1 includes warm-up).
run_bench() {  # $1 = tag, rest = extra flags
    local tag="$1"; shift
    timeout 1200 ./zig-out/bin/jepa_train --preset "$PRESET" --stage bench --no-gdrive --no-pull-gdrive --no-auto-resume \
        --train-bin /nonexistent_train.bin --val-bin /nonexistent_val.bin --ckpt-dir "$OUT/ckpt_$tag" \
        --metrics "$OUT/metrics_$tag.jsonl" "$@" > "$OUT/train_$tag.log" 2>&1
    local rc=$?
    grep -E "^\[perf\]|ms/st|panic|error|OOM" "$OUT/train_$tag.log" | tail -n 8
    [ $rc -eq 0 ] && record "train_$tag" "ok" || record "train_$tag" "FAIL (exit $rc, see train_$tag.log)"
}
if [ "${RESULT[build_trainer]}" = ok ]; then
    section "5a. Trainer, GEMM attention (new default)"
    run_bench gemm
    section "5b. Trainer, reference attention (--attn-ref)"
    run_bench ref --attn-ref
    section "5c. Correctness of the full step: loss curves of 5a vs 5b should match closely"
    python3 - "$OUT/metrics_gemm.jsonl" "$OUT/metrics_ref.jsonl" <<'EOF'
import json, sys
def load(p):
    try: return {r["step"]: r for r in map(json.loads, open(p))}
    except Exception as e: print("  cannot read", p, e); return {}
a, b = load(sys.argv[1]), load(sys.argv[2])
for s in sorted(set(a) & set(b)):
    print(f"  step {s:3d}  loss/jepa gemm {a[s]['loss/jepa']:.5f} ref {b[s]['loss/jepa']:.5f} | "
          f"dec/bpb_train {a[s]['dec/bpb_train']:.4f} {b[s]['dec/bpb_train']:.4f} | "
          f"gpu ms total {a[s].get('perf/gpu_ms_total', 0):.0f} vs {b[s].get('perf/gpu_ms_total', 0):.0f} | "
          f"VRAM {a[s]['sys/vram_used_gb']:.1f} vs {b[s]['sys/vram_used_gb']:.1f} GB")
EOF

    section "6. Per-kernel profile (nsys, 3 steps)"
    if command -v nsys >/dev/null 2>&1; then
        timeout 900 nsys profile -o "$OUT/prof" --force-overwrite true --trace cuda \
            ./zig-out/bin/jepa_train --preset "$PRESET" --stage bench --steps 3 --no-gdrive --no-pull-gdrive --no-auto-resume \
            --train-bin /nonexistent_train.bin --val-bin /nonexistent_val.bin --ckpt-dir "$OUT/ckpt_prof" \
            --metrics "$OUT/metrics_prof.jsonl" > "$OUT/train_prof.log" 2>&1
        (nsys stats --report cuda_gpu_kern_sum --format csv --output "$OUT/kern" "$OUT/prof.nsys-rep" >/dev/null 2>&1 \
            || nsys stats --report gpukernsum --format csv --output "$OUT/kern" "$OUT/prof.nsys-rep" >/dev/null 2>&1) \
            && record nsys ok || record nsys "FAIL (profile kept in $OUT/prof.nsys-rep)"
        f=$(ls "$OUT"/kern*.csv 2>/dev/null | head -1)
        [ -n "$f" ] && { echo "  top 30 kernels by total GPU time:"; head -n 31 "$f" | cut -c1-220; }
    else
        record nsys "skipped (nsys not installed; the [perf] lines above still give the phase split)"
    fi
fi

section "Summary"
for k in build_test_sweep build_test_attn build_bench test_sweep test_attn_gemm bench_kernels watchdog_selftest build_trainer train_gemm train_ref nsys; do
    printf "  %-20s %s\n" "$k" "${RESULT[$k]:-not run}"
done
echo "Copy back: zig_cuda/$OUT/ (summary.txt, train_*.log, metrics_*.jsonl, kern*.csv)"
