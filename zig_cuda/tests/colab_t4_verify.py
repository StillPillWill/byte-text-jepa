#!/usr/bin/env python3
"""All-in-one Google Colab (T4 / L4 / A100) verification & JEPA proof-of-life runner.

Runs:
  1. GPU detection & auto sm_XX / fp32 selection (sm_75 + --fp32 on Colab T4)
  2. Zig 0.13.0 install (cached in /opt/zig-0.13.0)
  3. CUDA kernel + FD gradient test suite (tests/gpu/test_flow.cu: all 11 tests)
  4. Full Zig+CUDA build (jepa_train) + --branch-test
  5. Quick FineWeb-Edu stream (24 MB train + 4 MB val with 0xFF doc seps, cached)
  6. 1,000-step --preset small JEPA proof-of-life run + automated PASS/FAIL table
"""
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
ZIG_DIR = REPO_ROOT / "zig_cuda"
ZIG_BIN = Path("/opt/zig-0.13.0/zig")
DATA_DIR = Path("/content/t4_data")
RUN_DIR = Path("/content/t4_run")


def log(msg: str):
    dt = time.time() - T_START
    print(f"[{dt:6.1f}s] {msg}", flush=True)


T_START = time.time()


def run(cmd, cwd=None, env=None, check=True):
    log(f"$ {' '.join(cmd) if isinstance(cmd, list) else cmd}")
    proc = subprocess.Popen(
        cmd,
        cwd=cwd,
        env=env,
        shell=isinstance(cmd, str),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
    rc = proc.wait()
    if check and rc != 0:
        sys.exit(rc)
    return rc


def run_train_live(cmd, metrics_path: Path, cwd=None, env=None):
    """Run jepa_train streaming every output line immediately + printing a live status line on every eval."""
    print(f"\n$ {' '.join(cmd)}", flush=True)
    proc = subprocess.Popen(
        cmd,
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    seen_evals = 0
    for line in proc.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
        if "[CENTRED]" in line or "[ABL]" in line:
            # Also surface a compact live health banner once metrics.jsonl flushes the eval row.
            if metrics_path.is_file():
                ev_rows = []
                for ml in metrics_path.read_text().splitlines():
                    if '"val/jepa_loss"' in ml:
                        try:
                            ev_rows.append(json.loads(ml))
                        except Exception:
                            pass
                if len(ev_rows) > seen_evals:
                    seen_evals = len(ev_rows)
                    e = ev_rows[-1]
                    st = int(e.get("step", 0))
                    vj = float(e.get("valc/jepa_loss", e.get("val/jepa_loss", float("nan"))))
                    vs = float(e.get("valc/jepa_docswap", e.get("val/jepa_docswap", float("nan"))))
                    rk = float(e.get("collapse/eff_rank", float("nan")))
                    xc = float(e.get("collapse/xwin_cos", float("nan")))
                    sr = float(e.get("sens/ratio", float("nan")))
                    bpb = float(e.get("val/bpb", float("nan")))
                    fg = float(e.get("val/forecast_gain", float("nan")))
                    print(
                        f"  >>> [LIVE EVAL step {st}] vc_jepa={vj:.4f} swapGap={vs - vj:+.4f} "
                        f"rank={rk:.1f} xcos={xc:+.3f} sens={sr:.2f} bpb={bpb:.3f} fg={fg:+.3f}",
                        flush=True,
                    )
    rc = proc.wait()
    if rc != 0:
        sys.exit(rc)


def detect_gpu():
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,compute_cap,memory.total", "--format=csv,noheader"],
        text=True,
    ).strip().splitlines()[0]
    name, cc, mem = [x.strip() for x in out.split(",")]
    major, minor = [int(x) for x in cc.split(".")]
    arch = f"sm_{major}{minor}"
    use_bf16 = major >= 8
    print(f"[GPU] {name} | compute={cc} ({arch}) | VRAM={mem} | bf16={use_bf16}", flush=True)
    return name, arch, use_bf16


def ensure_zig():
    if ZIG_BIN.is_file():
        print(f"[ZIG] Using cached {ZIG_BIN}", flush=True)
        return str(ZIG_BIN)
    url = "https://ziglang.org/download/0.13.0/zig-linux-x86_64-0.13.0.tar.xz"
    run(f"curl -fsSL {url} -o /tmp/zig.tar.xz && mkdir -p /opt && tar -xf /tmp/zig.tar.xz -C /opt && mv /opt/zig-linux-x86_64-0.13.0 /opt/zig-0.13.0 && rm -f /tmp/zig.tar.xz")
    return str(ZIG_BIN)


def ensure_data():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    tr = DATA_DIR / "fw_train.bin"
    va = DATA_DIR / "fw_val.bin"
    if tr.is_file() and tr.stat().st_size >= 32 * 1024 * 1024 and va.is_file() and va.stat().st_size >= 256 * 1024:
        print(f"[DATA] Reusing cached {tr} ({tr.stat().st_size/1e6:.1f} MB) & {va} ({va.stat().st_size/1e6:.2f} MB)", flush=True)
        return tr, va
    try:
        import datasets  # noqa: F401
    except ImportError:
        run([sys.executable, "-m", "pip", "install", "-q", "datasets"])
    run([
        sys.executable, str(ZIG_DIR / "stream_dataset.py"),
        "--dataset", "fineweb_edu",
        "--train-out", str(tr),
        "--val-out", str(va),
        "--max-mb", "40",
        "--val-mb", "4",
        "--ready-mb", "8",
    ])
    return tr, va


def print_summary(metrics_path: Path):
    if not metrics_path.is_file():
        print("[SUMMARY] No metrics.jsonl produced!")
        return
    evals = []
    trains = []
    for line in metrics_path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            d = json.loads(line)
        except Exception:
            continue
        if "val/jepa_loss" in d:
            evals.append(d)
        elif "loss/jepa" in d:
            trains.append(d)

    print("\n" + "=" * 108)
    print("  JEPA PROOF-OF-LIFE SUMMARY (val evals)")
    print("=" * 108)
    hdr = f"{'step':>5} | {'vc_jepa':>7} {'vc_copy':>7} {'vc_swap':>7} {'swapGap':>8} | {'rank':>5} {'xcos':>6} {'std':>5} {'sens':>5} | {'bpb':>5} {'fg':>6} {'abl_yh':>6} {'abl_yt':>6} {'abl_00':>6}"
    print(hdr)
    print("-" * len(hdr))
    for e in evals:
        st = int(e.get("step", 0))
        vj = float(e.get("valc/jepa_loss", e.get("val/jepa_loss", float("nan"))))
        vc = float(e.get("valc/copy_loss", e.get("val/copy_loss", float("nan"))))
        vs = float(e.get("valc/jepa_docswap", e.get("val/jepa_docswap", float("nan"))))
        gap = vs - vj
        rk = float(e.get("collapse/eff_rank", float("nan")))
        xc = float(e.get("collapse/xwin_cos", float("nan")))
        sd = float(e.get("collapse/tgt_std_mean", float("nan")))
        sr = float(e.get("sens/ratio", float("nan")))
        bpb = float(e.get("val/bpb", float("nan")))
        fg = float(e.get("val/forecast_gain", float("nan")))
        ayh = float(e.get("abl/s_yhat", float("nan")))
        ayt = float(e.get("abl/s_ytrue", float("nan")))
        a00 = float(e.get("abl/zero_zero", float("nan")))
        print(f"{st:5d} | {vj:7.4f} {vc:7.4f} {vs:7.4f} {gap:+8.4f} | {rk:5.1f} {xc:+6.3f} {sd:5.3f} {sr:5.2f} | {bpb:5.3f} {fg:+6.3f} {ayh:6.3f} {ayt:6.3f} {a00:6.3f}")

    if evals:
        first, last = evals[0], evals[-1]
        vj0 = float(first.get("valc/jepa_loss", first.get("val/jepa_loss", 1.0)))
        vj1 = float(last.get("valc/jepa_loss", last.get("val/jepa_loss", 1.0)))
        vs1 = float(last.get("valc/jepa_docswap", last.get("val/jepa_docswap", 1.0)))
        gap1 = vs1 - vj1
        xc1 = float(last.get("collapse/xwin_cos", 1.0))
        sr1 = float(last.get("sens/ratio", 0.0))
        rk1 = float(last.get("collapse/eff_rank", 0.0))
        print("-" * len(hdr))
        checks = [
            ("JEPA loss drops below 0.70 (breaks old 0.86 wall!)", vj1 < 0.70, f"{vj0:.4f} -> {vj1:.4f}"),
            ("Document discrimination (swapGap > +0.15)", gap1 > 0.15, f"{gap1:+.4f}"),
            ("No shared-vector collapse (|xwin_cos| < 0.35)", abs(xc1) < 0.35, f"{xc1:+.3f}"),
            ("Healthy rank (eff_rank > 25)", rk1 > 25.0, f"{rk1:.1f}"),
            ("Responds to new text (sens/ratio > 0.25)", sr1 > 0.25, f"{sr1:.2f}"),
        ]
        all_ok = True
        for label, ok, val in checks:
            all_ok = all_ok and ok
            print(f"  [{'PASS' if ok else 'FAIL'}] {label}: {val}")
        print("=" * 108)
        print(f"  OVERALL JEPA VERDICT: {'LEARNING CLEANLY (READY TO SCALE!)' if all_ok else 'NEEDS INSPECTION — PASTE TABLE BACK TO AGENT'}")
        print("=" * 108)


def main():
    t0 = time.time()
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = "/usr/local/cuda/lib64:" + env.get("LD_LIBRARY_PATH", "")
    env["PATH"] = "/usr/local/cuda/bin:/opt/zig-0.13.0:" + env.get("PATH", "")

    _, arch, use_bf16 = detect_gpu()
    zig = ensure_zig()

    # 1. Watchdog selftest
    print("\n=== [1/5] Watchdog selftest ===", flush=True)
    run([sys.executable, str(ZIG_DIR / "watchdog.py"), "--selftest"], env=env)

    # 2. CUDA kernel + FD gradient unit tests (11 tests including Cautious NorMuon & Doc-Queue VICReg)
    print(f"\n=== [2/5] CUDA kernel + FD unit tests ({arch}) ===", flush=True)
    test_bin = "/tmp/test_flow"
    run([
        "nvcc", "-O2", f"-arch={arch}", "-allow-unsupported-compiler",
        "-I", str(ZIG_DIR / "kernels"),
        str(ZIG_DIR / "tests/gpu/test_flow.cu"),
        str(ZIG_DIR / "kernels/sweep_ops.cu"),
        str(ZIG_DIR / "kernels/jepa_ops.cu"),
        str(ZIG_DIR / "kernels/elementwise.cu"),
        str(ZIG_DIR / "kernels/deltanet.cu"),
        str(ZIG_DIR / "kernels/hnet_router.cu"),
        "-lcublas", "-o", test_bin,
    ], env=env)
    run([test_bin], env=env)

    # 3. Build jepa_train & run --branch-test
    log(f"=== [3/5] Build jepa_train ({arch}) + --branch-test (compiling 7 CUDA kernels, ~60-90s on 2-core Colab CPU) ===")
    run([zig, "build", "--summary", "all", "-Doptimize=ReleaseFast", f"-Dcuda_arch={arch}"], cwd=str(ZIG_DIR), env=env)
    exe = str(ZIG_DIR / "zig-out/bin/jepa_train")
    bt_cmd = [exe, "--preset", "small", "--branch-test", "--no-gdrive"]
    if not use_bf16:
        bt_cmd.append("--fp32")
    run(bt_cmd, cwd=str(ZIG_DIR), env=env)

    # 4. Prepare FineWeb-Edu stream
    print("\n=== [4/5] FineWeb-Edu stream (24 MB train + 4 MB val) ===", flush=True)
    tr_bin, va_bin = ensure_data()

    # 5. 1,500-step --preset small JEPA proof-of-life run
    steps = int(os.environ.get("JEPA_TEST_STEPS", "1500"))
    print(f"\n=== [5/5] {steps}-step --preset small JEPA proof-of-life run ===", flush=True)
    if RUN_DIR.exists():
        shutil.rmtree(RUN_DIR)
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    live_kv = RUN_DIR / "live_config.kv"
    live_kv.write_text(
        "eval_interval=100\n"
        "log_interval=10\n"
        "ckpt_interval=999999\n"
    )
    metrics = RUN_DIR / "metrics.jsonl"
    cmd = [
        exe,
        "--preset", "small",
        "--train-bin", str(tr_bin),
        "--val-bin", str(va_bin),
        "--live-cfg", str(live_kv),
        "--metrics", str(metrics),
        "--ckpt-dir", str(RUN_DIR / "ckpts"),
        "--steps", str(steps),
        "--no-gdrive",
        "--no-auto-resume",
    ]
    if not use_bf16:
        cmd.append("--fp32")
    run_train_live(cmd, metrics, cwd=str(ZIG_DIR), env=env)

    print_summary(metrics)
    print(f"\n[DONE] Total elapsed: {(time.time() - t0)/60.0:.1f} min", flush=True)


if __name__ == "__main__":
    main()
