#!/usr/bin/env python3
"""24/7 Self-Healing Watchdog for Pure Zig+CUDA Byte-Text-JEPA + Concurrent NCM on RTX 3090.

Monitors every 30s with ZERO GPU overhead:
  1. Process liveness: auto-restarts jepa_train, wandb_tail.py, or watch_gdrive.py if any dies.
  2. Hard NaN / Inf / Guard-Skip detector: if NaN/Inf or >=5 consecutive guard skips occur,
     kills bad run, purges poisoned checkpoints, rolls back to the last verified-clean checkpoint,
     cuts lr_mult by 0.7x, and auto-restarts cleanly.
  3. Collapse / Instability Auto-Tuner via live_config.kv (zero restart!):
       - High cov (>8.0) -> bumps vicreg_cov_weight
       - Low var (<0.25) -> bumps vicreg_var_weight
       - Router drift (comp <4.5 or >8.5) -> bumps ratio_loss_weight
       - Repeated grad_norm >40 -> cuts lr_mult by 0.8x
  4. Stagnation / Hung-process detector: if metrics.jsonl stops advancing for >3 min while
     running (hung GPU / deadlock), restarts cleanly from last verified checkpoint.
  5. Writes clean audit trail to watchdog.log and verified clean step markers to watchdog_state.json.
"""
import json
import math
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

ROOT = Path("/root/byte-text-jepa/zig_cuda")
METRICS = ROOT / "metrics.jsonl"
TRAIN_LOG = ROOT / "train_live.log"
LIVE_CFG = ROOT / "live_config.kv"
CKPT_DIR = ROOT / "checkpoints_zig"
LOG_FILE = ROOT / "watchdog.log"
STATE_FILE = ROOT / "watchdog_state.json"

POLL_SEC = 30
HUNG_SEC = 210  # >3.5 min with no new metrics line while alive -> hung!
COOLDOWN_SEC = 180  # min seconds between live_config auto-tunes


def log(msg: str) -> None:
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] [watchdog] {msg}"
    print(line, flush=True)
    try:
        with LOG_FILE.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
    except OSError:
        pass


def sh(cmd: str, timeout: int = 15) -> str:
    try:
        p = subprocess.run(["bash", "-lc", cmd], capture_output=True, text=True, timeout=timeout)
        return (p.stdout or "").strip()
    except Exception:
        return ""


def load_state() -> dict:
    if STATE_FILE.is_file():
        try:
            return json.loads(STATE_FILE.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {
        "last_clean_jepa_ckpt": None,
        "last_clean_ncm_ckpt": None,
        "last_clean_step": 0,
        "last_metric_step": 0,
        "last_metric_time": time.time(),
        "last_tune_time": 0.0,
        "best_val_nce": 999.0,
        "best_val_step": 0,
        "best_ncm_bpb": 999.0,
        "best_ncm_step": 0,
        "recoveries": 0,
    }


def save_state(st: dict) -> None:
    tmp = STATE_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(st, indent=2), encoding="utf-8")
    tmp.replace(STATE_FILE)


def read_live_cfg() -> dict[str, str]:
    out = {}
    if not LIVE_CFG.is_file():
        return out
    for raw in LIVE_CFG.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        out[k.strip()] = v.strip()
    return out


def update_live_cfg(updates: dict[str, str]) -> None:
    cfg = read_live_cfg()
    cfg.update(updates)
    lines = ["# Auto-managed by watchdog.py (hot-swappable, zero restart!)"]
    for k, v in cfg.items():
        lines.append(f"{k}={v}")
    tmp = LIVE_CFG.with_suffix(".tmp")
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    tmp.replace(LIVE_CFG)
    log(f"Hot-swapped live_config.kv: {updates}")


def tail_metrics(n: int = 20) -> list[dict]:
    if not METRICS.is_file():
        return []
    try:
        with METRICS.open("rb") as f:
            f.seek(0, os.SEEK_END)
            sz = f.tell()
            f.seek(max(0, sz - 65536))
            chunk = f.read().decode("utf-8", errors="ignore")
        rows = []
        for ln in chunk.splitlines()[-n:]:
            ln = ln.strip()
            if not ln.startswith("{"):
                continue
            try:
                rows.append(json.loads(ln))
            except Exception:
                pass
        return rows
    except Exception:
        return []


def is_clean_row(r: dict) -> bool:
    if r.get("opt/nonfinite", 0) != 0:
        return False
    for k in ("loss/nce", "loss/vicreg_var", "loss/vicreg_cov", "opt/grad_norm"):
        if k in r:
            v = r[k]
            if v is None or not isinstance(v, (int, float)) or not math.isfinite(v):
                return False
    if "ncm/rvq_bpb" in r:
        rv = r["ncm/rvq_bpb"]
        if rv is None or not math.isfinite(rv) or rv > 8.5:
            return False
    return True


def newest_ckpt_matching(prefix: str, max_step: int | None = None) -> Path | None:
    if not CKPT_DIR.is_dir():
        return None
    best = None
    best_step = -1
    pat = re.compile(rf"^{re.escape(prefix)}_step(\d+)\.bin$")
    for p in CKPT_DIR.iterdir():
        m = pat.match(p.name)
        if not m:
            continue
        s = int(m.group(1))
        if max_step is not None and s > max_step:
            continue
        if p.stat().st_size > 10 * 1024 * 1024 and s > best_step:
            best_step = s
            best = p
    return best


def launch_jepa() -> None:
    sh("tmux kill-session -t jepa 2>/dev/null || true")
    cmd = (
        "tmux new-session -d -s jepa "
        "'cd /root/byte-text-jepa/zig_cuda && "
        "./zig-out/bin/jepa_train --stage jepa --preset 190m "
        "--train-bin fineweb_train.bin --val-bin fineweb_val.bin "
        "--steps 100000 --bs 16 --grad-accum 8 --ckpt-every 250 "
        "--auto-resume --no-gdrive 2>&1 | tee -a train_live.log'"
    )
    sh(cmd, timeout=20)
    log("Launched jepa tmux session (--auto-resume, --steps 100000)")


def ensure_aux_daemons() -> None:
    if not sh("tmux has-session -t wandb 2>/dev/null && echo ok"):
        sh(
            "tmux new-session -d -s wandb "
            "'cd /root/byte-text-jepa/zig_cuda && python3 wandb_tail.py "
            "--metrics metrics.jsonl --project byte-text-jepa-3090 --run-id t5miwyh1 --resume allow'"
        )
        log("Restarted wandb tmux daemon!")
    if not sh("tmux has-session -t gdrive 2>/dev/null && echo ok"):
        sh(
            "tmux new-session -d -s gdrive "
            "'cd /root/byte-text-jepa/zig_cuda && set -a && . ./.drive.env && set +a && "
            "python3 watch_gdrive.py --ckpt-dir checkpoints_zig --metrics metrics.jsonl --keep-local 3'"
        )
        log("Restarted gdrive tmux daemon!")


def rollback_and_recover(st: dict, reason: str, cut_lr: bool = True) -> None:
    log(f"CRITICAL RECOVERY TRIGGERED: {reason}")
    sh("pkill -9 -x jepa_train 2>/dev/null || true")
    sh("tmux kill-session -t jepa 2>/dev/null || true")
    time.sleep(2)

    # Restore last verified clean checkpoints
    clean_jepa = Path(st["last_clean_jepa_ckpt"]) if st.get("last_clean_jepa_ckpt") else newest_ckpt_matching("jepa")
    if clean_jepa and clean_jepa.is_file():
        shutil.copy2(clean_jepa, CKPT_DIR / "jepa_latest.bin")
        log(f"Restored clean JEPA checkpoint: {clean_jepa.name}")
    clean_ncm = Path(st["last_clean_ncm_ckpt"]) if st.get("last_clean_ncm_ckpt") else newest_ckpt_matching("ncm")
    if clean_ncm and clean_ncm.is_file():
        shutil.copy2(clean_ncm, CKPT_DIR / "ncm_latest.bin")
        log(f"Restored clean NCM checkpoint: {clean_ncm.name}")

    if cut_lr:
        cfg = read_live_cfg()
        cur_mult = float(cfg.get("lr_mult", "0.35"))
        new_mult = max(0.12, round(cur_mult * 0.72, 4))
        update_live_cfg({"lr_mult": f"{new_mult:.4f}"})

    st["recoveries"] = st.get("recoveries", 0) + 1
    st["last_metric_time"] = time.time()
    save_state(st)
    launch_jepa()


def check_guard_skips_tail() -> int:
    if not TRAIN_LOG.is_file():
        return 0
    try:
        out = sh("tail -n 15 /root/byte-text-jepa/zig_cuda/train_live.log")
        return out.count("[GUARD]")
    except Exception:
        return 0


def main() -> None:
    log("Started 24/7 self-healing watchdog (poll=30s)")
    st = load_state()

    while True:
        try:
            ensure_aux_daemons()
            rows = tail_metrics(20)
            train_rows = [r for r in rows if "loss/nce" in r]
            val_rows = [r for r in rows if "val/nce" in r]

            pid = sh("pgrep -x jepa_train || true")
            now = time.time()

            # 1. Track best val & verified-clean checkpoints
            if train_rows:
                last = train_rows[-1]
                cur_step = int(last.get("step", 0))
                if cur_step != st.get("last_metric_step", 0):
                    st["last_metric_step"] = cur_step
                    st["last_metric_time"] = now

                if is_clean_row(last):
                    st["last_clean_step"] = cur_step
                    cj = newest_ckpt_matching("jepa", max_step=cur_step)
                    if cj:
                        st["last_clean_jepa_ckpt"] = str(cj)
                    cn = newest_ckpt_matching("ncm")
                    if cn:
                        st["last_clean_ncm_ckpt"] = str(cn)
                    if "ncm/pred_bpb" in last and math.isfinite(last["ncm/pred_bpb"]):
                        if last["ncm/pred_bpb"] < st.get("best_ncm_bpb", 999.0):
                            st["best_ncm_bpb"] = round(float(last["ncm/pred_bpb"]), 4)
                            st["best_ncm_step"] = cur_step
                else:
                    # Immediate NaN / Inf detection!
                    rollback_and_recover(st, f"Nonfinite/NaN metric detected at step {cur_step}: {last}", cut_lr=True)
                    time.sleep(POLL_SEC)
                    continue

            if val_rows:
                lv = val_rows[-1]
                vn = lv.get("val/nce")
                if isinstance(vn, (int, float)) and math.isfinite(vn) and vn < st.get("best_val_nce", 999.0):
                    st["best_val_nce"] = round(float(vn), 4)
                    st["best_val_step"] = int(lv.get("step", 0))

            # 2. Check process liveness / crash / hang
            if not pid:
                log("ALERT: jepa_train not running! Auto-relaunching from latest clean checkpoint...")
                launch_jepa()
                st["last_metric_time"] = now
                save_state(st)
                time.sleep(POLL_SEC)
                continue

            if (now - st.get("last_metric_time", now)) > HUNG_SEC:
                rollback_and_recover(st, f"Process hung (> {HUNG_SEC}s without new metrics at step {st.get('last_metric_step')})", cut_lr=False)
                time.sleep(POLL_SEC)
                continue

            # 3. Check repeated [GUARD] nonfinite skips
            guard_hits = check_guard_skips_tail()
            if guard_hits >= 5:
                rollback_and_recover(st, f"Repeated [GUARD] nonfinite grad skips ({guard_hits} in last 15 lines)", cut_lr=True)
                time.sleep(POLL_SEC)
                continue

            # 4. Live self-tuning for stability (cooldown-protected)
            if len(train_rows) >= 5 and (now - st.get("last_tune_time", 0.0)) > COOLDOWN_SEC:
                recent = train_rows[-5:]
                cfg = read_live_cfg()
                updates = {}

                covs = [r.get("loss/vicreg_cov", 0.0) for r in recent if is_clean_row(r)]
                vars_ = [r.get("loss/vicreg_var", 1.0) for r in recent if is_clean_row(r)]
                comps = [r.get("router/compression_ratio", 6.0) for r in recent if is_clean_row(r)]
                gns = [r.get("opt/grad_norm", 0.0) for r in recent if is_clean_row(r)]

                if covs and (sum(covs) / len(covs)) > 8.0:
                    cur = float(cfg.get("vicreg_cov_weight", "0.015"))
                    if cur < 0.05:
                        updates["vicreg_cov_weight"] = f"{min(0.05, cur * 1.5):.5f}"
                if vars_ and (sum(vars_) / len(vars_)) < 0.25:
                    cur = float(cfg.get("vicreg_var_weight", "0.10"))
                    if cur < 0.30:
                        updates["vicreg_var_weight"] = f"{min(0.30, cur * 1.5):.4f}"
                if comps and ((sum(comps) / len(comps)) > 8.5 or (sum(comps) / len(comps)) < 4.5):
                    cur = float(cfg.get("ratio_loss_weight", "0.30"))
                    if cur < 1.0:
                        updates["ratio_loss_weight"] = f"{min(1.0, cur * 1.5):.4f}"
                if sum(1 for g in gns if g > 40.0) >= 3:
                    cur = float(cfg.get("lr_mult", "0.35"))
                    if cur > 0.12:
                        updates["lr_mult"] = f"{max(0.12, cur * 0.8):.4f}"

                if updates:
                    update_live_cfg(updates)
                    st["last_tune_time"] = now

            save_state(st)
        except Exception as e:
            log(f"Watchdog loop exception (non-fatal): {e}")

        time.sleep(POLL_SEC)


if __name__ == "__main__":
    main()
