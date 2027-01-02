#!/usr/bin/env python3
"""Perpetual GitHub-synced experiment worker for Google Colab (T4 / L4 / A100).

How it works (zero SSH tunnels, zero secrets in GitHub):
  1. Polls `origin/main` every 15s for changes to `zig_cuda/tests/colab_job.json`.
  2. When a new `job_id` appears with `"action": "run"`, pulls latest `main` and runs
     the requested script from the repo, streaming stdout live to the Colab cell.
  3. Streams all metrics (`metrics.jsonl`) + periodic console `tail_log` + final full
     `job_log.txt` directly to Weights & Biases (`byte-text-jepa-t4`) so progress and
     results can be monitored remotely in real time.
  4. If a newer `job_id` (or `"action": "stop"`) is pushed while a job is running,
     cleanly terminates the current job and switches to the new one.
"""
import collections
import hashlib
import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

REPO = Path("/content/byte-text-jepa")
JOB_JSON = REPO / "zig_cuda/tests/colab_job.json"
STATE_FILE = Path("/content/.colab_worker_state.json")
WANDB_PROJECT = os.environ.get("JEPA_WANDB_PROJECT", "byte-text-jepa-t4")
POLL_SEC = 15


def log(msg: str):
    ts = time.strftime("%H:%M:%S")
    print(f"[worker {ts}] {msg}", flush=True)


def ensure_wandb():
    try:
        import wandb  # noqa: F401
        return
    except ImportError:
        log("Installing wandb...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "wandb"])


def git_sync() -> str:
    subprocess.run(
        ["git", "-C", str(REPO), "fetch", "-q", "origin", "main"],
        check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    subprocess.run(
        ["git", "-C", str(REPO), "reset", "-q", "--hard", "origin/main"],
        check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    out = subprocess.check_output(
        ["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], text=True
    ).strip()
    return out


def peek_remote_job() -> dict | None:
    """Fetch origin/main and read colab_job.json from origin/main WITHOUT touching working tree mid-run."""
    r = subprocess.run(
        ["git", "-C", str(REPO), "fetch", "-q", "origin", "main"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    if r.returncode != 0:
        return None
    p = subprocess.run(
        ["git", "-C", str(REPO), "show", "origin/main:zig_cuda/tests/colab_job.json"],
        capture_output=True, text=True,
    )
    if p.returncode != 0:
        return None
    try:
        return json.loads(p.stdout)
    except Exception:
        return None


def load_done_ids() -> set[str]:
    if not STATE_FILE.is_file():
        return set()
    try:
        return set(json.loads(STATE_FILE.read_text()).get("done", []))
    except Exception:
        return set()


def save_done_id(job_id: str):
    done = load_done_ids()
    done.add(job_id)
    STATE_FILE.write_text(json.dumps({"done": sorted(done)}, indent=2))


def run_job(job: dict, commit: str):
    import wandb

    job_id = str(job["job_id"])
    script = str(job.get("script", "zig_cuda/tests/colab_job.py"))
    desc = str(job.get("description", ""))
    extra_env = job.get("env", {}) or {}
    metrics_rel = job.get("metrics_path", "/content/t4_run/metrics.jsonl")
    metrics_path = Path(metrics_rel)

    log(f"=== STARTING JOB {job_id} (commit {commit}) : {desc} ===")
    log_dir = Path("/content/worker_logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / f"{job_id}.log"

    run = wandb.init(
        project=WANDB_PROJECT,
        name=job_id,
        id=f"{job_id}_{int(time.time())}",
        config={
            "job_id": job_id,
            "commit": commit,
            "script": script,
            "description": desc,
            "env": extra_env,
        },
        reinit=True,
    )
    run.summary["status"] = "running"
    run.summary["job_id"] = job_id
    run.summary["commit"] = commit
    run.summary["started_at"] = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    for k, v in extra_env.items():
        env[str(k)] = str(v)

    script_path = REPO / script
    if not script_path.is_file():
        msg = f"Script not found: {script_path}"
        log(msg)
        run.summary["status"] = "failed"
        run.summary["tail_log"] = msg
        run.finish(exit_code=1)
        return

    # Clear any stale metrics.jsonl from a previous job before launching, so W&B never ingests old rows.
    try:
        if metrics_path.is_file():
            metrics_path.unlink()
    except Exception:
        pass

    cmd = [sys.executable, "-u", str(script_path)]
    proc = subprocess.Popen(
        cmd,
        cwd=str(REPO),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        start_new_session=True,
    )

    tail_lines: collections.deque[str] = collections.deque(maxlen=120)
    stop_flag = threading.Event()
    preempted = {"reason": None}
    t0 = time.time()

    def monitor_loop():
        seen_metrics_lines = 0
        last_summary_push = 0.0
        max_step = 0
        while not stop_flag.is_set():
            time.sleep(5)
            now = time.time()

            # 1. Stream any new metrics.jsonl rows to W&B
            if metrics_path.is_file():
                try:
                    lines = metrics_path.read_text().splitlines()
                    if len(lines) < seen_metrics_lines:
                        seen_metrics_lines = 0
                    for ln in lines[seen_metrics_lines:]:
                        ln = ln.strip()
                        if not ln:
                            continue
                        try:
                            row = json.loads(ln)
                            step = int(row.get("step", 0))
                            clean = {k: v for k, v in row.items() if isinstance(v, (int, float))}
                            if clean:
                                if step >= max_step and step > 0:
                                    max_step = step
                                    wandb.log(clean, step=max_step)
                                else:
                                    wandb.log(clean)
                        except Exception:
                            pass
                    seen_metrics_lines = len(lines)
                except Exception:
                    pass

            # 2. Push live console tail to W&B summary every 20s
            if now - last_summary_push >= 20.0:
                last_summary_push = now
                tail_txt = "".join(list(tail_lines))[-6000:]
                run.summary["tail_log"] = tail_txt
                run.summary["elapsed_sec"] = round(now - t0, 1)

            # 3. Check if a newer job_id or stop command was pushed to GitHub
            remote = peek_remote_job()
            if remote is not None:
                r_id = str(remote.get("job_id", ""))
                r_act = str(remote.get("action", "idle"))
                if r_act == "stop" or (r_id and r_id != job_id):
                    preempted["reason"] = f"preempted by remote action={r_act} job_id={r_id}"
                    log(f"!!! {preempted['reason']} — terminating process group {proc.pid}")
                    try:
                        pgid = os.getpgid(proc.pid)
                        os.killpg(pgid, signal.SIGTERM)
                        time.sleep(2)
                        # Always SIGKILL the full process group even if the immediate child already exited,
                        # because grandchildren (jepa_train) may still hold stdout open!
                        os.killpg(pgid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    except Exception:
                        try:
                            proc.kill()
                        except Exception:
                            pass
                    break

    mon = threading.Thread(target=monitor_loop, daemon=True)
    mon.start()

    assert proc.stdout is not None
    with log_file.open("w", encoding="utf-8", errors="replace") as lf:
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            lf.write(line)
            tail_lines.append(line)

    rc = proc.wait()
    stop_flag.set()
    mon.join(timeout=5)

    # Final metrics flush
    if metrics_path.is_file():
        try:
            for ln in metrics_path.read_text().splitlines()[-20:]:
                if '"val/jepa_loss"' in ln:
                    row = json.loads(ln)
                    for k, v in row.items():
                        if isinstance(v, (int, float)):
                            run.summary[f"final/{k}"] = v
        except Exception:
            pass

    elapsed = round(time.time() - t0, 1)
    status = "preempted" if preempted["reason"] else ("done" if rc == 0 else "failed")
    run.summary["status"] = status
    run.summary["exit_code"] = rc
    run.summary["elapsed_sec"] = elapsed
    run.summary["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())
    run.summary["tail_log"] = "".join(list(tail_lines))[-8000:]
    if preempted["reason"]:
        run.summary["preempt_reason"] = preempted["reason"]
    try:
        wandb.save(str(log_file), base_path=str(log_dir), policy="now")
    except Exception:
        pass
    run.finish(exit_code=0 if status in ("done", "preempted") else rc)
    log(f"=== FINISHED JOB {job_id}: status={status} rc={rc} elapsed={elapsed}s ===")


def main():
    ensure_wandb()
    self_path = Path(__file__).resolve()
    self_hash = hashlib.sha256(self_path.read_bytes()).hexdigest()
    log(f"Perpetual Colab worker online | project={WANDB_PROJECT} | polling every {POLL_SEC}s")
    last_hb = 0.0

    while True:
        try:
            commit = git_sync()
            new_hash = hashlib.sha256(self_path.read_bytes()).hexdigest()
            if new_hash != self_hash:
                log(f"colab_worker.py updated (commit {commit}) — hot-reloading worker process!")
                os.execv(sys.executable, [sys.executable, "-u", str(self_path)])
            if JOB_JSON.is_file():
                job = json.loads(JOB_JSON.read_text())
                job_id = str(job.get("job_id", "")).strip()
                action = str(job.get("action", "idle")).strip().lower()
                done = load_done_ids()

                if action == "run" and job_id and job_id not in done:
                    # Mark done right after execution so a crash won't infinite-loop
                    run_job(job, commit)
                    save_done_id(job_id)
                    last_hb = time.time()
                    continue

            now = time.time()
            if now - last_hb >= 60.0:
                last_hb = now
                cur_id = ""
                cur_act = "none"
                if JOB_JSON.is_file():
                    try:
                        j = json.loads(JOB_JSON.read_text())
                        cur_id = j.get("job_id", "")
                        cur_act = j.get("action", "")
                    except Exception:
                        pass
                log(f"idle (commit={commit}, last_job={cur_id}, action={cur_act}) — waiting for next job_id on origin/main...")
        except KeyboardInterrupt:
            log("Stopped by user.")
            break
        except Exception as e:
            log(f"Worker loop error (will retry in {POLL_SEC}s): {e}")

        time.sleep(POLL_SEC)


if __name__ == "__main__":
    main()
