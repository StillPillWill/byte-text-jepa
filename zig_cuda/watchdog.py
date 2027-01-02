#!/usr/bin/env python3
"""Watchdog for the swept Byte-JEPA run (DESIGN.md D13, D15, A.4).

What it does, every POLL seconds, with no GPU work of its own:
  * Reads metrics.jsonl (train rows every log_interval, val rows every eval_interval) and checks every rule below.
  * Hard failures (process died, hung, non-finite loss, repeated [GUARD] skips): restart from the *_latest
    checkpoints, which the trainer only writes after clean steps. At most MAX_RESTARTS per RESTART_WINDOW, then stop.
  * Design failures (collapse, a state that ignores new text, a causality leak, a decoder that ignores the state,
    plateau or divergence, no validation at all): STOP the run and alert. A run that is failing by design only burns
    GPU time; the owner decides what to change. A stopped run stays stopped until the STOP file is deleted.
  * Warnings and info (router drift, few valid pairs, overfitting, hot-swapped config, disk, GPU) are alerted only.

What it never does: change a hyperparameter. (The previous watchdog silently retuned VICReg weights and lr_mult;
every change to the run is the owner's, one at a time.)

Alerts: printed, appended to watchdog.log and watchdog_alerts.jsonl, and, if the environment sets
WATCHDOG_WEBHOOK (with WATCHDOG_WEBHOOK_KIND = slack | discord | ntfy), posted there. Repeats of the same rule are
rate-limited.

Usage:
  python3 watchdog.py                 # run forever next to the trainer
  python3 watchdog.py --report        # evaluate the current metrics once and print every rule's status
  python3 watchdog.py --selftest      # prove each rule fires on a synthetic failing run and stays quiet on a healthy one
  python3 watchdog.py --dry-run       # run, but never restart or stop anything
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import time
import urllib.request
from dataclasses import dataclass, field, asdict
from pathlib import Path

# ----------------------------------------------------------------------------------------------------------------
# Thresholds. Every one is named here; override any of them with a watchdog.json file next to the metrics.
# ----------------------------------------------------------------------------------------------------------------


@dataclass
class Limits:
    eval_interval: int = 250            # trainer's eval_interval (steps)
    log_interval: int = 10              # trainer's log_interval (steps)
    ckpt_interval: int = 500            # trainer's ckpt_interval (steps)
    hung_sec: float = 900.0             # no new metrics line for this long while alive -> hung
    first_metric_sec: float = 1800.0    # grace for start-up (model init, data wait, first step)
    max_restarts: int = 3
    restart_window_sec: float = 6 * 3600
    guard_lines: int = 5                # [GUARD] lines in the last 40 log lines -> restart
    # causality / leakage
    pre_splice_maxdiff: float = 1e-3    # states before the splice point must be identical
    bpb_too_good: float = 0.35          # val bpb below this on natural text means a leak
    bpb_zero_too_good: float = 2.0      # decoder with a zero input cannot know the text: below this is a leak
    init_leak_max_step: int = 20        # fresh blind cosine JEPA starts ~1.0; <0.70 while copy>0.80 is a target leak
    init_leak_loss: float = 0.70
    init_leak_copy_min: float = 0.80
    train_val_jepa_gap_stop: float = 0.15  # val/jepa_loss - train loss/jepa > 0.15 => train target shortcut/leak!
    # collapse (D13)
    collapse_min_step: int = 1000
    eff_rank_stop: float = 4.0
    eff_rank_rel_stop: float = 0.10     # fraction of the best effective rank seen
    std_rel_stop: float = 0.10          # fraction of the first target std seen
    xwin_cos_warn: float = 0.70
    xwin_cos_stop: float = 0.90
    sens_ratio_warn: float = 0.15       # new-text sensitivity relative to a different document
    sens_ratio_stop: float = 0.05
    trivial_loss: float = 0.005         # both the JEPA loss and the copy loss this small: targets carry nothing
    # forecasting
    copy_warn_step: int = 1000          # predictor no better than copying y(t)
    copy_stop_step: int = 4000
    # learning regression (v9: gap below copy 0.051 at step 690 -> 0.000 at 940 while the loss rose 0.94 -> 0.98)
    regress_min_step: int = 300         # skip the warm-up
    regress_window: int = 10            # rolling mean over this many train logs (100 steps at log_interval 10)
    gap_regress_min_best: float = 0.02  # only once the predictor has really beaten the copy baseline
    gap_regress_frac: float = 0.5       # smoothed gap fell below this fraction of its best
    margin_drop_abs: float = 0.02       # smoothed (copy - JEPA) loss margin this far below its smoothed best
    jepa_flatline_min_step: int = 750   # flag if JEPA stops moving early
    jepa_flatline_logs: int = 30        # 300 steps at log_interval=10
    jepa_flatline_delta: float = 0.005
    jepa_flatline_loss_floor: float = 0.25
    docswap_min_step: int = 500         # warn early if predictor ignores the document
    docswap_stop_step: int = 1500       # stop if 2 consecutive evals ignore the document
    docswap_margin: float = 0.005
    forecast_warn_step: int = 1500      # warn early if forecast_gain stays near zero
    forecast_gain_warn: float = 0.02
    forecast_min_step: int = 4000
    forecast_gain_stop: float = 0.05    # bits per byte
    switch_min_step: int = 20000        # DESIGN §3 decoder-input switch rule
    switch_gain: float = 0.30
    switch_bpb: float = 1.60
    plateau_min_step: int = 10000
    plateau_evals: int = 40
    plateau_rel: float = 0.005
    diverge_rel: float = 0.15
    success_bpb: float = 0.90           # D15
    # training health
    router_warn: tuple = (4.0, 9.0)
    router_stop: tuple = (3.0, 12.0)
    trunc_warn: float = 0.05
    pairs_warn: float = 0.30
    pairs_stop: float = 0.10
    pairs_grace_steps: int = 200        # router warm-up: every window overflows K_cap and pairs cannot be valid yet
    overfit_bits: float = 0.50
    grad_warn: float = 50.0
    grad_starved_min_step: int = 200    # catch encoder gradient starvation (v12 leak had gn ~ 0.08-0.12)
    grad_starved_thresh: float = 0.15
    grad_starved_loss_min: float = 0.30
    sel_bpb_inv_min_step: int = 500     # selective BPB should never be worse than full BPB once warmed
    sel_bpb_inv_margin: float = 0.15
    throughput_drop_ratio: float = 1.25 # warn if recent gpu_ms_total > 1.25x run median
    bytes_per_step: int = 32 * 4 * 2048 # 262,144 B/step -> warn at 80% of streamed train file so we stream more before repeating!
    data_epoch_warn_frac: float = 0.80
    vram_warn_gb: float = 23.3
    disk_warn_gb: float = 10.0
    disk_stop_gb: float = 3.0
    gpu_util_warn: float = 20.0
    gpu_temp_warn: float = 88.0
    alert_repeat_sec: float = 1800.0
    # ---- VICReg variance floor 1.0 -> 0.2 (step 2171): one rule per side effect the owner was warned about ----
    floor_change_step: int = 2171
    floor_std_near: float = 0.30        # SE1: target std_min approaching the 0.2 floor (floor about to engage)
    se2_margin_warn: float = 0.03       # SE2: copy - JEPA margin shrinking toward 0 (copy/stale shortcut)
    se2_sens_warn: float = 0.50         # SE2: new-text sensitivity ratio falling (pre-change ~0.99)
    se2_docswap_warn: float = 0.04      # SE2: predictor needs its document less (pre-change ~0.085)
    se3_rank_frac: float = 0.50         # SE3: eff_rank below this fraction of its pre-change value (~287)
    se3_xwin_warn: float = 0.50         # SE3: states of different documents converging (pre-change ~0.001)
    se4_cov_raw: float = 0.50           # SE4: raw vic_cov above this (pre-change ~0.25-0.33): cov term pushing back
    se5_val_jepa: float = 0.95          # SE5: val JEPA loss above this (pre-change ~0.89)
    se5_dec_bpb: float = 4.80           # SE5: train decoder bpb above this (pre-change ~4.45)
    se6_trunc: float = 0.05             # SE6: router truncation (pre-change ~0.01-0.04)
    se6_unscored: int = 1500            # SE6: val bytes in chunks > 32 B (pre-change ~500-1250)
    se6_comp: tuple = (5.0, 7.0)        # SE6: compression ratio band (pre-change ~6.0)
    se9_dec_ckpt_lag_sec: float = 900.0  # SE9: decoder checkpoint older than the JEPA one by more than this


TRAIN_REQUIRED = [
    "step", "loss/jepa", "diag/copy_loss", "diag/gap_n128", "diag/pairs_valid_frac", "dec/bpb_train",
    "router/compression_ratio", "opt/grad_norm", "opt/nonfinite", "opt/jepa_step_ok", "opt/dec_step_ok",
    "cfg/dec_grad_weight",
]
VAL_REQUIRED = [
    "step", "val/bpb", "val/bpb_zero", "val/forecast_gain", "val/jepa_loss", "val/copy_loss",
    "collapse/tgt_std_mean", "collapse/eff_rank", "collapse/xwin_cos", "sens/ratio", "sens/pre_splice_maxdiff",
]

STOP, RESTART, WARN, INFO = "stop", "restart", "warn", "info"
SEV_ORDER = {STOP: 0, RESTART: 1, WARN: 2, INFO: 3}


@dataclass
class Finding:
    rule: str
    severity: str
    msg: str


@dataclass
class Facts:
    """Everything the rules look at besides the metrics."""
    now: float = 0.0
    alive: bool = True
    last_metric_time: float = 0.0       # when metrics.jsonl last grew
    start_time: float = 0.0             # when this run segment was (re)launched
    guard_hits: int = 0
    disk_free_gb: float = 1e9
    gpu_util: list = field(default_factory=list)   # recent utilisation samples (%)
    gpu_temp: float = 0.0
    last_ckpt_step: int = -1
    dec_ckpt_lag_sec: float = 0.0       # jepa_latest.bin mtime - dfm_dec_latest.bin mtime


# ----------------------------------------------------------------------------------------------------------------
# Rules: pure functions of (train rows, val rows, facts, limits). No side effects, so --selftest can drive them.
# ----------------------------------------------------------------------------------------------------------------


def num(r: dict, k: str, default=None):
    v = r.get(k, default)
    return v if isinstance(v, (int, float)) else default


def finite(v) -> bool:
    return isinstance(v, (int, float)) and math.isfinite(v)


def mean(xs):
    xs = [x for x in xs if finite(x)]
    return sum(xs) / len(xs) if xs else None


def last_n_vals(rows, k, n):
    return [num(r, k) for r in rows[-n:] if finite(num(r, k))]


def consecutive(rows, k, pred, n):
    """True if the last n rows all have key k and pred(value) holds for each."""
    if len(rows) < n:
        return False
    vals = [num(r, k) for r in rows[-n:]]
    return all(finite(v) and pred(v) for v in vals)


def evaluate(train: list[dict], val: list[dict], f: Facts, lim: Limits) -> list[Finding]:
    out: list[Finding] = []
    add = lambda rule, sev, msg: out.append(Finding(rule, sev, msg))
    step = int(num(train[-1], "step", 0)) if train else 0

    # ---- process health -------------------------------------------------------------------------------------
    if not f.alive:
        add("dead", RESTART, "trainer process is not running")
    else:
        silent = f.now - max(f.last_metric_time, f.start_time)
        limit = lim.first_metric_sec if not train else lim.hung_sec
        if silent > limit:
            add("hung", RESTART, f"no new metrics for {silent:.0f}s (limit {limit:.0f}s) at step {step}")
    if f.guard_hits >= lim.guard_lines:
        add("guard_skips", RESTART, f"{f.guard_hits} [GUARD] non-finite skips in the last 40 log lines")

    if train:
        last = train[-1]
        bad = [k for k, v in last.items() if isinstance(v, float) and not math.isfinite(v)]
        if bad:
            add("nonfinite", RESTART, f"non-finite metrics at step {step}: {bad}")
        skipped = sum(1 for r in train[-5:] if num(r, "opt/jepa_step_ok", 1) == 0 or num(r, "opt/dec_step_ok", 1) == 0)
        if skipped >= 3:
            add("skipped_steps", RESTART, f"{skipped} of the last 5 logged steps skipped an optimizer step (non-finite grads)")

        missing = [k for k in TRAIN_REQUIRED if k not in last]
        if missing:
            add("schema_train", STOP, f"train metrics lack {missing}: the running binary is not the DESIGN.md build")

    # ---- validation must exist: without it every detector below is blind ---------------------------------------
    first_step = int(num(train[0], "step", 0)) if train else 0
    if train and step - first_step > int(1.5 * lim.eval_interval) + 2 * lim.log_interval and not val:
        add("no_val", STOP, f"no validation row after {step - first_step} steps (eval_interval {lim.eval_interval}): is the val file missing?")
    if val:
        lv = val[-1]
        missing = [k for k in VAL_REQUIRED if k not in lv]
        if missing:
            add("schema_val", STOP, f"val metrics lack {missing}")
        vstep = int(num(lv, "step", 0))
        if train and step - vstep > 2 * lim.eval_interval + 2 * lim.log_interval:
            add("val_stalled", WARN, f"last validation at step {vstep}, now {step}")

        # ---- leakage (stop at once: every other number is meaningless while it holds) -------------------------
        md = num(lv, "sens/pre_splice_maxdiff")
        if finite(md) and md > lim.pre_splice_maxdiff:
            add("causality_leak", STOP, f"target states BEFORE the splice point changed by {md:.2e} when only later text changed: future text leaks into past states")
        vb = num(lv, "val/bpb")
        if finite(vb) and 0 < vb < lim.bpb_too_good:
            add("bpb_too_good", STOP, f"val bpb {vb:.3f} < {lim.bpb_too_good}: implausible for natural text, check for leakage")
        vz = num(lv, "val/bpb_zero")
        if finite(vz) and 0 < vz < lim.bpb_zero_too_good:
            add("zero_input_leak", STOP, f"decoder scores {vz:.3f} bpb with a ZERO input: it is reading the text from somewhere other than y_hat")

        # ---- collapse (D13) -----------------------------------------------------------------------------------
        if vstep >= lim.collapse_min_step:
            ranks = [num(r, "collapse/eff_rank") for r in val if finite(num(r, "collapse/eff_rank"))]
            best_rank = max(ranks) if ranks else None
            if consecutive(val, "collapse/eff_rank", lambda v: v < lim.eff_rank_stop, 2):
                add("collapse_rank", STOP, f"target effective rank {num(lv, 'collapse/eff_rank'):.2f} < {lim.eff_rank_stop} on 2 evals")
            elif best_rank and consecutive(val, "collapse/eff_rank", lambda v: v < lim.eff_rank_rel_stop * best_rank, 2):
                add("collapse_rank_rel", STOP, f"target effective rank fell to {num(lv, 'collapse/eff_rank'):.2f} from a best of {best_rank:.2f}")
            stds = [num(r, "collapse/tgt_std_mean") for r in val if finite(num(r, "collapse/tgt_std_mean"))]
            if stds and stds[0] > 0 and consecutive(val, "collapse/tgt_std_mean", lambda v: v < lim.std_rel_stop * stds[0], 2):
                add("collapse_std", STOP, f"target std {stds[-1]:.4f} < {lim.std_rel_stop:.0%} of its first value {stds[0]:.4f}")
            if consecutive(val, "collapse/xwin_cos", lambda v: v > lim.xwin_cos_stop, 2):
                add("collapse_similar", STOP, f"states of different documents have cosine {num(lv, 'collapse/xwin_cos'):.3f} > {lim.xwin_cos_stop}")
            elif consecutive(val, "collapse/xwin_cos", lambda v: v > lim.xwin_cos_warn, 2):
                add("collapse_similar_warn", WARN, f"cross-document cosine {num(lv, 'collapse/xwin_cos'):.3f} > {lim.xwin_cos_warn}")
            # the D1 risk: a state that no longer responds to new text (computable from the past alone)
            if consecutive(val, "sens/ratio", lambda v: v < lim.sens_ratio_stop, 2):
                add("stale_state", STOP, f"new-text sensitivity ratio {num(lv, 'sens/ratio'):.3f} < {lim.sens_ratio_stop}: y(t+n) ignores the text after t")
            elif consecutive(val, "sens/ratio", lambda v: v < lim.sens_ratio_warn, 2):
                add("stale_state_warn", WARN, f"new-text sensitivity ratio {num(lv, 'sens/ratio'):.3f} < {lim.sens_ratio_warn}")

        # ---- forecasting and the goal (§5, D15) ---------------------------------------------------------------
        if vstep >= lim.forecast_min_step and consecutive(val, "val/forecast_gain", lambda v: v < lim.forecast_gain_stop, 3):
            add("no_forecast_gain", STOP, f"forecast gain {num(lv, 'val/forecast_gain'):.3f} bits < {lim.forecast_gain_stop} on 3 evals: the decoder does not use the JEPA state")
        elif vstep >= lim.forecast_warn_step and consecutive(val, "val/forecast_gain", lambda v: v < lim.forecast_gain_warn, 2):
            add("low_forecast_gain", WARN, f"forecast gain {num(lv, 'val/forecast_gain'):.4f} bits < {lim.forecast_gain_warn} on 2 evals at step {vstep}")
        if vstep >= lim.switch_min_step and consecutive(val, "val/forecast_gain", lambda v: v >= lim.switch_gain, 3) \
                and consecutive(val, "val/bpb", lambda v: v > lim.switch_bpb, 3):
            add("switch_rule", INFO, f"DESIGN §3 switch rule met: forecast gain {num(lv, 'val/forecast_gain'):.3f} but bpb {vb:.3f} > {lim.switch_bpb}; consider decoder input y_hat + s(t)")
        bpbs = [num(r, "val/bpb") for r in val if finite(num(r, "val/bpb")) and num(r, "val/bpb") > 0]
        if bpbs:
            best = min(bpbs)
            if finite(vb) and vb <= lim.success_bpb:
                add("success", INFO, f"val bpb {vb:.4f} <= {lim.success_bpb} (D15 bar)")
            if len(bpbs) >= 4 and all(b > best * (1 + lim.diverge_rel) for b in bpbs[-3:]):
                add("diverging", STOP, f"val bpb {bpbs[-1]:.3f} is >{lim.diverge_rel:.0%} above its best {best:.3f} on 3 evals")
            if vstep >= lim.plateau_min_step and len(bpbs) > lim.plateau_evals:
                before = min(bpbs[:-lim.plateau_evals])
                recent = min(bpbs[-lim.plateau_evals:])
                if recent > before * (1 - lim.plateau_rel):
                    add("plateau", STOP, f"val bpb best {recent:.4f} over the last {lim.plateau_evals} evals vs {before:.4f} before: <{lim.plateau_rel:.1%} better")
        sw, jl_v = num(lv, "val/jepa_docswap"), num(lv, "val/jepa_loss")
        # Train-vs-val JEPA shortcut/leak detector (catches z_tau-style target leaks on the very first eval!)
        if finite(jl_v) and train:
            near_tr = [num(r, "loss/jepa") for r in train if abs(num(r, "step", -99999) - vstep) <= 20 and finite(num(r, "loss/jepa"))]
            if near_tr:
                tr_at_v = sum(near_tr) / len(near_tr)
                if jl_v - tr_at_v > lim.train_val_jepa_gap_stop:
                    add("train_val_jepa_leak", STOP, f"val/jepa_loss {jl_v:.4f} >> train loss/jepa {tr_at_v:.4f} (gap {jl_v - tr_at_v:+.4f} > {lim.train_val_jepa_gap_stop}) at step {vstep}: training target shortcut/leak!")
        if vstep >= lim.docswap_min_step and finite(sw) and finite(jl_v):
            if vstep >= lim.docswap_stop_step and len(val) >= 2 and all(
                finite(num(r, "val/jepa_docswap")) and finite(num(r, "val/jepa_loss"))
                and num(r, "val/jepa_docswap") - num(r, "val/jepa_loss") < lim.docswap_margin
                for r in val[-2:]
            ):
                add("ignores_document", STOP, f"val docSwap {sw:.4f} vs own {jl_v:.4f} (<{lim.docswap_margin} on 2 evals at step {vstep}): predictor ignores the document!")
            elif sw - jl_v < lim.docswap_margin:
                add("ignores_document", WARN, f"val loss with another document's prefix {sw:.4f} vs own {jl_v:.4f}: the predictor barely reads the document")
        span = num(lv, "val/span_bpb")
        tr = mean(last_n_vals(train, "dec/bpb_train", 20))
        if finite(span) and tr is not None and tr < span - lim.overfit_bits:
            add("decoder_overfit", WARN, f"decoder train bpb {tr:.3f} vs held-out {span:.3f}")

    # ---- training-side checks ----------------------------------------------------------------------------------
    if train:
        # Step 1..20 target-leak guard: a blind fresh cosine JEPA starts near 1.0, never <0.70 while copy > 0.80
        early = [r for r in train if num(r, "step", 99999) <= lim.init_leak_max_step]
        if early and first_step <= lim.init_leak_max_step:
            ejl = mean([num(r, "loss/jepa") for r in early])
            ecl = mean([num(r, "diag/copy_loss") for r in early])
            if ejl is not None and ecl is not None and ejl < lim.init_leak_loss and ecl > lim.init_leak_copy_min:
                add("init_target_leak", STOP, f"initial train loss/jepa {ejl:.4f} < {lim.init_leak_loss} (copy {ecl:.4f}) at step <= {lim.init_leak_max_step}: target shortcut/leak!")
        jl = mean(last_n_vals(train, "loss/jepa", 20))
        cl = mean(last_n_vals(train, "diag/copy_loss", 20))
        if jl is not None and cl is not None and jl < lim.trivial_loss and cl < lim.trivial_loss and step >= lim.collapse_min_step:
            add("trivial_targets", STOP, f"JEPA loss {jl:.4f} and copy loss {cl:.4f} both ~0: every target looks the same")
        g128 = mean(last_n_vals(train, "diag/gap_n128", 20))
        g512 = mean(last_n_vals(train, "diag/gap_n512", 20))
        if g128 is not None and g128 <= 0 and (g512 is None or g512 <= 0):
            if step >= lim.copy_stop_step:
                add("no_better_than_copy", STOP, f"predictor no better than copying y(t): gap n128 {g128:.4f}, n512 {g512}")
            elif step >= lim.copy_warn_step:
                add("no_better_than_copy_warn", WARN, f"predictor not beating the copy baseline yet: gap n128 {g128:.4f}")
        # learning regression: the predictor got better than copying, then lost it / the loss climbs back up
        w = lim.regress_window
        late = [r for r in train if num(r, "step", 0) >= lim.regress_min_step]
        # raw JEPA loss moves with the EMA targets (copy loss moves with it), so watch the margin over copy instead
        margin = [num(r, "diag/copy_loss") - num(r, "loss/jepa") for r in late
                  if finite(num(r, "diag/copy_loss")) and finite(num(r, "loss/jepa")) and num(r, "loss/jepa") != 0]
        for series, rule in (([num(r, "diag/gap_n128") for r in late], "gap_regress"), (margin, "margin_falling")):
            xs = [x for x in series if finite(x)]
            if len(xs) < 2 * w:
                continue
            roll = [sum(xs[i - w:i]) / w for i in range(w, len(xs) + 1)]
            cur = roll[-1]
            if rule == "gap_regress":
                best = max(roll)
                if best >= lim.gap_regress_min_best and cur < best * lim.gap_regress_frac:
                    add(rule, WARN, f"gap below copy (n128, {w}-log mean) fell from its best {best:.4f} to {cur:.4f}: the predictor is losing what it learned")
            else:
                best = max(roll)
                if cur < best - lim.margin_drop_abs:
                    add(rule, WARN, f"JEPA margin over copy (copy - loss, {w}-log mean) fell from its best {best:.4f} to {cur:.4f}")
        cr = last_n_vals(train, "router/compression_ratio", 20)
        if len(cr) >= 20:
            m = sum(cr) / len(cr)
            if not (lim.router_stop[0] <= m <= lim.router_stop[1]):
                add("router_drift", STOP, f"router compression {m:.2f} B/chunk outside {lim.router_stop}")
            elif not (lim.router_warn[0] <= m <= lim.router_warn[1]):
                add("router_drift_warn", WARN, f"router compression {m:.2f} B/chunk outside {lim.router_warn}")
        # only logs after the router warm-up (early windows all overflow K_cap until the router learns its ratio)
        tf = mean(last_n_vals([r for r in train if num(r, "step", 0) > lim.pairs_grace_steps], "router/trunc_frac_online", 20))
        if tf is not None and tf > lim.trunc_warn:
            add("chunk_truncation", WARN, f"{tf:.1%} of windows exceed K_cap chunks (bytes dropped)")
        pv = last_n_vals([r for r in train if num(r, "step", 0) > lim.pairs_grace_steps], "diag/pairs_valid_frac", 20)
        if len(pv) >= 10:
            m = sum(pv) / len(pv)
            if m < lim.pairs_stop:
                add("few_pairs", STOP, f"only {m:.1%} of sampled pairs are valid (separators/short documents)")
            elif m < lim.pairs_warn:
                add("few_pairs_warn", WARN, f"only {m:.1%} of sampled pairs are valid")
        gn = last_n_vals(train, "opt/grad_norm", 10)
        if sum(1 for g in gn if g > lim.grad_warn) >= 5:
            add("grad_spikes", WARN, f"grad norm > {lim.grad_warn} in {sum(1 for g in gn if g > lim.grad_warn)} of the last 10 logs")
        if step >= lim.grad_starved_min_step and len(gn) >= 10:
            gn_m = sum(gn) / len(gn)
            if gn_m < lim.grad_starved_thresh and jl is not None and jl > lim.grad_starved_loss_min:
                add("grad_starved", WARN, f"mean grad norm {gn_m:.3f} < {lim.grad_starved_thresh} while loss/jepa={jl:.4f}: encoder may be starved of gradient")
        # Early JEPA flatline detector (catches stalled loss within 300 steps after warmup, immune to EMA target drift!)
        if step >= lim.jepa_flatline_min_step and len(late) >= lim.jepa_flatline_logs:
            wrows = late[-lim.jepa_flatline_logs:]
            win = [num(r, "loss/jepa") for r in wrows if finite(num(r, "loss/jepa"))]
            mwin = [num(r, "diag/copy_loss") - num(r, "loss/jepa") for r in wrows if finite(num(r, "diag/copy_loss")) and finite(num(r, "loss/jepa"))]
            if len(win) >= 10:
                head_m = sum(win[:5]) / 5.0
                tail_m = sum(win[-5:]) / 5.0
                margin_stalled = (len(mwin) < 10) or ((sum(mwin[-5:]) / 5.0) - (sum(mwin[:5]) / 5.0) < lim.jepa_flatline_delta)
                val_stalled = (len(val) < 2) or (
                    finite(num(val[-2], "val/jepa_loss")) and finite(num(val[-1], "val/jepa_loss"))
                    and num(val[-2], "val/jepa_loss") - num(val[-1], "val/jepa_loss") < lim.jepa_flatline_delta
                )
                val_still_high = (not val) or (num(val[-1], "val/jepa_loss", 1.0) > lim.jepa_flatline_loss_floor)
                if tail_m > lim.jepa_flatline_loss_floor and val_still_high and (head_m - tail_m) < lim.jepa_flatline_delta and margin_stalled and val_stalled:
                    add("jepa_flatline", WARN, f"JEPA loss flatlined over last {lim.jepa_flatline_logs * lim.log_interval} steps ({head_m:.4f} -> {tail_m:.4f})")
        # Selective BPB calibration check: sel_bpb should not be worse than full dec_bpb once warmed
        if step >= lim.sel_bpb_inv_min_step:
            sb = last_n_vals(train, "dec/sel_bpb_train", 10)
            fb = last_n_vals(train, "dec/bpb_train", 10)
            if len(sb) >= 10 and len(fb) >= 10:
                sbm, fbm = sum(sb) / len(sb), sum(fb) / len(fb)
                if sbm > fbm + lim.sel_bpb_inv_margin:
                    add("sel_bpb_inverted", WARN, f"selective BPB {sbm:.3f} > full dec BPB {fbm:.3f} (+{sbm - fbm:.3f}): confidence calibration inverted")
        # Throughput regression detector (thermal throttle / power drop / kernel slowdown)
        gms = [num(r, "perf/gpu_ms_total") for r in train if finite(num(r, "perf/gpu_ms_total")) and num(r, "perf/gpu_ms_total") > 0]
        if len(gms) >= 15:
            med_ms = sorted(gms)[len(gms) // 2]
            rec_ms = sum(gms[-5:]) / 5.0
            if rec_ms > med_ms * lim.throughput_drop_ratio:
                add("throughput_drop", WARN, f"recent gpu_ms_total {rec_ms:.0f} ms > {lim.throughput_drop_ratio:.2f}x median {med_ms:.0f} ms")
        # Dataset exhaustion alert: warn at 80% of streamed train file so we stream more before repeating data!
        smb = num(train[-1], "data/stream_mb")
        if finite(smb) and smb > 0:
            consumed_mb = (step * lim.bytes_per_step) / (1024.0 * 1024.0)
            if consumed_mb >= smb * lim.data_epoch_warn_frac:
                add("stream_more_data", WARN, f"consumed ~{consumed_mb:.0f} MB / {smb:.0f} MB ({consumed_mb / smb:.0%}) of train_bin: stream more FineWeb data before repeating!")
        if num(train[-1], "opt/lr_muon", 1.0) == 0 or num(train[-1], "cfg/lr_mult", 1.0) == 0:
            add("lr_zero", WARN, "learning rate is 0")
        vr = num(train[-1], "sys/vram_used_gb")
        if finite(vr) and vr > lim.vram_warn_gb:
            add("vram", WARN, f"VRAM {vr:.2f} GB")
        # every hot-swap is surfaced: the owner must see each change (one change at a time)
        if len(train) >= 2:
            prev, cur = train[-2], train[-1]
            # cfg/ema_decay follows the trainer's own warm-up schedule every step: not a hot swap
            changed = {k: (prev.get(k), cur.get(k)) for k in cur if k.startswith("cfg/") and k != "cfg/ema_decay" and k in prev and prev.get(k) != cur.get(k)}
            if changed:
                add("config_changed", WARN, f"hot-swapped config at step {step}: {changed}")
        dgw = num(train[-1], "cfg/dec_grad_weight", 0.0)
        if dgw and dgw != 0:
            add("dec_grad_nonzero", WARN, f"dec_grad_weight = {dgw} (D11 default is 0)")
        if f.last_ckpt_step >= 0 and step - f.last_ckpt_step > 2 * lim.ckpt_interval + lim.log_interval:
            add("no_checkpoint", WARN, f"newest checkpoint is step {f.last_ckpt_step}, training is at {step}")

    # ---- VICReg floor 1.0 -> 0.2 side effects (SE1-SE9) ---------------------------------------------------------
    fc = lim.floor_change_step
    tr_post = [r for r in train if num(r, "step", 0) > fc]
    va_post = [r for r in val if num(r, "step", 0) > fc]
    va_pre = [r for r in val if num(r, "step", 0) <= fc]
    if len(tr_post) >= 10:
        # SE1: the variance term is off until a dimension nears the floor; say when it engages.
        vv = mean(last_n_vals(tr_post, "loss/vic_var", 10))
        if vv is not None and vv > 0:
            add("se1_floor_engaged", WARN, f"variance floor engaged: loss/vic_var {vv:.5f} > 0 (some dimension std < 0.2)")
        # Covariance weight may be 0 (live test from step 3040): raw correlation growth is the rank-collapse warning.
        vc_raw = mean(last_n_vals(tr_post, "loss/vic_cov", 10))
        if vc_raw is not None and vc_raw > 15.0:
            add("cov_blowup", WARN, f"raw covariance loss {vc_raw:.1f} > 15: dimensions are becoming redundant (rank collapse risk)")
        # Shared-vector guard: the component common to every document must stay small (collapse seen at 0.95).
        pm = mean(last_n_vals(tr_post, "diag/posmean_msq", 10))
        if pm is not None and pm > 0.20:
            add("shared_vector_growing", WARN, f"shared vector |m_k|^2/D = {pm:.3f} > 0.20 despite the guard (tau 0.10; collapse was ~0.95)")
        # SE2: copy / stale-state shortcut (train side).
        jl2 = mean(last_n_vals(tr_post, "loss/jepa", 10))
        cl2 = mean(last_n_vals(tr_post, "diag/copy_loss", 10))
        if jl2 is not None and cl2 is not None and cl2 - jl2 < lim.se2_margin_warn:
            add("se2_copy_shortcut", WARN, f"margin copy - JEPA = {cl2 - jl2:.4f} < {lim.se2_margin_warn} (copy {cl2:.4f}, JEPA {jl2:.4f}): predicting 'same as y(t)' is nearly as good")
        # SE4: covariance term pushing back.
        vc = mean(last_n_vals(tr_post, "loss/vic_cov", 10))
        if vc is not None and vc > lim.se4_cov_raw:
            add("se4_cov_pushback", WARN, f"raw vic_cov {vc:.3f} > {lim.se4_cov_raw} (pre-change ~0.25-0.33): the covariance term is fighting the new structure")
        # SE5: decoder readapting badly.
        db = mean(last_n_vals(tr_post, "dec/bpb_train", 10))
        if db is not None and db > lim.se5_dec_bpb:
            add("se5_decoder_worse", WARN, f"train decoder bpb {db:.3f} > {lim.se5_dec_bpb} (pre-change ~4.45)")
        # SE6: router drift (train side).
        tf2 = mean(last_n_vals(tr_post, "router/trunc_frac_online", 10))
        if tf2 is not None and tf2 > lim.se6_trunc:
            add("se6_router_trunc", WARN, f"router truncation {tf2:.3f} > {lim.se6_trunc}: chunk lengths spreading")
        cr2 = mean(last_n_vals(tr_post, "router/compression_ratio", 10))
        if cr2 is not None and not (lim.se6_comp[0] <= cr2 <= lim.se6_comp[1]):
            add("se6_router_comp", WARN, f"compression {cr2:.2f} B/chunk outside {lim.se6_comp}")
    if va_post:
        lv2 = va_post[-1]
        vs = num(lv2, "step", 0)
        jv, cv, swv = num(lv2, "val/jepa_loss"), num(lv2, "val/copy_loss"), num(lv2, "val/jepa_docswap")
        # SE2 (val side)
        if finite(jv) and finite(cv) and cv - jv < lim.se2_margin_warn:
            add("se2_val_copy_shortcut", WARN, f"val margin copy - JEPA = {cv - jv:.4f} at step {vs}")
        sr = num(lv2, "sens/ratio")
        if finite(sr) and sr < lim.se2_sens_warn:
            add("se2_stale_state", WARN, f"new-text sensitivity {sr:.3f} < {lim.se2_sens_warn} at step {vs} (pre-change ~0.99): states respond less to new text")
        if finite(swv) and finite(jv) and swv - jv < lim.se2_docswap_warn:
            add("se2_docswap", WARN, f"docSwap - loss {swv - jv:.4f} < {lim.se2_docswap_warn} at step {vs}: predictor reads its document less")
        # SE3: collapse-ish drift (the watchdog only alerts now; these say when to look).
        pre_rank = num(va_pre[-1], "collapse/eff_rank") if va_pre else None
        er2 = num(lv2, "collapse/eff_rank")
        if finite(er2) and finite(pre_rank) and er2 < lim.se3_rank_frac * pre_rank:
            add("se3_rank_falling", WARN, f"eff_rank {er2:.1f} < {lim.se3_rank_frac:.0%} of pre-change {pre_rank:.1f} at step {vs}")
        xw2 = num(lv2, "collapse/xwin_cos")
        if finite(xw2) and xw2 > lim.se3_xwin_warn:
            add("se3_docs_converging", WARN, f"xwin_cos {xw2:.3f} > {lim.se3_xwin_warn} at step {vs}: different documents look alike")
        # SE5 (val side)
        if finite(jv) and jv > lim.se5_val_jepa:
            add("se5_jepa_worse", WARN, f"val JEPA loss {jv:.4f} > {lim.se5_val_jepa} at step {vs} (pre-change ~0.89)")
        # SE6 (val side)
        us = num(lv2, "val/bytes_unscored")
        if finite(us) and us > lim.se6_unscored:
            add("se6_router_unscored", WARN, f"{us:.0f} val bytes in chunks > 32 B at step {vs}")
        # Centred loss (shared component removed): the document-specific signal the run now trains on.
        cj, csw = num(lv2, "valc/jepa_loss"), num(lv2, "valc/jepa_docswap")
        if finite(cj) and finite(csw) and csw - cj < 0.01:
            add("centred_ignores_document", WARN, f"centred docSwap - loss {csw - cj:.4f} < 0.01 at step {vs}: predictions carry no document-specific content")
        # SE8: the ablation eval must be present; report the s(t) gain each eval (the success signal).
        a00, as0 = num(lv2, "abl/zero_zero"), num(lv2, "abl/s_zero")
        if not (finite(a00) and finite(as0)):
            add("se8_abl_missing", WARN, f"val row at step {vs} has no abl/* fields: the ablation eval is not running")
    # SE9: decoder checkpoint falling behind the JEPA checkpoint (restart would lose decoder steps).
    if f.dec_ckpt_lag_sec > lim.se9_dec_ckpt_lag_sec:
        add("se9_dec_ckpt_stale", WARN, f"dfm_dec_latest.bin is {f.dec_ckpt_lag_sec / 60:.0f} min older than jepa_latest.bin")

    # ---- machine ---------------------------------------------------------------------------------------------
    if f.disk_free_gb < lim.disk_stop_gb:
        add("disk_full", STOP, f"{f.disk_free_gb:.1f} GB free: checkpoints will fail")
    elif f.disk_free_gb < lim.disk_warn_gb:
        add("disk_low", WARN, f"{f.disk_free_gb:.1f} GB free")
    if f.alive and len(f.gpu_util) >= 3 and max(f.gpu_util[-3:]) < lim.gpu_util_warn:
        add("gpu_idle", WARN, f"GPU utilisation {f.gpu_util[-3:]} % while the trainer runs")
    if f.gpu_temp > lim.gpu_temp_warn:
        add("gpu_hot", WARN, f"GPU at {f.gpu_temp:.0f} C")

    out.sort(key=lambda x: SEV_ORDER[x.severity])
    return out


# ----------------------------------------------------------------------------------------------------------------
# I/O and process control
# ----------------------------------------------------------------------------------------------------------------


class Watchdog:
    def __init__(self, args):
        self.root = Path(args.root).resolve()
        self.metrics = self.root / args.metrics
        self.train_log = self.root / args.train_log
        self.ckpt_dir = self.root / args.ckpt_dir
        self.log_file = self.root / "watchdog.log"
        self.alert_file = self.root / "watchdog_alerts.jsonl"
        self.state_file = self.root / "watchdog_state.json"
        self.stop_file = self.root / "WATCHDOG_STOPPED"
        self.launch_cmd = args.launch_cmd
        self.proc_name = args.proc_name
        self.dry = args.dry_run
        self.poll = args.poll
        self.lim = Limits()
        cfg_path = self.root / "watchdog.json"
        if cfg_path.is_file():
            for k, v in json.loads(cfg_path.read_text()).items():
                if hasattr(self.lim, k):
                    setattr(self.lim, k, type(getattr(self.lim, k))(v) if not isinstance(getattr(self.lim, k), tuple) else tuple(v))
        self.last_size = -1
        self.last_metric_time = time.time()
        self.start_time = time.time()
        self.restarts: list[float] = []
        self.last_alert: dict[str, float] = {}
        self.gpu_util: list[float] = []

    def log(self, msg: str) -> None:
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] [watchdog] {msg}"
        print(line, flush=True)
        try:
            with self.log_file.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
        except OSError:
            pass

    def alert(self, fd: Finding, force: bool = False) -> None:
        now = time.time()
        key = f"{fd.rule}:{fd.severity}"
        if not force and now - self.last_alert.get(key, 0) < self.lim.alert_repeat_sec:
            return
        self.last_alert[key] = now
        self.log(f"ALERT [{fd.severity.upper()}] {fd.rule}: {fd.msg}")
        try:
            with self.alert_file.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"time": now, **asdict(fd)}) + "\n")
        except OSError:
            pass
        hook = os.environ.get("WATCHDOG_WEBHOOK")
        if hook:
            kind = os.environ.get("WATCHDOG_WEBHOOK_KIND", "slack")
            text = f"[jepa watchdog] {fd.severity.upper()} {fd.rule}: {fd.msg}"
            try:
                if kind == "ntfy":
                    req = urllib.request.Request(hook, data=text.encode(), method="POST")
                else:
                    body = {"content": text} if kind == "discord" else {"text": text}
                    req = urllib.request.Request(hook, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}, method="POST")
                urllib.request.urlopen(req, timeout=10).read()
            except Exception as e:  # never let a flaky webhook stop the watchdog
                self.log(f"webhook failed: {e}")

    def sh(self, cmd: str, timeout: int = 20) -> str:
        try:
            p = subprocess.run(["bash", "-lc", cmd], capture_output=True, text=True, timeout=timeout)
            return (p.stdout or "").strip()
        except Exception:
            return ""

    def read_rows(self) -> tuple[list[dict], list[dict]]:
        """Rows of the current run segment (a restart from a checkpoint makes the step go backwards)."""
        if not self.metrics.is_file():
            return [], []
        with self.metrics.open("rb") as fh:
            fh.seek(0, os.SEEK_END)
            size = fh.tell()
            if size != self.last_size:
                self.last_size = size
                self.last_metric_time = time.time()
            fh.seek(max(0, size - 8 * 1024 * 1024))
            text = fh.read().decode("utf-8", errors="ignore")
        rows = []
        for ln in text.splitlines():
            ln = ln.strip()
            if ln.startswith("{"):
                try:
                    rows.append(json.loads(ln))
                except json.JSONDecodeError:
                    pass
        train = [r for r in rows if "loss/jepa" in r]
        val = [r for r in rows if "val/bpb" in r]

        def segment(rs):
            cut = 0
            for i in range(1, len(rs)):
                if num(rs[i], "step", 0) <= num(rs[i - 1], "step", 0):
                    cut = i
            return rs[cut:]
        train = segment(train)
        if train:
            first = num(train[0], "step", 0)
            val = [r for r in segment(val) if num(r, "step", 0) >= first]
        return train, val

    def facts(self) -> Facts:
        f = Facts(now=time.time(), last_metric_time=self.last_metric_time, start_time=self.start_time)
        f.alive = bool(self.sh(f"pgrep -x {self.proc_name} || true"))
        if self.train_log.is_file():
            f.guard_hits = self.sh(f"tail -n 40 '{self.train_log}'").count("[GUARD]")
        try:
            f.disk_free_gb = shutil.disk_usage(self.root).free / 1e9
        except OSError:
            pass
        q = self.sh("nvidia-smi --query-gpu=utilization.gpu,temperature.gpu --format=csv,noheader,nounits")
        if q:
            try:
                u, t = [float(x) for x in q.splitlines()[0].split(",")]
                self.gpu_util = (self.gpu_util + [u])[-10:]
                f.gpu_temp = t
            except ValueError:
                pass
        f.gpu_util = list(self.gpu_util)
        best = -1
        if self.ckpt_dir.is_dir():
            for p in self.ckpt_dir.glob("jepa_step*.bin"):
                try:
                    best = max(best, int(p.stem.replace("jepa_step", "")))
                except ValueError:
                    pass
        f.last_ckpt_step = best
        try:
            f.dec_ckpt_lag_sec = (self.ckpt_dir / "jepa_latest.bin").stat().st_mtime - (self.ckpt_dir / "dfm_dec_latest.bin").stat().st_mtime
        except OSError:
            pass
        return f

    def launch(self) -> None:
        if self.dry:
            self.log("(dry-run) would launch the trainer")
            return
        self.sh("tmux kill-session -t jepa 2>/dev/null || true")
        self.sh(f"tmux new-session -d -s jepa \"cd '{self.root}' && {self.launch_cmd} 2>&1 | tee -a '{self.train_log}'\"")
        self.start_time = time.time()
        self.log(f"launched: {self.launch_cmd}")

    def stop_trainer(self, reason: str) -> None:
        """SIGINT lets the trainer save its checkpoints (preemption handler), then exit."""
        if self.dry:
            self.log(f"(dry-run) would stop the trainer: {reason}")
            return
        self.sh(f"pkill -INT -x {self.proc_name} || true")
        for _ in range(60):
            time.sleep(5)
            if not self.sh(f"pgrep -x {self.proc_name} || true"):
                break
        else:
            self.log("trainer ignored SIGINT for 300 s, killing")
            self.sh(f"pkill -9 -x {self.proc_name} || true")
        self.sh("tmux kill-session -t jepa 2>/dev/null || true")

    def halt(self, fd: Finding) -> None:
        # Owner rule: the GPU is billed per hour, so the watchdog never stops a run. A STOP-level finding is a loud
        # alert only (re-sent at most every rate-limit window); the owner / Claude decides what to do.
        self.alert(fd)
        self.log(f"STOP-level finding '{fd.rule}' -- alert only, the run keeps going (watchdog never stops a run)")

    def restart(self, fd: Finding) -> None:
        now = time.time()
        self.restarts = [t for t in self.restarts if now - t < self.lim.restart_window_sec]
        if len(self.restarts) >= self.lim.max_restarts:
            # Never give up: keep relaunching, but say loudly that restarts are not fixing it.
            self.alert(Finding(fd.rule + "_repeated", STOP, f"{fd.msg} -- {len(self.restarts)} restarts in the last {self.lim.restart_window_sec / 3600:.0f} h; relaunching again"), force=True)
        self.restarts.append(now)
        self.alert(fd, force=True)
        self.stop_trainer(fd.msg)
        self.launch()  # resumes from *_latest, written only after clean steps; no config is changed

    def save_state(self, findings: list[Finding], train, val) -> None:
        st = {
            "time": time.time(),
            "step": num(train[-1], "step", 0) if train else 0,
            "last_val_step": num(val[-1], "step", 0) if val else None,
            "findings": [asdict(x) for x in findings],
            "restarts_recent": len(self.restarts),
            "stopped": self.stop_file.is_file(),
        }
        tmp = self.state_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(st, indent=2))
        tmp.replace(self.state_file)

    def run(self) -> None:
        self.log(f"started: root={self.root} poll={self.poll}s dry_run={self.dry}")
        if not self.sh(f"pgrep -x {self.proc_name} || true") and not self.stop_file.is_file():
            self.launch()
        while True:
            try:
                train, val = self.read_rows()
                f = self.facts()
                findings = evaluate(train, val, f, self.lim)
                self.save_state(findings, train, val)
                if self.stop_file.is_file():
                    # Manual off-switch only (the watchdog never writes this file): no relaunches, trainer untouched.
                    for x in findings:
                        self.alert(x)
                else:
                    stops = [x for x in findings if x.severity == STOP]
                    restarts = [x for x in findings if x.severity == RESTART]
                    if stops:
                        for x in stops[1:]:
                            self.alert(x)  # rate-limited: the run keeps going, so STOP findings repeat every poll
                        self.halt(stops[0])
                    if restarts:  # STOP findings are alert-only now, so they must never block a relaunch
                        self.restart(restarts[0])
                    for x in findings:
                        if x.severity in (WARN, INFO):
                            self.alert(x)
            except Exception as e:
                self.log(f"loop exception (non-fatal): {e!r}")
            time.sleep(self.poll)


# ----------------------------------------------------------------------------------------------------------------
# Self-test: each rule must fire on a synthetic run built to trip it, and a healthy run must raise nothing.
# ----------------------------------------------------------------------------------------------------------------


def synth(n_steps=20000, **over):
    """A healthy-looking run; `over` maps a metric key to a function(step) -> value that replaces it."""
    train, val = [], []
    for s in range(10, n_steps + 1, 10):
        p = s / n_steps
        r = {
            "step": s, "loss/jepa": 0.30 - 0.15 * p, "diag/copy_loss": 0.45, "diag/gap_n128": 0.10 + 0.05 * p,
            "diag/gap_n512": 0.12, "diag/pairs_valid_frac": 0.85, "dec/bpb_train": 2.5 - 1.2 * p,
            "dec/sel_bpb_train": 2.3 - 1.2 * p, "perf/gpu_ms_total": 2000.0, "data/stream_mb": 8192.0,
            "router/compression_ratio": 6.0, "router/trunc_frac_online": 0.0, "opt/grad_norm": 1.5, "opt/nonfinite": 0,
            "opt/jepa_step_ok": 1, "opt/dec_step_ok": 1, "opt/lr_muon": 0.01, "sys/vram_used_gb": 20.0,
            "cfg/dec_grad_weight": 0.0, "cfg/lr_mult": 1.0, "cfg/ema_decay": 0.992,
        }
        for k, fn in over.items():
            if not k.startswith(("val/", "collapse/", "sens/")):
                r[k] = fn(s)
        train.append(r)
        if s % 250 == 0:
            v = {
                "step": s, "val/bpb": 2.6 - 1.3 * p, "val/bpb_zero": 4.6, "val/forecast_gain": 2.0 - 1.3 * p + 0.6,
                "val/span_bpb": 2.55 - 1.2 * p, "val/jepa_loss": 0.31 - 0.15 * p, "val/jepa_docswap": 0.45, "val/copy_loss": 0.46,
                "collapse/tgt_std_mean": 0.9, "collapse/eff_rank": 60.0, "collapse/xwin_cos": 0.2,
                "sens/ratio": 0.6, "sens/pre_splice_maxdiff": 0.0,
                "abl/zero_zero": 4.64, "abl/s_zero": 4.40,
            }
            for k, fn in over.items():
                if k.startswith(("val/", "collapse/", "sens/")):
                    v[k] = fn(s)
            val.append(v)
    return train, val


def selftest() -> int:
    lim = Limits()
    healthy_facts = lambda tr: Facts(now=1000.0, alive=True, last_metric_time=999.0, start_time=0.0, disk_free_gb=100.0,
                                     gpu_util=[95, 96, 97], gpu_temp=70.0, last_ckpt_step=(num(tr[-1], "step", 0) // 500) * 500 if tr else -1)
    cases = [
        ("healthy", {}, None, None),
        ("causality_leak", {"sens/pre_splice_maxdiff": lambda s: 0.02 if s > 5000 else 0.0}, "causality_leak", None),
        ("bpb_too_good", {"val/bpb": lambda s: 0.2}, "bpb_too_good", None),
        ("zero_input_leak", {"val/bpb_zero": lambda s: 1.2}, "zero_input_leak", None),
        ("collapse_rank", {"collapse/eff_rank": lambda s: 60.0 if s < 8000 else 2.0}, "collapse_rank", None),
        ("collapse_rank_rel", {"collapse/eff_rank": lambda s: 60.0 if s < 8000 else 5.0}, "collapse_rank_rel", None),
        ("collapse_std", {"collapse/tgt_std_mean": lambda s: 0.9 if s < 8000 else 0.05}, "collapse_std", None),
        ("collapse_similar", {"collapse/xwin_cos": lambda s: 0.2 if s < 8000 else 0.95}, "collapse_similar", None),
        ("stale_state", {"sens/ratio": lambda s: 0.6 if s < 8000 else 0.01}, "stale_state", None),
        ("trivial_targets", {"loss/jepa": lambda s: 0.001, "diag/copy_loss": lambda s: 0.001}, "trivial_targets", None),
        ("no_better_than_copy", {"diag/gap_n128": lambda s: -0.01, "diag/gap_n512": lambda s: -0.02}, "no_better_than_copy", None),
        ("no_forecast_gain", {"val/forecast_gain": lambda s: 0.01}, "no_forecast_gain", None),
        ("plateau", {"val/bpb": lambda s: 2.0 - 0.6 * min(s, 8000) / 8000}, "plateau", None),
        ("diverging", {"val/bpb": lambda s: 1.5 if s < 15000 else 2.2}, "diverging", None),
        ("router_drift", {"router/compression_ratio": lambda s: 15.0}, "router_drift", None),
        ("few_pairs", {"diag/pairs_valid_frac": lambda s: 0.05}, "few_pairs", None),
        ("schema_train", {"diag/gap_n128": None}, "schema_train", None),
        ("nonfinite", {"loss/jepa": lambda s: float("nan") if s == 20000 else 0.2}, "nonfinite", None),
        ("skipped_steps", {"opt/jepa_step_ok": lambda s: 0 if s > 19950 else 1}, "skipped_steps", None),
        ("success", {"val/bpb": lambda s: 2.5 - 1.65 * s / 20000}, "success", None),
        ("switch_rule", {"val/bpb": lambda s: 1.9 - 0.2 * s / 20000 if s < 19000 else 1.7 + (s - 19000) * 1e-6}, "switch_rule", None),
        ("config_changed", {"cfg/lr_mult": lambda s: 1.0 if s < 20000 else 0.5}, "config_changed", None),
        ("ignores_document", {"val/jepa_docswap": lambda s: 0.31 - 0.15 * s / 20000 + 0.001}, "ignores_document", None),
        ("gap_regress", {"diag/gap_n128": lambda s: 0.10 if s < 19000 else 0.02}, "gap_regress", None),
        ("margin_falling", {"loss/jepa": lambda s: 0.30 - 0.15 * s / 20000 if s < 19000 else 0.30}, "margin_falling", None),
        ("target_drift_ok", {"loss/jepa": lambda s: 0.30 - 0.15 * s / 20000 if s < 19000 else 0.30,
                             "diag/copy_loss": lambda s: 0.45 if s < 19000 else 0.45 + 0.30 - (0.30 - 0.15 * 19000 / 20000)}, None, None),
        ("dec_grad_nonzero", {"cfg/dec_grad_weight": lambda s: 0.1}, "dec_grad_nonzero", None),
        ("init_target_leak", {"loss/jepa": lambda s: 0.35, "diag/copy_loss": lambda s: 0.98}, "init_target_leak", None),
        ("train_val_jepa_leak", {"loss/jepa": lambda s: 0.35, "val/jepa_loss": lambda s: 0.98}, "train_val_jepa_leak", None),
        ("grad_starved", {"opt/grad_norm": lambda s: 0.08, "loss/jepa": lambda s: 0.60, "diag/copy_loss": lambda s: 0.75}, "grad_starved", None),
        ("jepa_flatline", {"loss/jepa": lambda s: 0.60, "val/jepa_loss": lambda s: 0.61, "diag/copy_loss": lambda s: 0.75}, "jepa_flatline", None),
        ("sel_bpb_inverted", {"dec/sel_bpb_train": lambda s: 3.0}, "sel_bpb_inverted", None),
        ("throughput_drop", {"perf/gpu_ms_total": lambda s: 2000.0 if s < 19950 else 2800.0}, "throughput_drop", None),
        ("stream_more_data", {"data/stream_mb": lambda s: 4096.0}, "stream_more_data", None),
        ("dead", {}, "dead", {"alive": False}),
        ("hung", {}, "hung", {"last_metric_time": 0.0, "now": 5000.0}),
        ("guard_skips", {}, "guard_skips", {"guard_hits": 7}),
        ("disk_full", {}, "disk_full", {"disk_free_gb": 1.0}),
        ("gpu_idle", {}, "gpu_idle", {"gpu_util": [3, 2, 4]}),
    ]
    fails = 0
    for name, over, expect, fact_over in cases:
        if name == "schema_train":
            tr, va = synth()
            for r in tr:
                r.pop("diag/gap_n128")
        else:
            tr, va = synth(**{k: v for k, v in over.items() if v is not None})
        f = healthy_facts(tr)
        for k, v in (fact_over or {}).items():
            setattr(f, k, v)
        got = evaluate(tr, va, f, lim)
        rules = {x.rule for x in got}
        if expect is None:
            ok = not got
        else:
            ok = expect in rules
        fails += 0 if ok else 1
        print(f"{'ok  ' if ok else 'FAIL'} {name:22s} -> {sorted(rules) if rules else 'no findings'}")
    # router warm-up: pairs near 0 until step 100 (seen on the 3090), healthy after -> must not stop the run
    tr, _ = synth(n_steps=400, **{"diag/pairs_valid_frac": lambda s: 0.01 if s <= 100 else 0.5})
    got = {x.rule for x in evaluate(tr, [], healthy_facts(tr), lim)}
    ok = "few_pairs" not in got and "few_pairs_warn" not in got
    fails += 0 if ok else 1
    print(f"{'ok  ' if ok else 'FAIL'} {'pairs_warmup_grace':22s} -> {sorted(got)}")
    # no validation at all
    tr, _ = synth(n_steps=2000)
    got = {x.rule for x in evaluate(tr, [], healthy_facts(tr), lim)}
    ok = "no_val" in got
    fails += 0 if ok else 1
    print(f"{'ok  ' if ok else 'FAIL'} {'no_val':22s} -> {sorted(got)}")
    print("\nSELFTEST " + ("PASSED" if fails == 0 else f"FAILED ({fails})"))
    return 1 if fails else 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--metrics", default="metrics.jsonl")
    ap.add_argument("--train-log", default="train_live.log")
    ap.add_argument("--ckpt-dir", default="checkpoints_zig")
    ap.add_argument("--proc-name", default="jepa_train")
    ap.add_argument("--launch-cmd", default=(
        "./zig-out/bin/jepa_train --stage jepa --preset 190m --train-bin fineweb_train.bin "
        "--val-bin fineweb_val.bin --steps 100000 --bs 16 --grad-accum 8 --no-gdrive"))
    ap.add_argument("--poll", type=float, default=30.0)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    wd = Watchdog(a)
    if a.report:
        train, val = wd.read_rows()
        f = wd.facts()
        f.last_metric_time = wd.last_metric_time
        fs = evaluate(train, val, f, wd.lim)
        print(f"step {num(train[-1], 'step', 0) if train else '-'} | last val step {num(val[-1], 'step', 0) if val else '-'} | {len(fs)} findings")
        for x in fs:
            print(f"  [{x.severity.upper():7s}] {x.rule}: {x.msg}")
        return 0
    wd.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
