"""Offline analysis of --diag-dir dumps: where and how the representation collapses, step by step.

usage: python3 diag_analyze.py DIAG_DIR [--B 16 --L 2048 --K 416 --D 768 --Db 256]

Per dump step and per layer (online 'o', EMA 'e', bytes 'b'/'B', final states O/E) on valid rows:
  mean_frac  ||mean row||^2 / mean ||row||^2   (1.0 = every row is the same vector up to noise)
  xwin       mean cosine between rows of DIFFERENT windows
  inwin      mean cosine between rows of the SAME window (different positions)
  erank      effective rank of the centred rows (exp entropy of normalised singular values)
  norm       mean row L2 norm
Pairs: loss = 1 - cos(LN pred, LN y), copy loss, and how much of y / dpred lies along the batch-mean direction.
Weights (w/g/wpost/ema dumps): per-tensor |w|, |g|, |update|/|w|, |ema - w|/|w|, summed per group.
"""
import argparse, glob, os, re, sys
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("dir")
ap.add_argument("--B", type=int, default=16)
ap.add_argument("--L", type=int, default=2048)
ap.add_argument("--K", type=int, default=416)
ap.add_argument("--D", type=int, default=768)
ap.add_argument("--Db", type=int, default=256)
ap.add_argument("--byte-stride", type=int, default=32)
ap.add_argument("--chunk-stride", type=int, default=8)
ap.add_argument("--weights", action="store_true", help="also analyse weight dumps (slow)")
a = ap.parse_args()
B, L, K, D, Db = a.B, a.L, a.K, a.D, a.Db
kb = len(range(0, L, a.byte_stride))
kc = len(range(0, K, a.chunk_stride))


def f(step, name, dtype=np.float32):
    p = os.path.join(a.dir, f"s{step:06d}_{name}")
    return np.fromfile(p, dtype=dtype) if os.path.exists(p) else None


def ln(x):
    x = x - x.mean(-1, keepdims=True)
    return x / (np.sqrt((x * x).mean(-1, keepdims=True)) + 1e-5)


def stats(X, win):
    """X: rows x dim (valid rows only), win: window id per row."""
    X = X.astype(np.float64)
    n = np.linalg.norm(X, axis=1)
    m = X.mean(0)
    mean_frac = float((m @ m) / np.mean(n * n))
    U = X / (n[:, None] + 1e-12)
    C = U @ U.T
    same = win[:, None] == win[None, :]
    np.fill_diagonal(same, False)
    diff = win[:, None] != win[None, :]
    xwin = float(C[diff].mean()) if diff.any() else float("nan")
    inwin = float(C[same].mean()) if same.any() else float("nan")
    Xc = X - m
    s = np.linalg.svd(Xc, compute_uv=False)
    p = s / s.sum()
    p = p[p > 0]
    erank = float(np.exp(-(p * np.log(p)).sum()))
    return mean_frac, xwin, inwin, erank, float(n.mean())


steps = sorted({int(m.group(1)) for p in glob.glob(os.path.join(a.dir, "s*_bytes.u8")) if (m := re.search(r"s(\d+)_", p))})
if not steps:
    sys.exit("no dumps found")

win_c = np.repeat(np.arange(B), kc)
win_b = np.repeat(np.arange(B), kb)


def valid_rows(step, tag):
    v = f(step, f"{'O' if tag in 'oO' else 'E'}_valid.u8", np.uint8)
    return v.reshape(B, K)[:, ::a.chunk_stride].reshape(-1).astype(bool)


print("=== per-layer representation stats (mean_frac / xwin / inwin / erank / norm) ===")
for tag, nl_ in (("b", 3), ("B", 3), ("o", 17), ("e", 17)):
    print(f"\n--- tag {tag} ({ {'b':'online bytes','B':'EMA bytes','o':'online backbone','e':'EMA backbone'}[tag] }) ---")
    print("step  " + " ".join(f"{'L'+str(l):>26}" for l in range(nl_)))
    for st in steps:
        cells = []
        for l in range(nl_):
            x = f(st, f"{tag}{l:02d}.f32")
            if x is None:
                cells.append(f"{'-':>26}")
                continue
            if tag in "bB":
                X = x.reshape(B * kb, Db)
                w = win_b
            else:
                X = x.reshape(B * kc, D)
                vm = valid_rows(st, tag)
                X, w = X[vm], win_c[vm]
            mf, xw, iw, er, nn = stats(X, w)
            cells.append(f"{mf:5.2f}/{xw:5.2f}/{iw:5.2f}/{er:5.1f}/{nn:5.1f}".rjust(26))
        print(f"{st:5d} " + " ".join(cells))

print("\n=== final states (after final RMSNorm) and pairs ===")
print(" step | O: mean_frac xwin erank | E: mean_frac xwin erank | loss  copy  | y: mean_frac  | dpred along mean(y) | pairs")
for st in steps:
    row = []
    for t in ("O", "E"):
        x = f(st, f"{t}_state.f32")
        vm = valid_rows(st, t)
        X = x.reshape(B * kc, D)[vm]
        mf, xw, iw, er, nn = stats(X, win_c[vm])
        row.append(f"{mf:5.2f} {xw:5.2f} {er:6.1f}")
    pv = f(st, "pair_valid.u8", np.uint8).astype(bool)
    cv = f(st, "pair_copy_valid.u8", np.uint8).astype(bool)
    P = pv.size
    pred = f(st, "pred.f32").reshape(P, D)
    y = f(st, "ytgt.f32").reshape(P, D)
    yc = f(st, "ycopy.f32").reshape(P, D)
    dp = f(st, "dpred.f32").reshape(P, D)
    cosl = lambda u, v: (ln(u) * ln(v)).mean(-1)
    loss = float((1 - cosl(pred, y))[pv].mean()) if pv.any() else float("nan")
    closs = float((1 - cosl(yc, y))[cv & pv].mean()) if (cv & pv).any() else float("nan")
    Y = ln(y[pv]).astype(np.float64)
    ym = Y.mean(0)
    y_mf = float(ym @ ym / np.mean((Y * Y).sum(1)))
    G = dp[pv].astype(np.float64)
    u = ym / (np.linalg.norm(ym) + 1e-12)
    g_along = float(np.mean(((G @ u) ** 2) / ((G * G).sum(1) + 1e-30)))
    print(f"{st:5d} | {row[0]} | {row[1]} | {loss:.4f} {closs:.4f} | {y_mf:6.3f}       | {g_along:6.3f}              | {pv.mean():.2f}")

if a.weights:
    mp = os.path.join(a.dir, "map.txt")
    ents = []
    for line in open(mp):
        if line.startswith("#"):
            continue
        nm, wo, go, n = line.split()
        ents.append((nm, int(wo), int(go), int(n)))

    def grp(nm):
        m = re.match(r"(byte\d|layer\d\d|router_[qk]|chunk_proj|final_norm|horizon_\w+|emb_table)", nm)
        return m.group(1) if m else nm

    wsteps = sorted({int(m.group(1)) for p in glob.glob(os.path.join(a.dir, "s*_w.bin")) if (m := re.search(r"s(\d+)_", p))})
    print("\n=== weights per group: |g|, |update|/|w|, |ema-w|/|w| ===")
    for st in wsteps:
        w = f(st, "w.bin"); g = f(st, "g.bin"); wp = f(st, "wpost.bin"); e = f(st, "ema.bin")
        acc = {}
        for nm, wo, go, n in ents:
            ws = w[wo // 4: wo // 4 + n].astype(np.float64)
            gs = g[go // 4: go // 4 + n].astype(np.float64) if go >= 0 else np.zeros(1)
            us = wp[wo // 4: wo // 4 + n].astype(np.float64) - ws
            es = e[wo // 4: wo // 4 + n].astype(np.float64) - ws
            k = grp(nm)
            a0 = acc.setdefault(k, np.zeros(4))
            a0 += [ws @ ws, gs @ gs, us @ us, es @ es]
        gtot = np.sqrt(sum(v[1] for v in acc.values()))
        print(f"\nstep {st}: total |g| = {gtot:.4g}")
        for k, v in acc.items():
            print(f"  {k:14s} |w|={np.sqrt(v[0]):9.3f} |g|={np.sqrt(v[1]):10.4g} ({v[1] / max(gtot**2, 1e-30):5.1%})  upd/w={np.sqrt(v[2] / v[0]):.2e}  ema-w/w={np.sqrt(v[3] / v[0]):.3f}")
