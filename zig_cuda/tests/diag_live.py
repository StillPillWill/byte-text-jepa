"""Live collapse monitor: as each diag dump lands, print one line of representation stats per tracked layer.
Single-threaded and light: run it next to the trainer with  nice -n 19 env OMP_NUM_THREADS=1 python3 diag_live.py diag
cols per layer: mean_frac (1 = all rows same vector) / xwin (cos between different windows) / erank (of centred rows)
"""
import glob, os, re, sys, time
import numpy as np

d = sys.argv[1]
B, K, D, Db, L, CS, BS = 16, 416, 768, 256, 2048, 8, 32
kc, kb = len(range(0, K, CS)), len(range(0, L, BS))
TRACK = [("b", 0), ("b", 2), ("o", 0), ("o", 4), ("o", 8), ("o", 12), ("o", 16), ("O", -1), ("e", 0), ("e", 16), ("E", -1)]


def load(st, name, dt=np.float32):
    p = os.path.join(d, f"s{st:06d}_{name}")
    return np.fromfile(p, dtype=dt) if os.path.exists(p) else None


def stats(X, win):
    X = X.astype(np.float64)
    n = np.linalg.norm(X, axis=1)
    m = X.mean(0)
    mf = (m @ m) / np.mean(n * n)
    U = X / (n[:, None] + 1e-12)
    C = U @ U.T
    xw = C[win[:, None] != win[None, :]].mean()
    s = np.linalg.svd(X - m, compute_uv=False)
    p = s / s.sum()
    p = p[p > 0]
    return mf, xw, np.exp(-(p * np.log(p)).sum())


def ready(st):  # the last file of a dump step
    return os.path.exists(os.path.join(d, f"s{st:06d}_dpred.f32"))


win_c, win_b = np.repeat(np.arange(B), kc), np.repeat(np.arange(B), kb)
print("step  loss  copy  pairs | " + " | ".join(f"{t}{l if l >= 0 else ''}" for t, l in TRACK), flush=True)
done = set()
while True:
    steps = sorted({int(m.group(1)) for p in glob.glob(os.path.join(d, "s*_dpred.f32")) if (m := re.search(r"s(\d+)_", p))})
    for st in steps:
        if st in done or not ready(st):
            continue
        done.add(st)
        cells = []
        for t, l in TRACK:
            if t in "bB":
                x = load(st, f"{t}{l:02d}.f32")
                X, w = x.reshape(B * kb, Db), win_b
            else:
                x = load(st, f"{t}{l:02d}.f32") if l >= 0 else load(st, f"{t}_state.f32")
                vm = load(st, f"{'O' if t in 'oO' else 'E'}_valid.u8", np.uint8).reshape(B, K)[:, ::CS].reshape(-1).astype(bool)
                X, w = x.reshape(B * kc, D)[vm], win_c[vm]
            mf, xw, er = stats(X, w)
            cells.append(f"{mf:.2f}/{xw:.2f}/{er:5.1f}")
        pv = load(st, "pair_valid.u8", np.uint8).astype(bool)
        P = pv.size
        pred, y, yc = (load(st, n).reshape(P, D) for n in ("pred.f32", "ytgt.f32", "ycopy.f32"))
        ln = lambda v: (v - v.mean(-1, keepdims=True)) / (v.std(-1, keepdims=True) + 1e-5)
        loss = (1 - (ln(pred) * ln(y)).mean(-1))[pv].mean() if pv.any() else np.nan
        cv = load(st, "pair_copy_valid.u8", np.uint8).astype(bool) & pv
        closs = (1 - (ln(yc) * ln(y)).mean(-1))[cv].mean() if cv.any() else np.nan
        print(f"{st:4d} {loss:.3f} {closs:.3f} {pv.mean():.2f} | " + " | ".join(cells), flush=True)
    time.sleep(10)
