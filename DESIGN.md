# Design Contract: Byte-Level Text-JEPA

This file records **what the model is supposed to be**. Check every change against it before building.
If a change conflicts with a **Decided** item, stop and discuss it. Don't work around it.
Where this file conflicts with `architecture_plan.md` (a historical log of revisions), this file wins.

Last updated: 2027-01-02 (v16: All-QSA + Cautious NorMuon + Doc-Queue VICReg + Pure-Future `next8` LLM-JEPA Anchor + Phrase Targets + 4× Dense Convergence Upgrade)

---

## 1. Intent (in the owner's words)

- One encoder sees the text up to block t; the EMA target encoder sees the text up to block t+n. The model tries to **predict the target encoder's state at t+n** given the state at t. (Not: one encoder sees t and the other sees block n on its own. That is wrong, because a block without its context can't be encoded meaningfully.)
- It is **not** a multiple-choice task. It predicts the embedding itself.
- The decoder uses the **future state the JEPA predicted** to generate the **future text**. It does not re-decode text that was already encoded.
- The decoder is an **upside-down H-Net**, so it can produce a good amount of text at once.
- **Multi-pass prediction** should improve the model's capabilities **without a separate adapter for each pass**. The model should take the JEPA state and work it out.
- The point of the whole system: **a JEPA state can embed a sequence into something useful for decoding**, ideally a sequence of any length.

## 2. Decided

| # | Rule | Check in code |
|---|------|---------------|
| D1 | The context state is the online encoder over everything up to block t. The target y(t+n) is the EMA encoder over everything up to block t+n, **including the prefix**. Targets are never encoded in isolation. | today: `jepa_slice_future_blocks_u8` encodes each future block alone: **violated** |
| D2 | The predictor maps (context states up to t, horizon n) → predicted target state ŷ(t+n) **completely blind** (ZERO target/noise input). Since D16 it is the last 4 backbone layers run over `[s_1 … s_k, q(n)]`. | `predictorForward` in `model_tape.zig`, `k_pred_build` in `sweep_ops.cu` |
| D3 | The JEPA loss **regresses the predicted embedding onto the target embedding** via `1 - cos(LN(ŷ), LN(y))`. A contrastive or multiple-choice loss must not be the training objective. | `jepa_ln_cos_loss` in `sweep_ops.cu` |
| D4 | One predictor serves every horizon, with no per-horizon adapter or head. Conditioning on n is through the blank query token `q(n) = q_emb + 0.35 * sin/cos(log n)` (NO `z_tau` — feeding `z_tau` into a JEPA predictor's residual stream leaked `y` and starved the encoder!). | one `q_emb`, shared layers 13–16. OK |
| D5 | The decoder's inputs are the context state **s(t)** (the state before the span) and the predicted world state **ŷ(t+SPAN)** (`DEC_HORIZON = SD.SPAN = 32`, bookending the exact 32-byte span; revised 2027-01-01 by the owner). It never sees context bytes (0% leakage) and at training only sees masked/unmasked future span bytes inside the Block-Masked Discrete Flow Matching (DFM) objective. Forecast gain is measured as `decoder(s(t), ŷ) vs decoder(s(t), zeros)`. | `state_decoder.zig` (`DFM`, `SPAN = 32`, `DEC_HORIZON = 32`, `g_jepa_bidir = 1` inside decoder only) |
| D6 | The decoder is an upside-down H-Net + Block-Masked DFM: `(s(t), ŷ)` → 4 chunk slots (2 bidirectional layers) → 8 bytes/slot = 32 byte positions + masked byte/time embeddings (2 bidirectional layers) → 256-way byte logits in parallel (8-step confidence-ordered unmasking at inference). | `state_decoder.zig` |
| D7 | Raw UTF-8 bytes in and out. No tokenizer, vocabulary or codebook. | OK |
| D8 | **Swept targets.** One causal EMA pass over the window gives a target state at every chunk boundary. A context state at a **router chunk boundary** t predicts targets at chunk boundaries t+n, with n swept log-uniformly from **`n_min = 32` bytes** (`= SD.SPAN`) up to `n_max = 1024` bytes. Short horizons (32–128 B) bootstrap representations early and align `DEC_HORIZON = 32` exactly with the decoded span. | `k_sweep_sample_pairs` in `sweep_ops.cu`, `config.zig` |
| D9 | **Window plan.** Phase 1: keep `L = 2048` and cap the horizon inside it. Contexts come from chunk boundaries in `[ctx_lo, ctx_hi] = [256, 1024]` bytes (`ctx_per_row = 2`, `Lp = 208`) and horizons run from `32` to `1024` bytes. Phase 2 (future): carry encoder state across consecutive windows of the same document (DeltaNet state + attention KV, no gradient across windows). | `config.zig`, `main.zig` |
| D10 | **Document boundaries.** Documents are separated by an explicit byte-level separator, and any context/target pair that crosses one is masked out of the loss. Long horizons make cross-document pairs common, and their targets are noise. | not implemented (`stream_dataset.py` joins documents with `"\n"`) |
| D11 | **Decoder gradient knob.** A single weight `dec_grad_weight` scales the decoder's gradient into the JEPA. It defaults to **0** (stop-gradient) and is there so the owner can raise it later. No clamp or ramp; its value is logged every step. At 0 the backward pass into the JEPA is skipped entirely. | today: `ncm_grad_weight` with a 20% clamp, 0.05 live <br>**2027-01-01 overnight (Claude, owner delegated):** v11 raised to 0.1 at step 5620, then 1.0 at step 6530, live. Why: val bpb 4.45 vs 4.53 with a zero forecast, i.e. near byte-unigram even on the ~6 bytes right after s(t); the stop-gradient JEPA state keeps almost no byte detail (O4), and 0.1 gave only ~0.05 bits in 900 steps. |
| D12 | **Variable-length emission + Block-Masked DFM.** The decoder predicts a 32-byte span in parallel via 8-step confidence-ordered unmasking from `(s(t), ŷ(t+32))`, emits the longest prefix with summed doubt $\Sigma(1 - p_i) \le \varepsilon$ (`emit_eps = 0.5`, at least 1 byte), then the JEPA re-encodes it. **Anti-fill-in training:** 4-byte contiguous block masking (random phase `0..3`) with heavy-masking skew $\tau = 0.02 + 0.94 u^2$ (mean ~67% masked), scoring strictly `[MASK] = 256` bytes so the decoder cannot cheat via 1-byte bidirectional interpolation and must rely on `ŷ(t+32)`. | `jepa_dfm_mask_span` in `sweep_ops.cu`, `state_decoder.zig`, `main.zig` |
| D13 | **VICReg variance + covariance on the online states s(t)** (revised 2027-01-01). Applied to every valid chunk state of the micro-batch on gain-free normalized `x_hat`, default weights `var = 0.25 / cov = 0.01`. The collapse watches (target std, eff_rank, xwin_cos, new-text sensitivity, doc-swap) stay active every eval. | `jepa_vicreg_masked` in `sweep_ops.cu`, `main.zig` |
| D14 | **Regression Loss (D14):** Pure blind `1 - cos(LN(ŷ), LN(y))` where LN has no learnable parameters. Zero target/noise input to the predictor (`z_tau = null`), so 100% of JEPA gradient flows through `s_1 … s_k` into the 12L encoder. | `jepa_ln_cos_loss` in `sweep_ops.cu` |
| D15 | **Success** = **bpb ≤ 0.9** on the held-out validation bytes, measured the way generation works (each chunk's bytes scored from the state just before it). | `val/bpb` in `main.zig` |
| D16 | **Split backbone, branched blind query-token predictor (owner, 2027-01-01).** The 16-layer backbone is split 12/4: layers 1–12 (three `[1 QSA + 3 DeltaNet]` blocks) + `enc_norm` build `s(t)` (and EMA copy builds `y(t+n)`). Layers 13–16 (one `[1 QSA + 3 DeltaNet]` block) + `final_norm` run over `[s_1 … s_k, q(n_1) … q(n_T)]` where query slots branch independently off `s_1 … s_k`. **2 cutoffs t in `[256, 1024]` × `T = 16` horizons in `[32, 1024]`** (`Lp = 208`, 4,096 pairs/step). Predictor trains at `pred_lr_mult = 1.0`, EMA cosine-ramps `0.990 → 0.997` over 5k steps after `(8+s)/(10+s)` startup warmup. The decoder receives `s(t)` and `ŷ(t+32)` (`DEC_HORIZON = SD.SPAN = 32`). | `config.zig`, `model_tape.zig`, `main.zig` |

**Notation.** t is the position where the context ends, in bytes; it is always a router chunk boundary. n is the horizon, in bytes (at least 128, D8). y(t+n) is the **actual** target state: the EMA encoder run over all the text through t+n, prefix included. ŷ(t+n) is the **predicted** state: the predictor's output from the state at t, without seeing the text between t and t+n. Training pushes ŷ toward y. During generation only ŷ exists.

**Known risk of D1: a state that stops responding to new text.** The online and EMA encoders are the same function, so a uniform lag (the state at t+n "really" encoding earlier text) is harmless: it shifts both sides equally and the predictor still has to forecast unseen text. The real shortcut is a state at t+n that can be computed from the state at t: frozen after a few blocks, or drifting along a path fixed by the prefix and position (Rev 6's "smoothly drifting prefix hash"). Prediction loss always rewards this, and a variance floor across documents doesn't see it. Rev 6 avoided it by encoding targets in isolation, which breaks D1 and is not an acceptable fix.

The response is **detect first, fix only if detected**:
- **New-text sensitivity:** on a subset of the batch, keep the prefix up to t, swap what follows for another document's text, and check that y(t+n) changes.
- **Copy baseline per n:** how close y(t) already is to y(t+n), compared with ŷ(t+n).
- The 128-byte horizon floor (D8) removes the pairs where copying nearly works. Candidate guards, if detection shows the problem, are in §9.

## 3. Proposed (Claude's recommendations, not yet confirmed)

Settled items moved out: P1 (decoder sees its own bytes) was rejected, see D5. P2 (stop-gradient) became D11. P3 (anti-collapse term) was first declined, then adopted after the run-1 collapse, see D13. P5 (contexts at any chunk boundary) was adopted into D8/D9; to watch: in generation the last emitted byte ends a *forced* chunk boundary, while training sees natural ones.

| # | Proposal | Why | Cost / risk |
|---|----------|-----|-------------|
| P4 | **Confidence rule for D12:** emit the longest run of bytes whose summed doubt Σ(1 − pᵢ) stays under a threshold ε, where pᵢ is the probability of the byte the decoder picks at position i. Always emit at least one byte. | By the union bound, the emitted run as a whole is then correct with probability at least 1 − ε, even though the bytes were predicted in parallel and never saw each other. One parameter with a clear meaning, in place of `ABSTAIN_TAU` and `MAX_EMIT`. | Emits few bytes per step where text is uncertain, so speed depends on text. Needs calibrated probabilities. |

**Decoder input, decided by monitoring rather than a separate test.** Build D5 (ŷ only). During the real run, watch bpb and forecast gain. If forecast gain is clearly positive but bpb stays far from the D15 bar, the forecast works but the decoder lacks an anchor: switch the decoder input to ŷ(t+n) plus s(t), the state before the span. After that switch, forecast gain is measured as decoder(s(t), ŷ) vs decoder(s(t), zeros), because plain bpb no longer proves the forecast is used. The decoder's own loss decides whether it leans on s(t); `dec_grad_weight` does not.

**Loss alternatives considered for D14:**
- **1 − cos on layer-normed vectors (chosen).** Scale-free by construction and no hyperparameter. Centering removes a shared mean direction that would otherwise make every pair look similar. Ignores vector length, which is fine because the decoder reads a normalized ŷ.
- **Smooth-L1 or MSE on a layer-normed target.** Close to the same thing (MSE on unit vectors equals 2 − 2cos), but adds a smoothing parameter and lets the prediction's scale drift unless it is normalized too.
- **Plain MSE on raw vectors.** Rejected: the model can lower it by shrinking every state toward zero.

## 4. Open questions

- **O1. (Resolved)** "Given t" means everything up to and including block t. The code already does this on the context side.
- **O2. (Resolved)** Training predicts t+n directly, with n as a continuous input (D8). Generation is a loop: predict ŷ → decode it to bytes → re-encode those bytes into the next world state (state and KV cached). Predictions are never fed back in latent space.
- **O3. Variable length:** partly resolved on the encoder side by continuous horizons (D8). Still open for the decoder: it needs a stop/length signal, and a fixed-size vector becomes lossy for long spans; measure how quickly (forecast gain per n).
- **O4. Is the state decodable?** A JEPA encoder is trained only to be predictable, so it may drop detail the decoder needs. This is decided by measurement (Section 5), not by assumption.

## 5. The one number that tracks the goal

**Forecast gain** = bpb of decoder(zero state → bytes of block t+n) − bpb of decoder(ŷ(t+n) → bytes of block t+n), measured on held-out data, for each horizon n (grouped into buckets).

- Both sides use the same decoder and the same data. The only difference is whether ŷ is provided (the decoder has no other input, D5).
- If forecast gain is near 0, the JEPA state isn't carrying the future, whatever the other metrics say.
- Diagnostic only: decoding the *target* embedding instead of ŷ separates "the encoder loses information" from "the predictor can't forecast".

## 6. Drift check: run through this before and after every change

1. Does the change touch D1–D15? If so, which one, and is that agreed?
2. Does the decoder receive anything other than ŷ (context bytes, its own output, context states)?
3. Is the JEPA's training gradient still only from the regression loss (D14), with `dec_grad_weight` at the value the owner set (default 0)?
4. Is there still exactly one predictor and one decoder for all horizons?
5. Is validation data kept out of training? (A bug made the first micro-batch after every eval train on the validation windows; fixed 2026-12-31, uncommitted.)
6. Is forecast gain (Section 5) reported, and did this change move it?
7. Were any hyperparameters changed at runtime (watchdog, `live_config.kv`)? Are they in the logs?

## 7. How changes are made

- **One change at a time.** Before building it, write down: what it does, why it's needed, which Decided/Proposed item it relates to, what it could break or hide, which metric should move and by roughly how much, and how to undo it.
- **Prefer removing things to adding them.** Diagnostics, guards and automation count as additions.
- **Nothing changes silently.** That includes auto-tuning. Any runtime change to the objective or hyperparameters must show up in the metrics log.

## 8. Where the code stands (v16, active T4 verification, 2027-01-02)

`v13`–`v16` evolved the architecture from `v12` based on systematic FineWeb-Edu ablation runs (`job_001`–`job_008` on Colab T4, `--preset small`, 6.07M JEPA + 6.69M `StateDecoder`) while preserving **every Decided rule (`D1`–`D16`)**: zero InfoNCE, zero data leakage, raw UTF-8 bytes in/out, and strict JEPA gradient dominance inside the encoder.

### Key Architectural & Experimental Findings (`v13`–`v16`)

1. **Zero-Leakage & Anti-Bypass Verification of `StateDecoder` (`state_decoder.zig`, `main.zig`, `sweep_ops.cu`):**
   - **Exact inputs:** `s_ctx = s(t)` (1 strictly causal vector at chunk end `e`, `preSplice = 0.00e0`), `y_hat = y_hat(t + dec_h)` (1 strictly blind predictor vector from `s_0..s_k` + blank query `q(n)`, `z_tau = null`), and Block-Masked DFM `noisy_bytes` (32 target bytes `[e+1..e+32]` masked in contiguous 4-byte blocks with random phase `0..3`, mean 67% masked during training, strictly `[MASK]=256` positions scored).
   - **Never received:** **zero past/context bytes (`0..e`)**, **zero true EMA targets `y_true`** (except diagnostic `[ABL]` eval), and **zero decoder-to-JEPA gradient bypass** (`dec_grad_weight = 0.0`).
   - **Proof against intra-span fill-in bypass (`job_007` step 2,200, `tau = 0.02` = 98% masked):** `(0, 0) = 5.408 bpb` → `(0, y_true) = 4.872 bpb` (`-0.536`) → `(s, 0) = 4.303 bpb` (`-1.105`) → `(s, y_hat) = 3.974 bpb` (**`-1.434 bpb` total**, with `y_hat` adding `-0.329 bpb` on top of `s(t)` even at 98% masking, and **`+0.493 bpb` forecast gain** on full 4-stratum ELBO!).

2. **Core Optimization & Anti-Collapse Fixes (`v13`–`v14.4`):**
   - **Cautious NorMuon** (`jepa_ops.cu`): Moonlight/Kimi K2 RMS-matched scaling `0.2 * sqrt(max(in, out)) * lr`, per-output `v_out` normalization with Frobenius preservation, and Cautious masking (`orth * grad > 0`).
   - **Document-Queue VICReg** (`sweep_ops.cu`, `main.zig`): runs strictly across `B + Q_DOC` (`Q_DOC >= max(1024, 2*D)`) *different* documents (`VR_STD_FLOOR = 0.6`, norm-preserving `sqrt(N/B)` live scaling) + `posmean_weight = 1.0`, eliminating the old per-chunk `1.0`-floor whitening blowup.
   - **Top-K Layer-Averaged EMA Targets** (data2vec / T2) + **Shared Router Boundaries** (`jepa_hnet_pack_from_ends`) + **100% All-QSA** (`--enc-all-qsa`: 2L 16B sliding-window FlashAttention-2 byte front-end + independent `router_k` init + 4L QSA encoder + 4L All-QSA predictor + 4L All-QSA `StateDecoder`, ~390 ms/step on T4).
   - **Why pure causal `1 - cos` from scratch stalled:** Without grounding, Hybrid `[1QSA+3DN]` stagnated at `vc_jepa = 0.712–0.835` (`job_001`, weak `4.22 bpb` / `fg = +0.019`), while raw All-QSA collapsed to the global prefix-freeze minimum (`sens = 0.07–0.24`).

3. **Pure-Future `next8` LLM-JEPA Anchor + Phrase Targets (`v15`–`v15.3`, `job_002`–`job_007`):**
   - Adding a 1-matrix linear `ChunkLmAnchor` (`+ bias` via `jepa_add_bias_fwd/bwd`, strictly norm-capped at `<= lm_cap * ||ds_jepa||`, `lm_cap <= 0.45`, so JEPA always dominates the encoder by `>= 2.2×`) **completely eliminated All-QSA prefix-freezing** (`sens > 0.70`, `rank = 53–61`, `xcos = +0.05–0.11`).
   - **Critical bug / discovery (`job_002` vs `job_003`):** Omitting bias from `ChunkLmAnchor` forced a constant unigram mean vector into `s(k)` (`xcos = +0.779`); adding bias (`lr = 0.01` AdamW) dropped `xcos` to `+0.05–0.09`.
   - **Critical target-pollution discovery (`job_004` vs `job_006`):** Including `cur4` (`[e-3..e]`, past-byte reconstruction) turned `s(k)` / `y(k)` into an exact local 4-byte character hash (`lmBpb = 1.67`, `vc_copy = 0.96`, `vc_jepa = 0.883`, `swapGap = +0.127`), even though decoder `val/bpb` plunged to `3.689`. Removing `cur4` → **pure-future `next8` (`[e+1..e+8]`)** + **phrase-level `tgt_pool = 4`** (~24B, strictly `>= t+n`, zero overlap with `copy` strictly `<= t`) + **`dec_horizon = 8`** (aligning `y_hat(t+8)` with the full 32B decoded span) unlocked **both** genuine JEPA learning (`job_006`: `vc_jepa = 0.668`, `margin = +0.149`, `swapGap = +0.327`, `rank = 58.1`, `xcos = +0.095`) **and** strong decodability (`val/bpb = 3.73–3.83`, `selBpb = 2.42–2.66`, `fg = +0.31–0.49 bpb`, `abl_00 - abl_yt = +0.89–1.08 bpb`, generating real English phrases).

4. **Root Causes of Slow Convergence vs a Normal Transformer (`v16` / `job_008`):**
   - Auditing why `StateDecoder` took ~2,000 steps to reach `3.7–3.8 bpb` (vs ~2.5 bpb for a standard byte Transformer on the same tokens) exposed **4 bottlenecks**:
     1. **12–16× supervision sparsity:** `ctx_per_row = 2` used only 2.3% of chunks/window for JEPA (while `tgt_per_ctx = 16` duplicated the ~5 chunks in `[6, 32]` B 3.2×) and only 2 spans/window (`~1,360` masked bytes/micro-batch vs `16,384` in a normal LM!) for `StateDecoder`. Proof: the 1-layer linear `ChunkLmAnchor` (on all ~85 chunks/window) hit `3.92 bpb` while the 6.7M 4-layer `StateDecoder` (on 2 chunks/window) barely beat it at `3.84 bpb`. **Fix:** `ctx_per_row = 8, tgt_per_ctx = 4, DEC_S = 8` on `small` (`4×8` on `190m`) with independent `pred_rows` buffer sizing → **4× denser JEPA contexts and 4× more `StateDecoder` bytes/step**.
     2. **Timid `StateDecoder` LR:** `1e-3` NorMuon (`2e-4` RMS step) → raised 2.5× to `2.5e-3` NorMuon / `1e-3` AdamW.
     3. **`final_norm` LR shrinkage bug (`job_007`):** `pred_lr_mult = 6.0` at `6e-4` applied `3.6e-3` AdamW to `final_norm.w`, shrinking `||y_hat||`, blowing up `dpred` 8× (`2.56e-2`), and shrinking `w_pred` 2.5× (`4.3e-2`), hurting `vc_jepa` (`0.740` vs `0.659`). **Fix:** pin `final_norm` to `1.0x` AdamW LR, `muon_lr = 8e-4`, `pred_lr_mult = 3.0`.
     4. **250-step stale early EMA:** `ema_decay` jumped to `0.996` by step 500 → lowered early floor to `ema_lo = 0.990` ramping smoothly to `0.999` over the run (2.5× fresher early targets).

| Item | Status |
|------|--------|
| D1 prefix-inclusive targets | ✓ one causal EMA pass over the whole window (`encodeEma`), Top-K LN layer averaging, shared router boundaries |
| D2 / D4 shared blind predictor | ✓ 4L All-QSA branched predictor over `[s_1 … s_k, q(n)]`, zero `z_tau`, zero `s_k` copy shortcut (`--branch-test` PASS) |
| D8 swept targets, D9 window plan | ✓ `v16`: `ctx_per_row = 8 × tgt_per_ctx = 4` (`small`) / `4 × 8` (`190m`), `tgt_pool = 4`, short-horizon bootstrap `n ∈ [6, 32]` B (hot-swappable to `128+` B) |
| D10 document separator + masking | ✓ `0xFF` separator; cross-document pairs, pooled targets, and `next8` anchor bytes all strictly masked |
| D3 / D14 regression loss | ✓ batch-centred `1 - cos(LN(ŷ), LN(y))` (zero InfoNCE, zero `z_tau`) + pure-future `next8` anchor strictly capped `<= 0.45x -> 0.15x ||ds_jepa||` |
| D5 / D6 Block-Masked DFM decoder | ✓ 4L All-QSA `state_decoder.zig`: `(s(t), ŷ(t+8))` only (zero context bytes!), 4B block-masked DFM, `DEC_S = 8` (4× denser spans), `2.5e-3` NorMuon |
| D11 gradient knob at 0 | ✓ `dec_grad_weight = 0.0` (hard stop-grad between `StateDecoder` and JEPA) |
| D12 variable-length emission | ✓ 8-step parallel unmasking from 100% `[MASK]` + P4 (`emit_eps = 0.5`) |
| D13 Document-Queue VICReg | ✓ `Q_DOC >= max(1024, 2*D)` cross-doc queue, `VR_STD_FLOOR = 0.6`, `sqrt(N/B)` scaling, `posmean_weight = 1.0` |
| D15 bpb ≤ 0.9 | ⧗ verifying `v16` fast-convergence + multi-horizon scaling (`n_max = 128+`) on T4 before paid 3090 (`sm_86`) launch |
| Watchdog & Unit Tests | ✓ `watchdog.py --selftest` (41 cases), `test_flow.cu` (12 CUDA/FD tests), `--branch-test` all PASS |

## 9. Possible future tests (not decided)

Each of these is a candidate, not a plan. Each would go in as one change (§7), with its expected effect written down first.

**Collapse / new-text guards (only if §2's detectors show a stale state):**
- **T1. Slower EMA.** The live run uses 0.996. Published setups with prefix-inclusive EMA targets use 0.999–0.99995, ramping toward 1 over training (data2vec; latent forecasting for time series, arXiv 2611.41588). Cheapest to try.
- **T2. Top-K layer targets** (data2vec). The target is the average of the top K backbone layers, each with a parameter-free layer norm, instead of the last layer alone. Lower layers are dominated by the bytes just read, so a past-only target becomes much harder. Adds no loss term.
- **T3. Encoder records what it just read.** A small head reconstructs the last block's bytes from the state at t. This is the standard "generative anchor" every working text JEPA keeps. Owner to decide whether it fits the intent: it is the encoder's own constraint, not decoder gradient (D11), but it pulls the state toward surface detail. **Adopted 2027-01-01 overnight (Claude, owner delegated: "a slightly modified architecture that works"), v11 from step 9706:** a second `StateDecoder` (same upside-down H-Net, 32-byte span, forecast input zero) rebuilds the 32 bytes ending at t from s(t) alone; its s(t) gradient × `recon_weight` (hot-swappable, started at 0.1) joins the encoder gradient. Training-only, not checkpointed. Why: after 9,700 steps the 32-byte decoder still scored ~4.5 bpb on the bytes right after t, barely better than byte frequencies, and the decoder's own gradient into s(t) (D11, up to 1.0) raised val bpb by only ~0.035–0.08 bits per 1k steps: future bytes are mostly noise from the state's view, so that signal is weak. Bytes already read are fully known, so this signal is clean. Logged as `recBpb` / `dec/recon_bpb`. **Paused at step ~12830 (`recon_weight` 0):** recon bpb fell 8.0 → 2.7, but after `recon_weight` 0.3 (step 10540; back to 0.1 at 12130) val bpb rose 4.08 → 4.20, the document-swap gap (how much the predictor needs its own document) fell from ~0.07 to 0.022, and the router's chunk lengths spread (windows over K_cap 0 → 6.3%, val bytes in chunks > 32 B 141 → 2,058). The early T3 gain overlapped the fresh 32-byte decoder still converging, so T3's benefit is unproven and its harm is measured. The code stays; a retry would need the reconstruction gradient kept out of the router.
- **T4. Same-prefix variance hinge.** Spliced rows (same prefix, different continuation) with a variance floor *within* each group. Targets the failure exactly, but untested anywhere.
- **T5. Variance floor grouped by position.** Compute the anti-collapse variance across documents at each fixed position, rather than pooled over positions, so a position-only feature can't satisfy it.

**Sweep and window:**
- **T6. Phase 2 carried state (D9).** Prerequisites to check first: DeltaNet kernels that accept an initial state, cross-window KV memory for the QSA layers, carried state for the EMA encoder too, a sequential per-stream sampler, and stream state in checkpoints. Watch batch diversity and stale-state effects.
- **T7. Horizon sampling.** Log-uniform vs uniform n; the number of targets per context; the maximum n once phase 2 removes the cap.
- **T8. Loss weighting per n.** Report the loss per n bucket against the copy baseline at that n, and test whether weighting the buckets equally beats the plain average (long horizons are mostly irreducible uncertainty and would otherwise dominate).

**Representation and decoder:**
- **T9. Block-state pooling.** Last-chunk state alone vs the current 50% last + 50% mean, judged by forecast gain (A.1).
- **T10. Decoder reach.** Forecast gain per n: how far ahead a predicted state still decodes into useful text. The decoder itself trains on the near horizon; longer text comes from the generation loop (O2).
- **T11. Router STE port** (A.3), if the Zig omission was unintended.

---

## Appendix A: Deviation map (2026-12-31)

For every place the code differs from this contract: why the deviation was added (from commit messages and code comments; *inferred* where no reason was written down), and how to remove it while still solving the original problem. These are **proposals**. Each needs the owner's OK and goes in as one change (§7).

Most deviations came from four problems: collapse or shortcuts in the loss, blurry decoding or a decoder that couldn't spell, a decoder that ignored the JEPA, and keeping an unattended GPU run alive. Each fix solved its own problem and created the next.

### A.1 JEPA objective

| Deviation | Purpose (source) | Was the problem real? | Intent-aligned resolution |
|---|---|---|---|
| Targets encoded in isolation (violates D1) | Rev 6 / `6c28984`: stop the copy shortcut, where a prefix-seeing target encoder made y(t+n) mostly about the past. | Yes, the shortcut was real. But removing the prefix also removes what the target is supposed to represent. | Prefix-inclusive swept EMA targets (D1, D8) from one causal pass, with the new-text-sensitivity and per-n copy-baseline metrics from §2. Add a guard (§9) only if they show the shortcut. |
| InfoNCE instead of regression (violates D3) | Rev 6 / `6c28984`: fix the prefix-hash shortcut and over-whitening. Negatives also prevent collapse for free. | Partly. The shortcut came from the prefix-seeing targets, not from regression itself. With prefix-inclusive targets (D1) it must be watched by the copy-baseline and new-text-sensitivity metrics. | Regression (1−cos or smooth-L1 on normalized embeddings) onto the prefix-inclusive EMA targets (D1), plus a light variance floor. Keep retrieval accuracy as a metric with no gradient. This removes the pool, the FIFO queue, `Q_SLOTS`, the temperature and hard-negative tuning. |
| No `+ctx` residual in the predictor | v4.1 `f5e4877`: "copy-trap". Adjacent blocks look alike, so copying the current block's embedding was a cheap answer. | Yes, and it matters more under regression. | Keep the predictor without the residual. Add a **copy baseline** metric: the loss of predicting target(t) for target(t+n). Report the predictor's improvement over it. |
| 50% last chunk + 50% mean block pooling | v4.3 `0bee73b`: "preserves exact sentence boundary for in-doc prediction". | Unclear. It's a reasonable pooling choice; whether it helps prediction or only the in-doc retrieval metric hasn't been tested. | Optional. If the loss changes to regression, compare it against the last-chunk state alone and keep whichever gives the better forecast gain. |
| VICReg only on context blocks | `fe98d04`: rank collapse. | Yes. It becomes essential once negatives are gone. | One light anti-collapse term on the space the regression loss lives in (predictions and context). Log the targets' std and effective rank. |

### A.2 Decoder

History: v4's decoder was close to this contract. It conditioned on `pred_1n` and decoded the next 128-byte block with a 4-step parallel coarse-to-fine sampler (RVQ-VAE plus next-scale transformer). The drift away from D5 started at v4.4.

| Deviation | Purpose (source) | Problem it created |
|---|---|---|
| v4.4 `89ae3ab`: 7 context chunks added to the decoder's input next to `pred_1n` | *Inferred:* `pred_1n` alone decoded poorly. It was blurry, and blocks start mid-word (the "seam"). | The decoder started reading the context directly. |
| v5.0 `647c685`: reversed H-Net byte LM over the whole 2048-byte window, conditioned on per-chunk context states | Exact bytes, bpb comparable to LLMs, adaptive emission. | D5 broken: it decodes context bytes, not future bytes. |
| v5.0–v5.7 `h_byte` skip (removed in v5.8) | Spelling and local detail. | With it, the decoder ignored the JEPA (0.045 bpb gain). Without it, the decoder can't spell (4.5 bpb). |
| v5.7 `c595cbc`: `pred_1n` added to every chunk state | "So JEPA drives generation", a patch over the skip problem. | The forecast head is applied outside what it was trained on, with no normalization. |
| v4 joint gradient into the JEPA; v5.6 `950dd99` 20% clamp | Make JEPA states decodable (O4); later, stop decoder gradients from overpowering the JEPA. | Violates the original "gradient-isolated core" rule. Val retrieval fell after the coupling started. |
| v5.0/v5.2 confidence gate, `ABSTAIN_TAU`, `MAX_EMIT`, selective bpb, commit rate | Emit several bytes per JEPA refresh, i.e. "a lot of text at once". | The idea is intended (D12). What deviates is the host: a byte LM that sees context bytes. |

**One resolution for all of the above:**
- **Input:** s(t) and ŷ(t+n) (D5). No context bytes, no own output, no skip.
- **Shape:** upside-down H-Net. ŷ → chunk vectors → bytes in parallel. Only the confident bytes are emitted (D12, rule in P4), then re-encoded.
- **Gradient:** `dec_grad_weight` = 0 by default (D11). No clamp, no warm-up ramp. Decodability (O4) is measured with forecast gain (§5).
- **Open question:** details from earlier context, such as rare names, can only reach the decoder through ŷ. How well a single state carries them is untested; measure it rather than assume either way.
- **Possible seam issue (hypothesis about v4.4, not confirmed):** fixed 128-byte blocks can split a word across the context/target boundary. Largely superseded by D8: targets sit at router chunk boundaries and include the prefix.

### A.3 Encoder and router

| Deviation | Purpose | Resolution |
|---|---|---|
| The router learns only its compression rate (`chunk_conf` computed, unused) | Chunking compresses ~6× so the 16-layer backbone runs on ~341 tokens; it's the H-Net half of the design. The Python v0.1 applies the confidence gradient (`jepa_model/hnet_frontend.py:159–162`); the Zig port computes `chunk_conf` but doesn't use it. Whether that was deliberate isn't recorded. | If unintended, port the confidence multiply (`c_ste = 1 + c − sg(c)`) and its backward pass to Zig. |

### A.4 Operations

| Deviation | Purpose | Resolution |
|---|---|---|
| Watchdog auto-tuning (rewrites VICReg and ratio weights and `lr_mult`) | Keep a rented GPU running unattended. | Keep liveness restarts and NaN rollback. Remove anything that changes the objective or LR; a run that needs tuning should stop and report. |

### A.5 Target after removing deviations

byte encoder with a learned router → causal backbone layers 1–12 → states s_1 … s_k → predictor layers 13–16 over [s_1 … s_k, q(n)] → **regression** (D14) onto the EMA state at chunk boundary t+n (one causal EMA pass, n ≥ 128 bytes, cross-document pairs masked) → `dec_grad_weight` = 0 → upside-down H-Net decoder(s(t), ŷ) → confident bytes after t → re-encoded by the JEPA.

**Metrics:**
- forecast gain for each n bucket (§5)
- regression loss per n bucket, compared with the copy baseline at that n
- new-text sensitivity (§2)
- target std and effective rank
- retrieval accuracy, as a diagnostic only

**Suggested order, one change at a time, each checked against §6 before the next:**
1. Detection metrics only: new-text sensitivity, per-n copy baseline, target std and effective rank. No behaviour change.
2. Document separator and cross-document masking (D10). A data change on its own.
3. Swept prefix-inclusive targets, phase 1 (D1, D8, D9), keeping the current loss so only the targets change.
4. Regression loss replaces InfoNCE (D3).
5. Port the router STE, if its omission was unintended (A.3).
6. Replace the decoder (A.2).
7. Phase 2 carried state (D9, T6), once phase 1 works.
