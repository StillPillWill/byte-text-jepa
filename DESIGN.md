# Design Contract: Byte-Level Text-JEPA

This file records **what the model is supposed to be**. Check every change against it before building.
If a change conflicts with a **Decided** item, stop and discuss it. Don't work around it.
Where this file conflicts with `architecture_plan.md` (a historical log of revisions), this file wins.

Last updated: 2027-01-01 (v12: Continuous x1-Flow Matching predictor, Block-Masked DFM decoder, aligned 32B span/horizon & speedups)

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
| D2 | The predictor maps (context states up to t, horizon n, flow state z_τ, time τ) → predicted clean target state ŷ(t+n) via Continuous Flow Matching ($x_1$-prediction). Since D16 it is the last 4 backbone layers run over `[s_1 … s_k, q(n, z_τ, τ)]`. | `predictorForward` in `model_tape.zig`, `k_pred_build` / `k_fm_prep` in `sweep_ops.cu` |
| D3 | The JEPA loss **regresses the predicted clean target embedding onto the target embedding** via $x_1$-Flow Matching MSE on layer-normed targets ($\| \hat{y} - \text{LN}(y) \|^2$, with Logit-Normal $\tau$). A contrastive or multiple-choice loss must not be the training objective. | `jepa_fm_prep` / `jepa_fm_vel_loss` in `sweep_ops.cu` |
| D4 | One predictor serves every horizon, with no per-horizon adapter or head. Conditioning on n and flow time τ is through the query token `q(n, z_τ, τ) = z_τ + q_emb + 0.35 * sin/cos(log n) + 0.35 * sin/cos(τ)`. | one `q_emb`, shared layers 13–16. OK |
| D5 | The decoder's inputs are the context state **s(t)** (the state before the span) and the predicted world state **ŷ(t+SPAN)** (`DEC_HORIZON = SD.SPAN = 32`, bookending the exact 32-byte span; revised 2027-01-01 by the owner). It never sees context bytes (0% leakage) and at training only sees masked/unmasked future span bytes inside the Block-Masked Discrete Flow Matching (DFM) objective. Forecast gain is measured as `decoder(s(t), ŷ) vs decoder(s(t), zeros)`. | `state_decoder.zig` (`DFM`, `SPAN = 32`, `DEC_HORIZON = 32`, `g_jepa_bidir = 1` inside decoder only) |
| D6 | The decoder is an upside-down H-Net + Block-Masked DFM: `(s(t), ŷ)` → 4 chunk slots (2 bidirectional layers) → 8 bytes/slot = 32 byte positions + masked byte/time embeddings (2 bidirectional layers) → 256-way byte logits in parallel (8-step confidence-ordered unmasking at inference). | `state_decoder.zig` |
| D7 | Raw UTF-8 bytes in and out. No tokenizer, vocabulary or codebook. | OK |
| D8 | **Swept targets.** One causal EMA pass over the window gives a target state at every chunk boundary. A context state at a **router chunk boundary** t predicts targets at chunk boundaries t+n, with n swept log-uniformly from **`n_min = 32` bytes** (`= SD.SPAN`) up to `n_max = 1024` bytes. Short horizons (32–128 B) bootstrap representations early and align `DEC_HORIZON = 32` exactly with the decoded span. | `k_sweep_sample_pairs` in `sweep_ops.cu`, `config.zig` |
| D9 | **Window plan.** Phase 1: keep `L = 2048` and cap the horizon inside it. Contexts come from chunk boundaries in `[ctx_lo, ctx_hi] = [256, 1024]` bytes (`ctx_per_row = 2`, `Lp = 208`) and horizons run from `32` to `1024` bytes. Phase 2 (future): carry encoder state across consecutive windows of the same document (DeltaNet state + attention KV, no gradient across windows). | `config.zig`, `main.zig` |
| D10 | **Document boundaries.** Documents are separated by an explicit byte-level separator, and any context/target pair that crosses one is masked out of the loss. Long horizons make cross-document pairs common, and their targets are noise. | not implemented (`stream_dataset.py` joins documents with `"\n"`) |
| D11 | **Decoder gradient knob.** A single weight `dec_grad_weight` scales the decoder's gradient into the JEPA. It defaults to **0** (stop-gradient) and is there so the owner can raise it later. No clamp or ramp; its value is logged every step. At 0 the backward pass into the JEPA is skipped entirely. | today: `ncm_grad_weight` with a 20% clamp, 0.05 live <br>**2027-01-01 overnight (Claude, owner delegated):** v11 raised to 0.1 at step 5620, then 1.0 at step 6530, live. Why: val bpb 4.45 vs 4.53 with a zero forecast, i.e. near byte-unigram even on the ~6 bytes right after s(t); the stop-gradient JEPA state keeps almost no byte detail (O4), and 0.1 gave only ~0.05 bits in 900 steps. |
| D12 | **Variable-length emission + Block-Masked DFM.** The decoder predicts a 32-byte span in parallel via 8-step confidence-ordered unmasking from `(s(t), ŷ(t+32))`, emits the longest prefix with summed doubt $\Sigma(1 - p_i) \le \varepsilon$ (`emit_eps = 0.5`, at least 1 byte), then the JEPA re-encodes it. **Anti-fill-in training:** 4-byte contiguous block masking (random phase `0..3`) with heavy-masking skew $\tau = 0.02 + 0.94 u^2$ (mean ~67% masked), scoring strictly `[MASK] = 256` bytes so the decoder cannot cheat via 1-byte bidirectional interpolation and must rely on `ŷ(t+32)`. | `jepa_dfm_mask_span` in `sweep_ops.cu`, `state_decoder.zig`, `main.zig` |
| D13 | **VICReg variance + covariance on the online states s(t)** (revised 2027-01-01). Applied to every valid chunk state of the micro-batch on gain-free normalized `x_hat`, default weights `var = 0.25 / cov = 0.01`. The collapse watches (target std, eff_rank, xwin_cos, new-text sensitivity, doc-swap) stay active every eval. | `jepa_vicreg_masked` in `sweep_ops.cu`, `main.zig` |
| D14 | **Flow Matching Regression Loss (v12, owner 2027-01-01):** Continuous $x_1$-Flow Matching MSE $\frac{1}{D}\|\hat{y}_\theta(z_\tau, \tau, s_{1..k}, n) - \text{LN}(y)\|^2$ with $z_\tau = (1-\tau)z_0 + \tau \text{LN}(y)$, Logit-Normal $\tau \in [0.02, 0.98]$, and RMSNorm-matched unit-RMS targets. Eval/generation integrate via convex Euler $z_{\tau+dt} = (1-\alpha)z_\tau + \alpha\hat{y}_\theta$, $\alpha = dt/(1-\tau)$ (4 steps at eval/gen; 1 step during training for speed). Held-out `val/jepa_loss` and `val/copy_loss` still report `1 - cos(LN(ŷ), LN(y))` for apples-to-apples tracking across versions. | `jepa_fm_prep`, `jepa_fm_vel_loss`, `jepa_fm_euler_step` in `sweep_ops.cu` |
| D15 | **Success** = **bpb ≤ 0.9** on the held-out validation bytes, measured the way generation works (each chunk's bytes scored from the state just before it). | `val/bpb` in `main.zig` |
| D16 | **Split backbone, branched $x_1$-Flow Matching predictor (owner, 2027-01-01).** The 16-layer backbone is split 12/4: layers 1–12 (three `[1 QSA + 3 DeltaNet]` blocks) + `enc_norm` build `s(t)` (and EMA copy builds `y(t+n)`). Layers 13–16 (one `[1 QSA + 3 DeltaNet]` block) + `final_norm` run over `[s_1 … s_k, q(n_1, z_{τ1}, τ_1) … q(n_T, z_{τT}, τ_T)]` where query slots branch independently off `s_1 … s_k`. **2 cutoffs t in `[256, 1024]` × `T = 16` horizons in `[32, 1024]`** (`Lp = 208`, 4,096 pairs/step). Predictor trains at `pred_lr_mult = 1.5` (`q_emb` at `3×`), EMA cosine-ramps `0.990 → 0.997` over 5k steps after `(8+s)/(10+s)` startup warmup. The decoder receives `s(t)` and `ŷ(t+32)` (`DEC_HORIZON = SD.SPAN = 32`). | `config.zig`, `model_tape.zig`, `main.zig` |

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

## 8. Where the code stands (v12, ready to deploy, 2027-01-01)

v12 upgrades the v11 split-backbone JEPA (`124.4M` JEPA + `7.4M` decoder) with **Continuous $x_1$-Flow Matching** in the predictor, **4-Byte Block-Masked Discrete Flow Matching (DFM)** in the `SPAN = 32` decoder, aligned `DEC_HORIZON = n_min = 32` span bookending, Logit-Normal $\tau$ sampling, scaled conditioning (`horizon_amp = 0.35`), and a CUDA/Zig speed bundle (1-step training `predictFO`, DeltaNet `CKPT_STRIDE = 8`, BF16 FFN caches with zero `ffn_recompute`, fused `qkv_split+l2norm` / `l2norm+qkv_merge`, lazy `rdec`, async truncation counters, and encoder-only EMA updates).

| Item | Status |
|------|--------|
| D1 prefix-inclusive targets | ✓ one causal EMA pass over the whole window (`encodeEma` in `main.zig`); EMA updates/BF16 casts skip unused predictor layers 12–15 |
| D2 / D4 shared FM predictor | ✓ D16 + $x_1$-Flow Matching: layers 13–16 over `[s_1 … s_k, z_τ + q_emb + 0.35*(sin/cos(log n) + sin/cos(τ))]`, Logit-Normal $\tau \in [0.02, 0.98]$ |
| D8 swept targets, D9 window plan | ✓ phase 1: `ctx_per_row = 2` in `[256, 1024]` × `tgt_per_ctx = 16`, `n` log-uniform in `[32, 1024]` bytes (buckets `<128, <256, <512, >=512`), `Lp = 208`, 4,096 pairs/step |
| D10 document separator + masking | ✓ `0xFF` separator; cross-document pairs masked out |
| D3 / D14 regression loss | ✓ $x_1$-Flow Matching MSE against `LN(y_ema)` (matches `final_norm` unit RMS); 1-step `predictFO` in training, 4-step convex Euler ODE at eval/gen; `val/jepa_loss` & `val/copy_loss` track `1 - cos` |
| D5 / D6 Block-Masked DFM decoder | ✓ `state_decoder.zig`: `(s(t), ŷ(t+32))` → 4 slots (2 bidir layers) → 32 bytes + 4-byte block-masked byte/time embeddings (2 bidir layers, $\tau = 0.02 + 0.94u^2$, ~67% masked, strictly `[MASK]=256` scored) → 256-way logits; 8-step confidence-ordered unmasking at gen |
| D11 gradient knob at 0 | ✓ `dec_grad_weight`, default `0.0`, hot-swappable, logged; lazy `rdec` only allocated if `recon_weight > 0` |
| D12 variable-length emission | ✓ Block-Masked DFM training; generation applies 8-step parallel unmasking + P4 (`emit_eps = 0.5`) |
| D13 VICReg on s(t) | ✓ masked var (`0.25`) + cov (`0.01`) on gain-free `x_hat`; collapse/sensitivity/doc-swap watches active |
| D15 bpb ≤ 0.9 | ⧗ target for v12 run (`val/bpb` + `val/forecast_gain` + `val/span_bpb` logged every 250 steps) |
| Throughput optimizations (v12) | ✓ 1-step training `predictFO`, `CKPT_STRIDE = 8` (2× less DeltaNet ckpt VRAM/HBM, 16 KB SRAM preserved), BF16 FFN caches (zero `ffn_recompute`), fused `qkv_split+l2norm` & `l2norm+qkv_merge`, zero mid-step `cuda.sync` stalls, lazy `rdec`, encoder-only EMA updates |
| Watchdog | ✓ rebuilt (`watchdog.py`): never silently mutates hyperparameters; restarts on crash/hang/NaN |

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
