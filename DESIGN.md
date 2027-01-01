# Design Contract: Byte-Level Text-JEPA

This file records **what the model is supposed to be**. Check every change against it before building.
If a change conflicts with a **Decided** item, stop and discuss it. Don't work around it.
Where this file conflicts with `architecture_plan.md` (a historical log of revisions), this file wins.

Last updated: 2026-12-31 (owner answers on decoder input, gradient knob, P3, emission, loss, success)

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
| D2 | The predictor maps (context state at t, horizon n) → predicted target state at t+n. | horizon head in `main.zig` §C1 |
| D3 | The JEPA loss **regresses the predicted embedding onto the target embedding**. A contrastive or multiple-choice loss must not be the training objective. Retrieval accuracy may be logged as a diagnostic, with no gradient. | loss call in §C1. Today it is `jepa_infonce_pool_fwd_bwd` with `cosine_weight=0` on the live run: **violated** |
| D4 | One predictor serves every horizon, with no per-horizon adapter or head. Conditioning on n (e.g. an embedding of n) is allowed. | `horizon_gate/up/down` are shared. OK |
| D5 | The decoder's **only** input is the predicted world state ŷ(t+n). It never sees context bytes and never sees its own output: what it writes goes back through the JEPA and shows up in the next state. Its training target is the actual bytes between t and t+n, with n up to 128. | `hnet_decoder.zig` `forwardBackward`. Today it decodes every byte of the context window from per-chunk states: **violated** |
| D6 | The decoder is an upside-down H-Net: state → chunk vectors → bytes. | today: reversed-H-Net *byte LM* over the whole window: **partially violated** |
| D7 | Raw UTF-8 bytes in and out. No tokenizer, vocabulary or codebook. | OK |
| D8 | **Swept targets.** One causal EMA pass over the window gives a target state at every chunk boundary. A context state at a **router chunk boundary** t (not a fixed block start, so the state has read exactly up to t; adopted from P5) predicts targets at chunk boundaries t+n, with n swept continuously from a **floor of 128 bytes** upward. n enters the predictor as a continuous input (e.g. sinusoidal in log n), not a table of fixed horizons. Several targets are sampled per context, spread evenly in log n. | not implemented (today: fixed horizons of 1, 2, 4 or 8 blocks, isolated targets) |
| D9 | **Window plan.** Phase 1: keep L=2048 and cap the horizon inside it. Contexts come from chunk boundaries in a fixed range (about bytes 768–1024) and horizons run from 128 to about 1024 bytes. The context range is fixed so that horizon length isn't confounded with prefix length. Phase 2 (the destination, once phase 1 works): carry encoder state across consecutive windows of the same document (DeltaNet state plus attention KV, no gradient across windows), which removes the horizon cap at no extra encoder cost and is the same machinery generation needs. Longer windows (e.g. L=4096) are **not** the plan: double the cost for what phase 2 gives for free. | not implemented |
| D10 | **Document boundaries.** Documents are separated by an explicit byte-level separator, and any context/target pair that crosses one is masked out of the loss. Long horizons make cross-document pairs common, and their targets are noise. | not implemented (`stream_dataset.py` joins documents with `"\n"`) |
| D11 | **Decoder gradient knob.** A single weight `dec_grad_weight` scales the decoder's gradient into the JEPA. It defaults to **0** (stop-gradient) and is there so the owner can raise it later. No clamp or ramp; its value is logged every step. At 0 the backward pass into the JEPA is skipped entirely. | today: `ncm_grad_weight` with a 20% clamp, 0.05 live |
| D12 | **Variable-length emission.** The decoder writes bytes in parallel from ŷ and emits only the ones it is confident in (at least one per step), then the JEPA re-encodes them. Byte-by-byte autoregression is ruled out as too slow. **Training scores every byte of the span, confident or not; only inference applies the confidence gate.** The exact confidence rule is open (P4, §3). | today: `ABSTAIN_TAU` / `MAX_EMIT` gate on a byte LM |
| D13 | **VICReg variance + covariance on the online states s(t)** (revised 2027-01-01; was: no anti-collapse term). Applied to every valid chunk state of the micro-batch, weights var 1.0 / cov 0.04 (VICReg paper ratios, ln-cos as the invariance term). Why: the first FineWeb run collapsed by step 250; diag dumps showed the EMA targets stayed diverse while the online encoder collapsed first (final-state common-direction share 0.06 at step 70 -> 0.84 at step 110), because predicting the average target for every pair was the cheapest loss reduction, and the EMA then copied the collapsed encoder. The collapse watches stay. | Removing the term; applying it to the targets instead of s(t) |
| D14 | **Regression loss:** 1 − cos(LN(ŷ), LN(y)), where LN is a layer norm with no learnable parameters. Confirmed by the owner; alternatives are in §3. | not implemented |
| D15 | **Success** = **bpb ≤ 0.9** on the held-out validation bytes, measured the way generation works (each chunk's bytes scored from the state just before it). | no baseline measured yet |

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

## 8. Where the code stands (v6, uncommitted, 2026-12-31)

v6 implements the whole of §2 in `zig_cuda/`. It type-checks (Zig 0.13), every `.cu` file compiles for sm_86, the new kernels pass a numerical check on a local GPU (`kernels/sweep_ops.cu`: losses, gradients vs finite differences, pair-sampler invariants), and `watchdog.py --selftest` passes. **It has not run on a training GPU yet**, so no number below is measured.

| Item | Status |
|------|--------|
| D1 prefix-inclusive targets | ✓ one causal EMA pass over the whole window (`encodeEma` in `main.zig`) |
| D2 / D4 shared predictor | ✓ one predictor; input s(t) + a parameter-free sinusoid of log n (the old 4-row `horizon_emb` is unused) |
| D8 swept targets, D9 window plan | ✓ phase 1: `ctx_per_row`=4 contexts at online chunk ends in [`ctx_lo`, `ctx_hi`] = [768, 1024], `tgt_per_ctx`=8 targets each, n log-uniform in [128, 1024] bytes, target = first EMA chunk ending at or after t+n. Phase 2 (carried state) not started. |
| D10 document separator + masking | ✓ `stream_dataset.py` ends each document with 0xFF; pairs whose target lies past a separator are masked. Existing `.bin` files still use `"\n"` and must be re-streamed. |
| D3 / D14 regression loss | ✓ 1 − cos of mean-centred vectors; InfoNCE, the FIFO pool and `Q_SLOTS` are gone |
| D5 decoder input is ŷ only | ✓ `state_decoder.zig`: LN(ŷ(t+128)) → 16 slot vectors → 2 chunk layers → 8 bytes per slot → 2 byte layers → 128 byte logits |
| D6 upside-down H-Net | ◐ the de-chunking is uniform (16 slots × 8 bytes), not a learned inverse router |
| D11 gradient knob at 0 | ✓ `dec_grad_weight`, default 0, hot-swappable, logged; at 0 no decoder gradient reaches the JEPA |
| D12 variable-length emission | ✓ training scores all 128 bytes; generation applies P4 with `emit_eps` = 0.5 (P4 itself is still a proposal) |
| D13 VICReg on s(t) | ✓ masked var/cov term on the online states (loss/vic_var, loss/vic_cov logged); target std, effective rank, cross-window cosine, new-text sensitivity and the copy baseline are logged |
| D15 bpb ≤ 0.9 | ✗ not measured yet. `val/bpb` is generation-style: each chunk's bytes scored from ŷ of the state before it. |
| Router | ✗ unchanged: learns only its compression rate (A.3) |
| Forecast gain metric | ✓ `val/forecast_gain` = bpb with a zero decoder input − bpb with ŷ, at n = 128 only (per-n buckets are T10) |
| Watchdog | ✓ rebuilt (`watchdog.py`): never changes a hyperparameter; restarts only on crash, hang or non-finite values; stops the run on collapse, leakage, a stale state, no forecast gain, plateau or missing validation |

Not decided, set by Claude for v6 (change any of them in one step): decoder width 384 and depth 2+2, decoder LR schedule (copied from the old decoder), `horizon_amp` = 1, `emit_eps` = 0.5, the decoder span includes the separator byte so it can learn where a document ends, and generation decodes from the last *natural* chunk end (the forced one on the final byte is skipped, see the P5 note in §3). EMA decay is still 0.992.

## 9. Possible future tests (not decided)

Each of these is a candidate, not a plan. Each would go in as one change (§7), with its expected effect written down first.

**Collapse / new-text guards (only if §2's detectors show a stale state):**
- **T1. Slower EMA.** The live run uses 0.996. Published setups with prefix-inclusive EMA targets use 0.999–0.99995, ramping toward 1 over training (data2vec; latent forecasting for time series, arXiv 2611.41588). Cheapest to try.
- **T2. Top-K layer targets** (data2vec). The target is the average of the top K backbone layers, each with a parameter-free layer norm, instead of the last layer alone. Lower layers are dominated by the bytes just read, so a past-only target becomes much harder. Adds no loss term.
- **T3. Encoder records what it just read.** A small head reconstructs the last block's bytes from the state at t. This is the standard "generative anchor" every working text JEPA keeps. Owner to decide whether it fits the intent: it is the encoder's own constraint, not decoder gradient (D11), but it pulls the state toward surface detail.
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
- **Input:** only ŷ(t+n) (D5). No context bytes, no own output, no context states, no skip.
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

byte encoder with a learned router → causal backbone → state at t → shared predictor(state, emb(n)) → **regression** (D14) onto the EMA state at chunk boundary t+n (one causal EMA pass, n ≥ 128 bytes, cross-document pairs masked) → `dec_grad_weight` = 0 → upside-down H-Net decoder(ŷ only) → confident bytes after t → re-encoded by the JEPA.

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
