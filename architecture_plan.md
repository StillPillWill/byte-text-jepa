# Architecture Design Plan: Byte-Level Causal Text-JEPA with Qwen 4-Style Hybrid Core

**Status:** Locked v0.1 Prototype Specification (Revision 5 — Ready for Implementation)  
This document defines our agreed architecture, invariants, concrete v0.1 dimensions, and experimental tuning knobs.

---

## 1. Core Architectural Thesis

A tokenizer-free, purely causal, continuous-concept Text-JEPA operating directly on raw UTF-8 bytes (0–255), paired with a gradient-isolated Upside-Down NCM byte renderer:

1. **H-Net Dynamic Byte Front-End ($E_{\text{byte}}$, Gated DeltaNet):** Preserves H-Net's learnable tokenization (dynamic cosine-similarity router, variable-length downsampling, STE confidence scaling, ratio-controlled ~6 bytes/chunk compression with **chunk-ending semantics**), swapping Mamba-2 for **Gated DeltaNet** so the entire architecture shares a single recurrent primitive.
2. **Heavy Unified Qwen 4-Style Causal Hybrid Core ($T_\theta$, ~85–90% of params):** A dense repeating **3:1 causal hybrid backbone (3× Gated DeltaNet + 1× Sparse/Full Attention QSA)** with **dense SwiGLU FFNs** (no MoE, no `[MASK]` tokens, no Backward encoder, no separate Predictor network). Runs strictly causally on $u_1 \dots u_K$ to produce contextualized concept states $h_1 \dots h_K$.
3. **Full-Context Causal EMA Target ($T_{\bar{\theta}}$, stop-grad):** An exponential moving average copy of $T_\theta$ running causally on the same chunk sequence $u_1 \dots u_K$ to provide fully contextualized target concepts $y_1 \dots y_K$ (preserving coreference and long-range context).
4. **Causal Multi-Horizon Prediction + Dual-Axis SIGReg:** At every chunk $k$ in parallel, $h_k$ predicts future target concepts $\text{sg}(y_{k+n})$ across $n = 1$ plus **partially randomized multi-horizon steps** $n \in [2, N_{\max}]$. Mild semantic ambiguity in the predicted concept state is intentional—surface lexical disambiguation is delegated to the autoregressive NCM byte decoder. **Dual-Axis SIGReg** stabilizes training without collapse or shortcuts (batch-axis kills step-counting clocks; sequence-axis kills prefix-copying).
5. **Gradient-Isolated Upside-Down NCM Byte Renderer (Phase 2):** A streaming causal **Gated DeltaNet** byte decoder with Joint Boundary Prediction (JBP) behind a hard stop-gradient barrier, rendering continuous concepts from the unified $T_\theta$ space back into fluent UTF-8 bytes.

```mermaid
flowchart TD
    B["Raw UTF-8 Bytes (0..255)"] --> EB["H-Net Dynamic Byte Front-End E_byte<br/>(2x Gated DeltaNet + Dynamic Cosine Router, ~6 B/chunk)"]
    EB -->|"Chunks u_1..u_K"| EMA["EMA Target Backbone T_bar (Stop-Grad)<br/>(Causal Qwen 4 Hybrid: 3x Gated DeltaNet + 1x QSA, Dense SwiGLU)"]
    EB -->|"Chunks u_1..u_K"| TX["Unified Heavy Backbone T_theta<br/>(Causal Qwen 4 Hybrid: 3x Gated DeltaNet + 1x QSA, Dense SwiGLU)"]
    EMA -->|"Future targets y_{k+n}"| LOSS["Phase 1 Pure Latent JEPA Loss<br/>Multi-Horizon Randomized-n Delta + Dual-Axis SIGReg + Router Ratio Loss"]
    TX -->|"Causal concept states h_k"| LOSS
    TX --> SG["Hard Stop-Gradient Barrier"]
    SG --> NCM["Phase 2 Upside-Down NCM Byte Renderer<br/>(2x Streaming Gated DeltaNet + 256 Byte Head + JBP Head)"]
```

---

## 2. Locked-In Invariants

- **Raw UTF-8 Byte I/O (0–255):** No external tokenizers, subword vocabularies, discrete token N-gram tables, or discrete VQ/RVQ codebooks.
- **Unified Recurrent Primitive:** **Gated DeltaNet** is used across both the H-Net outer byte stages ($E_{\text{byte}}$ and NCM Renderer) and the 3/4 recurrent layers of the backbone $T_\theta$.
- **Gradient-Isolated Latent Core:** Zero byte-reconstruction or vocabulary-projection gradients ever propagate into $E_{\text{byte}}$ or $T_\theta$. All byte rendering lives exclusively in Phase 2 behind a hard stop-gradient boundary.
- **Single Unified Concept Space:** $T_\theta$, $T_{\bar{\theta}}$, and the NCM Renderer all operate in the exact same $D$-dimensional chunk-indexed concept space.
- **Strictly Causal, Zero Masking:** Standard causal execution throughout training and inference—no `[MASK]` tokens, no asymmetrical attention masks, no train/inference gap, and 100% chunk utilization per batch.
- **Chunk-Ending Boundary Semantics:** A dynamic router boundary at byte $t_k$ **terminates** chunk $k = (t_{k-1}, t_k]$. Because $E_{\text{byte}}$ is causal, chunk vector $u_k$ (and concept $h_k$) genuinely summarizes the bytes $(t_{k-1}, t_k]$ that the NCM Renderer decodes for chunk $k$, with JBP firing on byte $t_k$.
- **Strict Hierarchical Bottleneck:** No uncompressed byte-level skip connections from $E_{\text{byte}}$ into $T_\theta$ or the NCM Renderer.
- **Numerical & Initialization Hygiene:** FP32 execution for RMSNorm, router cosine similarity/probabilities, Gated DeltaNet state updates, SIGReg quadrature, and JBP logits; non-identity router init; biased nonlinear entry before normalization for STE router gradients; calibrated JBP bias init ($\text{logit}(1/6)$).

---

## 3. Core Architecture Details

### 3.1 H-Net Dynamic Byte Front-End ($E_{\text{byte}}$)
- **Byte Embedding:** $256 \to 128$ (zero-mean Gaussian, $\sigma = 0.02$).
- **Local Byte Mixer:** 2 causal **Gated DeltaNet** blocks at width 128 (with built-in short causal depthwise conv1d, kernel 4) capturing character, whitespace, indentation, and lexical n-grams.
- **Dynamic Cosine Router:** Projects normalized byte states via bias-free $q_t, k_t$ projections (unit-normalized in FP32); computes boundary probability $p_t$ from adjacent cosine similarity $(q_t, k_{t-1})$; emits binary boundary $b_t = \mathbb{I}[p_t \ge 0.5]$ targeting ~6.0 bytes/chunk (last byte forced to $b_L = 1$).
- **Chunk-Ending Extraction:** Selects representations at boundary bytes $t_k$, applies straight-through confidence weighting ($c_{\text{ste}} = 1 + c - \text{sg}(c)$) followed by a biased nonlinear projection (`Linear(128, D) + bias + GELU`, non-zero bias init) so downstream RMSNorm cannot cancel router gradients, yielding chunk inputs $u_1, \dots, u_K \in \mathbb{R}^D$.

### 3.2 Heavy Unified Backbone ($T_\theta$) — Dense Qwen 4-Style 3:1 Causal Hybrid
- **Repeating 4-Layer Block Pattern (3:1 Hybrid):**
  - **3 × Gated DeltaNet Layers:** Strictly causal linear-complexity delta-rule recurrent state layers maintaining an associative key-value memory matrix per head ($O(N)$ compute, constant inference memory).
  - **1 × Sparse/Full Attention Layer (QSA):** Causal block-pooled sparse attention (block-4 key-pooling indexer for long contexts, collapsing to exact causal GQA on short prototype sequences) providing single-hop non-local retrieval across distant concepts.
- **Feed-Forward Sublayer:** Dense SwiGLU FFN per layer with pre-RMSNorm and residual connections.

### 3.3 Full-Context Causal EMA Target & Dual-Axis SIGReg (Phase 1 Grounding)
- **Target Generation:** $T_{\bar{\theta}}$ (EMA of $T_\theta$, stop-grad) runs causally on $u_1 \dots u_K$, producing contextualized target concepts $y_1 \dots y_K$.
- **Multi-Horizon Randomized-$n$ Residual Prediction:**
  - Always include $n = 1$, plus $M_h$ randomly sampled integer horizons $n \in [2, N_{\max}]$ per step.
  - Lightweight horizon-conditioned residual-delta head takes $(h_k, \text{emb}(n))$ and predicts $\Delta \hat{y}_{k,n} \approx \text{sg}(y_{k+n}) - h_k$ trained with smooth-L1 / cosine loss.
  - Predicted states are intentionally allowed mild semantic ambiguity; surface lexical choice is resolved by the autoregressive NCM byte decoder.
- **Dual-Axis SIGReg (Anti-Collapse & Anti-Clock):**
  - **Batch-Axis SIGReg** (across documents $b = 1 \dots B$ at fixed chunk index $k$): kills input-independent **step-counting clock cheats**.
  - **Sequence-Axis SIGReg** (across chunk indices $k = 1 \dots K$ within each document $b$): kills **prefix-copy cheats** and low-rank drift.
- **Phase 1 Objective:**
  $$\mathcal{L} = (1 - \lambda)\,\mathbb{E}_{n}\!\left[\mathcal{L}_{\text{pred}}\!\left(\hat{y}_{k+n},\, \text{sg}(y_{k+n})\right)\right] + \lambda\left(\mathcal{L}_{\text{SIGReg}}^{\text{batch}}(h) + \mathcal{L}_{\text{SIGReg}}^{\text{seq}}(h)\right) + \alpha\,\mathcal{L}_{\text{ratio}}(p_{\text{router}})$$

### 3.4 Decoupled Upside-Down NCM Byte Renderer (Phase 2)
- **Hard Stop-Gradient Entry:** Operates downstream of permanently frozen $E_{\text{byte}}$ and $T_\theta$.
- **Input Fusion:** Projects active chunk concept $h_k \in \mathbb{R}^D \to \mathbb{R}^{128}$ (RMSNorm), fuses with the 128-d embedding of the previously emitted byte.
- **Streaming Byte Core:** 2 causal **Gated DeltaNet** blocks at width 128 carrying continuous recurrent state across chunk boundaries for seamless grammar and indentation.
- **Dual Heads:** 256-way raw UTF-8 Byte Head + 1-dim Joint Boundary Prediction (JBP) Head (sigmoid in FP32, bias initialized to $\text{logit}(1/6)$). When JBP triggers chunk termination, the conditioning pointer advances from $h_k$ to $h_{k+1}$ while the streaming Gated DeltaNet byte state flows uninterrupted.

---

## 4. Concrete v0.1 Small Stability Prototype Dimensions

| Component | Parameter | v0.1 Prototype Value |
| :--- | :--- | :--- |
| **I/O Alphabet** | Byte Vocabulary | 256 (raw UTF-8 bytes 0–255) |
| **H-Net Front-End ($E_{\text{byte}}$)** | Width & Depth | $d_{\text{byte}} = 128$, 2 Gated DeltaNet blocks (4 heads, head dim 32) |
| **H-Net Router** | Target Compression | ~6.0 bytes / chunk (chunk-ending semantics) |
| **Backbone ($T_\theta$)** | Depth & Pattern | **8 layers** (2× `[3 Gated DeltaNet + 1 QSA]` blocks) |
| **Backbone ($T_\theta$)** | Width & FFN | $D = 256$ (8 heads, head dim 32; dense SwiGLU hidden ~688) |
| **Horizon Head** | Horizon Embedding | 64-d sinusoidal $\log(n+1)$ + 2-layer residual-delta head |
| **NCM Byte Renderer** | Width & Depth | $d_{\text{byte}} = 128$, 2 Gated DeltaNet blocks (4 heads, head dim 32) |
| **NCM Output Heads** | Byte + JBP | 256-way UTF-8 logits + 1-dim JBP logit |
| **Estimated Scale** | Total Parameters | ~10–15M parameters (fast single-GPU stability verification) |

### Experimental Tuning Knobs (Phase 1 Stability Sweeps)
- **Max Horizon $N_{\max}$ & Sample Count $M_h$:** Start with $n = 1$ + 2 random samples from $[2, 8]$, then sweep $N_{\max} \in \{4, 8, 16, 32\}$.
- **SIGReg Weight $\lambda$ & Projection Count $M$:** Sweep $\lambda \in \{0.05, 0.1, 0.2\}$ with $M = 512$ or $1024$ random unit directions.
- **EMA Decay $\tau$:** Cosine schedule from $0.99$ → $0.999$.
- **Router Ratio Loss Weight $\alpha$:** Tune to hold effective compression near 6.0 bytes/chunk without oscillating.

---

## 5. Revision Log

- **Rev 0:** Initialized living plan from v1.0 critique; shifted bulk of model capacity to a central Transformer; logged structural fixes and 5 open decisions.
- **Rev 1:** Collapsed separate Predictor and Backward Encoder into a **single unified Qwen 4-style hybrid backbone** (3× Gated DeltaNet + 1× QSA + fine-grained MoE); switched to **Full-Context EMA Target** paired with **Dual-Axis SIGReg**; locked in chunk-ending boundary semantics.
- **Rev 2:** Removed MoE and expert load-balancing loss; standardized on **dense SwiGLU FFNs**.
- **Rev 3:** Dropped `[MASK]` tokens and interior infilling completely; simplified to **strictly causal, zero-masking multi-horizon prediction**.
- **Rev 4:** Locked in **v0.1 small stability prototype** (8 layers, $D = 256$); set Phase 1 to **multi-horizon partially randomized $n$** with deterministic smooth-L1/cosine regression.
- **Rev 5:** Locked in **Gated DeltaNet** as the unified recurrent primitive across both the H-Net dynamic byte front-end/NCM renderer (preserving H-Net's learnable tokenization) and the 3:1 hybrid backbone; formalized semantic ambiguity delegation to the autoregressive NCM renderer; added v0.1 dimension table and experimental tuning knobs.
- **Rev 6 (Verified Locally on GTX 1080):** Replaced shared-prefix EMA + heavy SIGReg/VICReg whitening (which allowed a smoothly drifting prefix-hash shortcut and over-whitened `mKNN@10`) with **Zero-Overlap Multi-Block Siamese InfoNCE** (4×128B blocks, zero byte overlap between prefix `B_0..B_i` and independently encoded future block `B_j`, light variance floor `var=0.10, cov=0.005`, Muon+AdamW across all stages) + paper-faithful **Multiscale RVQ-VAE + Next-Scale Parallel NCM** (*Kumbong et al., 2026*). Verified locally on held-out `stdlib-eval` vs `Qwen/Qwen2.5-0.5B`: strictly beat `random_init` on **12/12** Platonic metrics (CKA, mKNN@10, RidgeR2 across all 4 layers) plus `+0.999` / `+2.179 bpb` recon/future probe gains.
