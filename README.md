# Byte-Level Causal Text-JEPA (v0.1 Stability Prototype)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/StillPillWill/byte-text-jepa/blob/main/colab_stability_test.ipynb)

Tokenizer-free, purely causal, continuous-concept Text-JEPA operating directly on raw UTF-8 bytes (`0–255`), paired with a gradient-isolated Upside-Down NCM byte renderer.

See [architecture_plan.md](architecture_plan.md) for the full design specification.

## Architecture Summary (v0.1 — ~7.2M Core Params)
- **H-Net Dynamic Byte Front-End (`E_byte`):** 2× causal Gated DeltaNet (`d_byte=128`) + FP32 dynamic cosine router with chunk-ending semantics (~6.0 bytes/chunk) and biased nonlinear STE entry.
- **Dense Qwen 4-Style 3:1 Causal Hybrid Backbone (`T_theta`):** 8 layers = 2× `[3× Gated DeltaNet + 1× QSA]` (`d_model=256`, dense SwiGLU).
- **Full-Context Causal EMA Target (`T_bar`) + Dual-Axis SIGReg:** Multi-horizon randomized-$n$ residual-delta prediction stabilized by batch-axis SIGReg (kills step-counting clock cheats) and sequence-axis SIGReg (kills prefix-copy & collapse).
- **Gradient-Isolated Upside-Down NCM Byte Renderer:** 2× streaming Gated DeltaNet (`d_byte=128`) + 256-way Byte Head + JBP Head behind a hard `.detach()` boundary.

## Quick Start (Google Colab T4)
Click the **Open In Colab** badge above, switch runtime to **T4 GPU**, and run all cells — the notebook automatically clones this repo, installs dependencies, runs `pytest`, logs into W&B, and starts training on Python code (`codeparrot/codeparrot-clean`).

## Local Tests & Smoke Test
```bash
pip install -r requirements.txt
pytest -v tests/test_architecture.py
python train_stability.py --dataset stdlib --steps 30 --wandb-mode disabled
```
