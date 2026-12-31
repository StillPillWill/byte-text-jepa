import math
from typing import Iterable, List, Tuple

import torch
import torch.nn as nn


def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """5-step quintic Newton-Schulz iteration to orthogonalize 2D gradient matrix G (FP32)."""
    assert G.ndim == 2
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.float()
    transposed = X.shape[0] > X.shape[1]
    if transposed:
        X = X.T
    X = X / (X.norm() + 1e-7)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X


class Muon(torch.optim.Optimizer):
    """Muon optimizer (Jordan et al.): Newton-Schulz orthogonalized Nesterov momentum for 2D hidden matrices."""

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 0.015,
        momentum: float = 0.95,
        nesterov: bool = True,
        weight_decay: float = 0.01,
        ns_steps: int = 5,
    ) -> None:
        defaults = dict(
            lr=lr,
            momentum=momentum,
            nesterov=nesterov,
            weight_decay=weight_decay,
            ns_steps=ns_steps,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            beta = group["momentum"]
            nesterov = group["nesterov"]
            wd = group["weight_decay"]
            ns_steps = group["ns_steps"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                if g.ndim != 2:
                    raise ValueError(f"Muon only supports 2D matrices, got shape {tuple(p.shape)}")

                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(g, dtype=torch.float32)

                buf = state["momentum_buffer"]
                buf.mul_(beta).add_(g.float())
                update = g.float().add(buf, alpha=beta) if nesterov else buf

                orth = zeropower_via_newtonschulz5(update, steps=ns_steps)
                # Aspect-ratio scaling so rectangular SwiGLU / GQA matrices keep consistent update RMS
                scale = math.sqrt(max(1.0, float(p.shape[0]) / float(p.shape[1])))

                if wd != 0.0:
                    p.data.mul_(1.0 - lr * wd)
                p.data.add_(orth.to(p.dtype), alpha=-lr * scale)

        return loss


def build_muon_adamw_optimizers(
    module: nn.Module,
    muon_lr: float = 0.015,
    adamw_lr: float = 1e-3,
    muon_wd: float = 0.01,
    adamw_wd: float = 0.01,
) -> List[torch.optim.Optimizer]:
    """Build [Muon (2D hidden linear matrices), AdamW (embeddings/1D/conv/heads/gates)] for any module."""
    muon_params: List[nn.Parameter] = []
    adamw_params: List[nn.Parameter] = []

    for name, p in module.named_parameters():
        if not p.requires_grad:
            continue
        is_hidden_2d = (
            p.ndim == 2
            and "emb" not in name
            and "head" not in name
            and ".a_proj." not in name
            and ".b_proj." not in name
        )
        if is_hidden_2d:
            muon_params.append(p)
        else:
            adamw_params.append(p)

    opts: List[torch.optim.Optimizer] = []
    if muon_params:
        opts.append(Muon(muon_params, lr=muon_lr, momentum=0.95, weight_decay=muon_wd))
    if adamw_params:
        opts.append(
            torch.optim.AdamW(
                adamw_params, lr=adamw_lr, betas=(0.9, 0.95), weight_decay=adamw_wd
            )
        )
    return opts


def partition_muon_and_adamw_params(
    model: nn.Module,
) -> Tuple[List[nn.Parameter], List[nn.Parameter]]:
    """Split Phase 1 JEPA core parameters into:
      - muon_params: 2D hidden linear matrices in byte_frontend & backbone (excluding embeddings, convs, timescale gates)
      - adamw_params: embeddings, norms, biases, conv1d, timescale gates (a_proj, b_proj, A_log, dt_bias), and horizon_head
    """
    muon_params: List[nn.Parameter] = []
    adamw_params: List[nn.Parameter] = []

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        # Only Phase 1 core modules (exclude EMA and probes)
        if not (
            name.startswith("byte_frontend.")
            or name.startswith("backbone.")
            or name.startswith("horizon_head.")
            or name == "log_temp"
        ):
            continue

        is_hidden_2d = (
            p.ndim == 2
            and not name.startswith("horizon_head.")
            and "byte_emb" not in name
            and ".a_proj." not in name
            and ".b_proj." not in name
        )
        if is_hidden_2d:
            muon_params.append(p)
        else:
            adamw_params.append(p)

    return muon_params, adamw_params
