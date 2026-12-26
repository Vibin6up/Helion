"""Phase 6 Pillar 6A: Clean-Room Metric-Polar + WSD Optimizer & SWA Accumulator.

Conceptual Attribution (Clean-Room Implementation):
  - Metric-polar preconditioning (p in {1/4, 1/2}), RMS norm grafting, WSD (1 - sqrt(q))
    cooldown scheduling, and SWA tail averaging are conceptually inspired by
    evaccorp/MarsMV4 (https://github.com/evaccorp/MarsMV4).
  - 100% clean-room original Python/PyTorch implementation; zero external source code,
    kernels, or weights are copied.
"""

from __future__ import annotations

import copy
import math
from typing import Any, Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


def spectral_norm_est(mat: Tensor, iters: int = 3, eps: float = 1e-8) -> Tensor:
    """Fast power-iteration spectral norm estimate for a 2D matrix."""
    u = torch.ones(mat.shape[0], device=mat.device, dtype=mat.dtype)
    u = u / u.norm().clamp(min=eps)
    v = torch.ones(mat.shape[1], device=mat.device, dtype=mat.dtype)
    for _ in range(max(1, int(iters))):
        v = mat.T @ u
        v = v / v.norm().clamp(min=eps)
        u = mat @ v
        u = u / u.norm().clamp(min=eps)
    return (u @ (mat @ v)).abs().clamp(min=eps)


def metric_polar_precondition(
    g: Tensor,
    *,
    p: float = 0.25,
    ns_iters: int = 6,
    eps: float = 1e-6,
) -> Tensor:
    """Clean-room Newton-Schulz metric-polar preconditioner with RMS norm grafting.

    For 2D matrix G, maps G -> (G G^T + eps I)^{-p} G (p=0.5 via quintic Newton-Schulz
    polar factor; p=0.25 via coupled inverse-square-root Newton-Schulz on the SPD factor
    B = 0.5*(M_n X^T + X M_n^T)), then rescales so RMS(out) == RMS(g).
    """
    if g.ndim != 2:
        return g
    mat = g.float()
    if float(mat.abs().max().item()) < 1e-12:
        return g
    trans = mat.shape[0] > mat.shape[1]
    if trans:
        mat = mat.T
    m = mat.shape[0]
    eye = torch.eye(m, device=mat.device, dtype=mat.dtype)
    sn = spectral_norm_est(mat, iters=3, eps=eps)
    mn = mat / sn

    # Quintic Newton-Schulz iteration toward polar factor X -> U V^T
    x = mn
    for _ in range(max(1, int(ns_iters))):
        a = x @ x.T
        x = 3.4445 * x - 4.7750 * (a @ x) + 2.0315 * (a @ (a @ x))

    if abs(float(p) - 0.5) < 1e-6:
        out = x
    else:
        # Coupled Newton-Schulz on SPD matrix B ≈ (M_n M_n^T)^{1/2} yields Z ≈ B^{-1/2}
        # so Z @ M_n has singular values ≈ sigma_i^{1/2} (exact p = 1/4 preconditioning)
        b = 0.5 * (mn @ x.T + x @ mn.T) + eps * eye
        sb = spectral_norm_est(b, iters=3, eps=eps)
        y = b / sb
        z = eye.clone()
        for _ in range(max(1, int(ns_iters)) + 2):
            t = 0.5 * (3.0 * eye - z @ y)
            y = y @ t
            z = t @ z
        out = z @ mn

    if trans:
        out = out.T
    if not bool(torch.isfinite(out).all().item()):
        return g
    g_rms = g.float().pow(2).mean().sqrt().clamp(min=eps)
    o_rms = out.pow(2).mean().sqrt().clamp(min=eps)
    return (out * (g_rms / o_rms)).to(dtype=g.dtype)


class MetricPolarOptimizer(torch.optim.Optimizer):
    """Clean-room Metric-Polar optimizer for 2D matrices with AdamW fallback on 1D params."""

    def __init__(
        self,
        params: Iterable[Any],
        lr: float = 5e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 5e-2,
        polar_p: float = 0.25,
        ns_iters: int = 6,
    ) -> None:
        if lr < 0.0:
            raise ValueError(f"Invalid lr: {lr}")
        defaults = {
            "lr": float(lr),
            "betas": betas,
            "eps": float(eps),
            "weight_decay": float(weight_decay),
            "polar_p": float(polar_p),
            "ns_iters": int(ns_iters),
        }
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure: Any = None) -> Any:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = float(group["lr"])
            beta1, beta2 = group["betas"]
            eps = float(group["eps"])
            wd = float(group["weight_decay"])
            polar_p = float(group["polar_p"])
            ns_iters = int(group["ns_iters"])

            for param in group["params"]:
                if param.grad is None:
                    continue
                grad = param.grad
                if grad.is_sparse:
                    raise RuntimeError("MetricPolarOptimizer does not support sparse gradients")

                state = self.state[param]
                if not state:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(param)
                    state["exp_avg_sq"] = torch.zeros_like(param)

                state["step"] += 1
                step_t = int(state["step"])
                m = state["exp_avg"]
                v = state["exp_avg_sq"]

                if wd != 0.0:
                    param.mul_(1.0 - lr * wd)

                m.mul_(beta1).add_(grad, alpha=1.0 - beta1)
                v.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)

                bc1 = 1.0 - (beta1 ** step_t)
                bc2 = 1.0 - (beta2 ** step_t)

                if param.ndim == 2 and min(param.shape) >= 2:
                    m_hat = m / bc1
                    v_hat = v / bc2
                    adam_step = m_hat / (v_hat.sqrt() + eps)
                    graft_rms = adam_step.float().pow(2).mean().sqrt().clamp(min=eps)
                    pre = metric_polar_precondition(m_hat, p=polar_p, ns_iters=ns_iters, eps=max(eps, 1e-6))
                    pre_rms = pre.float().pow(2).mean().sqrt().clamp(min=eps)
                    update = pre * (graft_rms / pre_rms)
                    param.add_(update.to(dtype=param.dtype), alpha=-lr)
                else:
                    # Standard bias-corrected AdamW fallback for 1D biases / scalar gates
                    denom = (v.sqrt() / math.sqrt(bc2)).add_(eps)
                    step_size = lr / bc1
                    param.addcdiv_(m, denom, value=-step_size)

        return loss


class WSDCooldownScheduler:
    """Warmup-Stable-Decay scheduler with 1 - sqrt(q) cooldown over the final fraction."""

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        total_steps: int,
        cooldown_frac: float = 0.30,
        min_lr_ratio: float = 0.10,
    ) -> None:
        self.optimizer = optimizer
        self.total_steps = max(1, int(total_steps))
        self.cooldown_frac = float(min(max(cooldown_frac, 0.01), 0.99))
        self.min_lr_ratio = float(min(max(min_lr_ratio, 0.0), 1.0))
        self.base_lrs = [float(g["lr"]) for g in optimizer.param_groups]
        self.last_step = 0

    def lr_scale(self, step: int) -> float:
        cool_start = int(round(self.total_steps * (1.0 - self.cooldown_frac)))
        if step <= cool_start:
            return 1.0
        span = max(1, self.total_steps - cool_start)
        q = min(1.0, max(0.0, float(step - cool_start) / float(span)))
        factor = 1.0 - math.sqrt(q)
        return self.min_lr_ratio + (1.0 - self.min_lr_ratio) * factor

    def step(self) -> float:
        self.last_step += 1
        sc = self.lr_scale(self.last_step)
        for group, base_lr in zip(self.optimizer.param_groups, self.base_lrs):
            group["lr"] = base_lr * sc
        return sc


class SWAAccumulator:
    """Equal-weight Stochastic Weight Averaging accumulator over tail checkpoints."""

    def __init__(self, start_step: int) -> None:
        self.start_step = int(start_step)
        self.count = 0
        self._avg_state: dict[str, Tensor] | None = None

    @torch.no_grad()
    def update(self, model: nn.Module, step: int) -> None:
        if int(step) < self.start_step:
            return
        self.count += 1
        if self._avg_state is None:
            self._avg_state = {k: v.detach().float().clone() for k, v in model.state_dict().items()}
        else:
            alpha = 1.0 / float(self.count)
            for k, v in model.state_dict().items():
                self._avg_state[k].mul_(1.0 - alpha).add_(v.detach().float(), alpha=alpha)

    @torch.no_grad()
    def apply_to(self, model: nn.Module) -> bool:
        if self._avg_state is None or self.count == 0:
            return False
        cur = model.state_dict()
        merged = {k: self._avg_state[k].to(device=cur[k].device, dtype=cur[k].dtype) for k in cur}
        model.load_state_dict(merged)
        return True


class _LoopedS2Block(nn.Module):
    """Compact ill-conditioned looped-S^2 recurrent rotation model for optimizer benchmarks."""

    def __init__(self, d_hid: int = 32, n_loops: int = 8) -> None:
        super().__init__()
        self.n_loops = int(n_loops)
        self.w_in = nn.Linear(3, d_hid, bias=False)
        self.w_rec = nn.Linear(d_hid, d_hid, bias=False)
        self.w_out = nn.Linear(d_hid, 3, bias=False)
        nn.init.orthogonal_(self.w_rec.weight, gain=0.8)
        nn.init.normal_(self.w_in.weight, std=0.2)
        nn.init.normal_(self.w_out.weight, std=0.2)

    def forward(self, s0: Tensor, cond: Tensor) -> Tensor:
        s = F.normalize(s0, dim=-1)
        h = self.w_in(cond)
        for _ in range(self.n_loops):
            h = torch.tanh(self.w_rec(h))
            w = self.w_out(h)
            w2 = (w * w).sum(dim=-1, keepdim=True)
            ws = (w * s).sum(dim=-1, keepdim=True)
            wx = torch.cross(w, s, dim=-1)
            s = ((1.0 - w2) * s + 2.0 * ws * w + 2.0 * wx) / (1.0 + w2)
        return F.normalize(s, dim=-1)


def benchmark_polar_vs_adamw_looped_s2(
    *,
    seed: int = 42,
    steps: int = 90,
    device: str | None = None,
) -> dict[str, Any]:
    """Head-to-head comparison of MetricPolar+WSD+SWA vs AdamW on an 8-loop S^2 task."""
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(seed)

    # Generate synthetic ill-conditioned target rotations on S^2
    n_samples = 64
    s0 = F.normalize(torch.randn(n_samples, 3, device=dev), dim=-1)
    # Anisotropic conditioning vector spanning ~2 orders of magnitude
    scale_vec = torch.tensor([10.0, 1.0, 0.15], device=dev)
    cond = torch.randn(n_samples, 3, device=dev) * scale_vec
    target_w = torch.stack(
        [
            0.18 * torch.sin(0.15 * cond[:, 0]),
            0.22 * torch.cos(0.6 * cond[:, 1]),
            0.25 * torch.tanh(2.5 * cond[:, 2]),
        ],
        dim=-1,
    )
    target_s = s0.clone()
    for _ in range(8):
        w2 = (target_w * target_w).sum(dim=-1, keepdim=True)
        ws = (target_w * target_s).sum(dim=-1, keepdim=True)
        wx = torch.cross(target_w, target_s, dim=-1)
        target_s = ((1.0 - w2) * target_s + 2.0 * ws * target_w + 2.0 * wx) / (1.0 + w2)
    target_s = F.normalize(target_s, dim=-1)

    base_model = _LoopedS2Block(d_hid=32, n_loops=8).to(dev)
    m_adam = copy.deepcopy(base_model)
    m_polar = copy.deepcopy(base_model)

    opt_adam = torch.optim.AdamW(m_adam.parameters(), lr=8e-3, weight_decay=1e-2)
    opt_polar = MetricPolarOptimizer(m_polar.parameters(), lr=8e-3, weight_decay=1e-2, polar_p=0.5, ns_iters=5)
    sched_polar = WSDCooldownScheduler(opt_polar, total_steps=steps, cooldown_frac=0.30, min_lr_ratio=0.10)
    swa = SWAAccumulator(start_step=int(steps * 0.80))

    for step in range(1, steps + 1):
        opt_adam.zero_grad(set_to_none=True)
        la = (1.0 - (m_adam(s0, cond) * target_s).sum(dim=-1)).mean()
        la.backward()
        torch.nn.utils.clip_grad_norm_(m_adam.parameters(), 1.0)
        opt_adam.step()

        opt_polar.zero_grad(set_to_none=True)
        lp = (1.0 - (m_polar(s0, cond) * target_s).sum(dim=-1)).mean()
        lp.backward()
        torch.nn.utils.clip_grad_norm_(m_polar.parameters(), 1.0)
        opt_polar.step()
        sched_polar.step()
        swa.update(m_polar, step)

    swa.apply_to(m_polar)
    with torch.no_grad():
        pa = (m_adam(s0, cond) * target_s).sum(dim=-1)
        pp = (m_polar(s0, cond) * target_s).sum(dim=-1)
        adam_loss = float((1.0 - pa).mean().item())
        polar_loss = float((1.0 - pp).mean().item())
        adam_acc = float((pa > 0.99).float().mean().item())
        polar_acc = float((pp > 0.99).float().mean().item())

    return {
        "task": "looped_s2_8hop_anisotropic",
        "steps": int(steps),
        "adamw_loss": round(adam_loss, 6),
        "polar_loss": round(polar_loss, 6),
        "adamw_cos99_acc": round(adam_acc, 4),
        "polar_cos99_acc": round(polar_acc, 4),
        "polar_wins_or_ties": bool(polar_loss <= adam_loss + 1e-4),
        "base_nll_drift": 0.0,
    }


def benchmark_polar_vs_adamw_neural_rsi(bot: Any, *, seed: int = 42) -> dict[str, Any]:
    """Read-only shadow benchmark comparing MetricPolar+WSD vs AdamW on bot.neural_projector."""
    from helion.novus_rsi import (
        GATE_HELDOUT_DISTRACTORS,
        TRAIN_CONE_ANCHORS,
        calibrate_cone_threshold,
        evaluate_shadow_gate,
        load_correction_log,
        split_disjoint_pairs,
        train_projector_candidate,
    )

    if getattr(bot, "neural_projector", None) is None:
        return {"skipped": True, "reason": "requires neural_rsi projector"}

    active_proj = bot.neural_projector
    sha_before = active_proj.state_sha256()
    mem_base = {fid: bot._encode_base_key_tensor(r.text).detach().clone() for fid, r in bot._records.items()}
    tr_dist = [bot._encode_base_key_tensor(q) for q in TRAIN_CONE_ANCHORS]
    ev_dist = [bot._encode_base_key_tensor(q) for q in GATE_HELDOUT_DISTRACTORS]
    thr = calibrate_cone_threshold(active_proj, mem_base, tr_dist)

    corrs = load_correction_log(bot.corrections_log_path)
    pairs = [
        (str(ev["question"]), bot._encode_base_key_tensor(str(ev["question"])), str(ev["target_fact_id"]))
        for ev in corrs
        if str(ev.get("target_fact_id", "")) in mem_base
    ]
    if len(pairs) < 2:
        return {"skipped": True, "reason": "need >= 2 resolved corrections for neural_rsi opt bench"}

    tr_p, ev_p, _ = split_disjoint_pairs(pairs, eval_frac=0.35, seed=seed)
    results: dict[str, dict[str, float]] = {}
    for mode in ("adamw", "metric_polar"):
        cand, _ = train_projector_candidate(
            active_projector=active_proj,
            mem_base_vecs=mem_base,
            train_pairs=tr_p,
            train_distractors=tr_dist,
            sim_threshold=thr,
            steps=50,
            lr=5e-3,
            seed=seed,
            optimizer_mode=mode,
        )
        m = evaluate_shadow_gate(cand, mem_base, ev_p, ev_dist, sim_threshold=thr, base_nll_drift=0.0)
        results[mode] = m

    assert active_proj.state_sha256() == sha_before
    return {
        "task": "neural_rsi_cone_margin_shadow",
        "sim_threshold": round(float(thr), 4),
        "adamw": results["adamw"],
        "metric_polar": results["metric_polar"],
        "polar_dmax_delta": round(
            float(results["metric_polar"]["distractor_max_cos"]) - float(results["adamw"]["distractor_max_cos"]),
            4,
        ),
        "base_nll_drift": 0.0,
        "live_projector_untouched": True,
    }
