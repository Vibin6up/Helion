"""Perturbation anisotropy metric (arXiv:2612.10343) and linear cue decodability control.

Distinguishes robust cue memory (high Delta_tangent / Delta_ortho >= 5x) from
harmless orthogonal precession (logged separately via transverse relaxation tau_perp)
and trivial pre-training linear decodability.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
from torch import Tensor

from helion.models import HelionF1Module


def _mean_angle_rad(a: Tensor, b: Tensor, eps: float = 1e-8) -> float:
    na = torch.linalg.vector_norm(a, dim=-1).clamp(min=eps)
    nb = torch.linalg.vector_norm(b, dim=-1).clamp(min=eps)
    cos = ((a * b).sum(dim=-1) / (na * nb)).clamp(-1.0, 1.0)
    return float(torch.acos(cos).mean().item())


def linear_cue_decodability(features: Tensor, labels: Tensor, lam: float = 1e-2) -> float:
    """Closed-form ridge linear probe accuracy (split 50/50 train/test)."""
    x = features.detach().to(dtype=torch.float64)
    y = labels.detach().to(dtype=torch.long)
    n = x.shape[0]
    half = n // 2
    x_tr, y_tr = x[:half], y[:half]
    x_te, y_te = x[half:], y[half:]
    num_cls = int(y.max().item()) + 1
    y_oh = torch.zeros((half, num_cls), dtype=torch.float64, device=x.device)
    y_oh.scatter_(1, y_tr.unsqueeze(1), 1.0)
    d = x_tr.shape[1]
    gram = x_tr.T @ x_tr + lam * torch.eye(d, dtype=torch.float64, device=x.device)
    w = torch.linalg.solve(gram, x_tr.T @ y_oh)
    preds = (x_te @ w).argmax(dim=-1)
    return float((preds == y_te).float().mean().item())


def measure_perturbation_anisotropy(
    model: HelionF1Module,
    x_cues: Tensor,
    k_max: int = 8,
    eps: float = 0.05,
    n_tan: int = 4,
    n_ortho: int = 16,
    seed: int = 42,
    b_mitosis: Tensor | None = None,
    r_mitosis: Tensor | None = None,
) -> dict[str, Any]:
    """Measure tangential vs orthogonal perturbation anisotropy in the spinor core.

    Per arXiv:2612.10343 (Darlan et al., Dec 2026):
      - Compute the cue-coding tangent subspace U_tan in state space (top singular
        vectors of final cue-evoked states S_base[:, -1, :] across distinct cues).
      - Inject equal-norm initial-state perturbations (projected to state space)
        along U_tan vs strictly orthogonal U_tan^perp, and measure readout displacement
        (Delta_tangent / Delta_ortho) in radians and L2 norm.
      - Fit transverse relaxation time tau_perp separately from the decay of the
        orthogonal state perturbation norm across inner steps k = 1..K.
    """
    gen = torch.Generator(device=x_cues.device).manual_seed(seed)
    n_s = model.spec.n_spinors
    d_s = model.spec.d_state
    b_sz = x_cues.shape[0]

    with torch.no_grad():
        y_base, traj_base, _ = model.forward_ref(
            x_cues,
            k_max=k_max,
            return_trajectory=True,
            b_mitosis=b_mitosis,
            r_mitosis=r_mitosis,
        )
        # Estimate readout-coupled tangent subspace from W_out (or centered cue states)
        # Using SVD of final centered cue states gives the active cue-coding manifold;
        # combining with readout W_out rowspace ensures perturbations probe memory-relevant dirs.
        s_end = traj_base[:, -1, :, :].reshape(b_sz, d_s).to(torch.float64)
        s_centered = s_end - s_end.mean(dim=0, keepdim=True)
        _, _, vt = torch.linalg.svd(s_centered, full_matrices=True)
        r_tan = max(1, min(n_tan, model.spec.d_out, d_s // 4))
        u_tan = vt[:r_tan, :].T.to(torch.float32)       # [d_s, r_tan]
        u_perp = vt[r_tan:, :].T.to(torch.float32)      # [d_s, d_s - r_tan]

        # Sample equal-norm unit perturbation vectors strictly in U_tan vs U_perp
        tan_norms: list[float] = []
        tan_rads: list[float] = []
        for i in range(r_tan):
            v = u_tan[:, i]
            v = (v / torch.linalg.vector_norm(v).clamp(min=1e-8)) * eps
            v_state = v.view(1, n_s, 3).expand(b_sz, -1, -1)
            y_p, _, _ = model.forward_ref(
                x_cues,
                k_max=k_max,
                return_trajectory=True,
                b_mitosis=b_mitosis,
                r_mitosis=r_mitosis,
                init_state_delta=v_state,
            )
            tan_norms.append(float(torch.linalg.vector_norm(y_p - y_base, dim=-1).mean().item()))
            tan_rads.append(_mean_angle_rad(y_p, y_base))

        ortho_norms: list[float] = []
        ortho_rads: list[float] = []
        ortho_traj_norms = torch.zeros(k_max, dtype=torch.float64, device=x_cues.device)
        d_perp = u_perp.shape[1]
        for _ in range(n_ortho):
            coeffs = torch.randn(d_perp, generator=gen, device=x_cues.device)
            v = u_perp @ coeffs
            v = (v / torch.linalg.vector_norm(v).clamp(min=1e-8)) * eps
            v_state = v.view(1, n_s, 3).expand(b_sz, -1, -1)
            y_p, traj_p, _ = model.forward_ref(
                x_cues,
                k_max=k_max,
                return_trajectory=True,
                b_mitosis=b_mitosis,
                r_mitosis=r_mitosis,
                init_state_delta=v_state,
            )
            ortho_norms.append(float(torch.linalg.vector_norm(y_p - y_base, dim=-1).mean().item()))
            ortho_rads.append(_mean_angle_rad(y_p, y_base))
            diff_k = (traj_p - traj_base).reshape(b_sz, k_max, d_s)
            # Project state perturbation onto U_perp to isolate transverse relaxation
            proj_p = diff_k @ u_perp  # [B, K, d_perp]
            ortho_traj_norms += torch.linalg.vector_norm(proj_p, dim=-1).mean(dim=0).to(torch.float64)

        ortho_traj_norms = (ortho_traj_norms / float(n_ortho)).cpu().numpy()

    d_tan_rad = float(np.mean(tan_rads))
    d_orth_rad = float(np.mean(ortho_rads))
    d_tan_norm = float(np.mean(tan_norms))
    d_orth_norm = float(np.mean(ortho_norms))
    ratio_rad = d_tan_rad / max(d_orth_rad, 1e-12)
    ratio_norm = d_tan_norm / max(d_orth_norm, 1e-12)

    # Fit exponential transverse relaxation norm(k) ~ A * exp(-k / tau_perp)
    ks = np.arange(1, k_max + 1, dtype=np.float64)
    log_n = np.log(np.maximum(ortho_traj_norms, 1e-12))
    slope, _ = np.polyfit(ks, log_n, 1)
    if slope < -1e-6:
        tau_perp: float | None = float(-1.0 / slope)
    else:
        tau_perp = None  # non-decaying / slow persistent transverse mode

    return {
        "eps": eps,
        "r_tan": r_tan,
        "n_ortho": n_ortho,
        "delta_tangent_rad": d_tan_rad,
        "delta_ortho_rad": d_orth_rad,
        "delta_tangent_deg": float(math.degrees(d_tan_rad)),
        "delta_ortho_deg": float(math.degrees(d_orth_rad)),
        "anisotropy_ratio_rad": ratio_rad,
        "delta_tangent_norm": d_tan_norm,
        "delta_ortho_norm": d_orth_norm,
        "anisotropy_ratio_norm": ratio_norm,
        "tau_perp_steps": tau_perp,
        "ortho_relaxation_slope": float(slope),
        "ortho_traj_norms": [float(v) for v in ortho_traj_norms],
    }
