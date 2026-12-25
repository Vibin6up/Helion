"""Stage-3 Lorentz Hyperboloid (H^3 subset R^{3,1}) looped spinor core (zero Poincare clipping).

State: x_i = (x_0, x_vec) in R^{3,1} satisfying Minkowski invariant:
    <x, x>_L = -x_0^2 + ||x_vec||^2 = -1/c
Updates apply tangent-space projection + Lorentz exponential map in FP32, avoiding Poincare's
c * ||x||^2 -> 1 boundary instability logged in M3.1 (n008_m3_anisotropy_gepa).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
from torch import Tensor


def _minkowski_dot(u: Tensor, v: Tensor) -> Tensor:
    # u, v: (..., 4) with time component at index 0
    return (-u[..., :1] * v[..., :1]) + (u[..., 1:] * v[..., 1:]).sum(dim=-1, keepdim=True)


def _lorentz_project_time(spatial: Tensor, c: Tensor) -> Tensor:
    t0 = torch.sqrt((1.0 / c) + (spatial * spatial).sum(dim=-1, keepdim=True))
    return torch.cat([t0, spatial], dim=-1)


def _lorentz_exp_map(x: Tensor, v_tan: Tensor, c: Tensor, max_norm: float = 0.6, max_radius: float = 6.0) -> Tensor:
    # v_tan satisfies <x, v_tan>_L == 0, so <v_tan, v_tan>_L >= 0
    v_sq = _minkowski_dot(v_tan, v_tan).clamp(min=1e-12)
    v_norm = torch.sqrt(v_sq)
    scale = torch.clamp(max_norm / v_norm, max=1.0)
    v = v_tan * scale
    sqrt_c = torch.sqrt(c)
    v_n_c = (sqrt_c * torch.sqrt(_minkowski_dot(v, v).clamp(min=1e-12))).clamp(max=2.0)
    x_next = torch.cosh(v_n_c) * x + (torch.sinh(v_n_c) / v_n_c.clamp(min=1e-6)) * v
    sp = x_next[..., 1:]
    # Smooth radial norm bound in ambient R^3 (zero c*||x||^2 -> 1 cancellation!)
    sp_norm = torch.sqrt((sp * sp).sum(dim=-1, keepdim=True) + 1e-12)
    sp = sp * torch.clamp(max_radius / sp_norm, max=1.0)
    return _lorentz_project_time(sp, c)


class LorentzH3Core(nn.Module):
    """Exact Lorentz-model H^3 looped spinor core (spatial state 3*N_s matches 32k tier)."""

    def __init__(self, n_spinors: int = 32, d_in: int = 64, d_out: int = 8, dt: float = 0.25, init_c: float = 1.0) -> None:
        super().__init__()
        self.n_spinors = n_spinors
        self.d_state = 3 * n_spinors
        self.dt = float(dt)

        self.w_core = nn.Parameter(torch.randn(self.d_state, self.d_state) / math.sqrt(self.d_state))
        self.w_in = nn.Parameter(torch.randn(d_in, self.d_state) / math.sqrt(d_in))
        self.w_out = nn.Parameter(torch.randn(self.d_state, d_out) / math.sqrt(self.d_state))
        self.b_core = nn.Parameter(torch.zeros(n_spinors, 3))
        self.omega = nn.Parameter(torch.randn(n_spinors, 3) * 0.1)
        self.step_scale = nn.Parameter(torch.ones(n_spinors, 1))
        self.curv_c = nn.Parameter(torch.full((n_spinors, 1), float(init_c)))

    def max_invariant_error(self, x_lor: Tensor) -> float:
        c = self.curv_c.clamp(min=0.05, max=4.0).unsqueeze(0)
        err = (_minkowski_dot(x_lor, x_lor) + (1.0 / c)).abs().max().item()
        return float(err)

    def forward_ref(
        self,
        x_in: Tensor,
        k_max: int = 8,
        return_trajectory: bool = False,
        return_state: bool = False,
        init_state_delta: Tensor | None = None,
        b_mitosis: Tensor | None = None,
        r_mitosis: Tensor | None = None,
    ):
        b = x_in.shape[0]
        c = self.curv_c.clamp(min=0.05, max=4.0).unsqueeze(0)  # [1, N_s, 1]
        u = (x_in @ self.w_in).view(b, self.n_spinors, 3)
        s0_spatial = torch.zeros((b, self.n_spinors, 3), dtype=x_in.dtype, device=x_in.device)
        if init_state_delta is not None:
            s0_spatial = s0_spatial + init_state_delta
        x = _lorentz_project_time(s0_spatial, c)  # [B, N_s, 4]

        v_final = torch.zeros((b,), dtype=x_in.dtype, device=x_in.device)
        traj = [] if return_trajectory else None
        for _ in range(k_max):
            spatial = x[..., 1:]
            h = (spatial.reshape(b, self.d_state) @ self.w_core).view(b, self.n_spinors, 3)
            h = h + self.b_core.unsqueeze(0) + u
            # Embed driving force into ambient R^{3,1} (0 time component) & project to tangent space T_x H^3
            v_amb = torch.cat([torch.zeros((b, self.n_spinors, 1), dtype=x_in.dtype, device=x_in.device), (self.dt * self.step_scale.unsqueeze(0)) * h], dim=-1)
            v_tan = v_amb + c * _minkowski_dot(x, v_amb) * x
            x_next = _lorentz_exp_map(x, v_tan, c)
            # Exact SO(3) spatial Cayley rotation (preserves Minkowski invariant identically!)
            y = x_next[..., 1:]
            a = 0.5 * self.omega.unsqueeze(0)
            a2 = (a * a).sum(dim=-1, keepdim=True)
            ay = (a * y).sum(dim=-1, keepdim=True)
            axy = torch.linalg.cross(a, y, dim=-1)
            y_rot = ((1.0 - a2) * y + 2.0 * ay * a + 2.0 * axy) / (1.0 + a2)
            x_rot = torch.cat([x_next[..., :1], y_rot], dim=-1)

            diff = x_rot[..., 1:] - spatial
            v_final = (diff * diff).sum(dim=(1, 2))
            x = x_rot
            if traj is not None:
                traj.append(x[..., 1:])

        out = x[..., 1:].reshape(b, self.d_state) @ self.w_out
        if return_trajectory:
            return out, torch.stack(traj, dim=1), v_final  # type: ignore[arg-type]
        if return_state:
            return out, x, v_final
        return out
