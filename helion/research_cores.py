"""Milestone 3.2 & Gate 1 research core architectures (PyTorch fp32).

Includes:
  - S2NegEigCore: S^2 Cayley-LLG + Negative-Eigenvalue Householder reflection gate beta in (0, 2]
                  (Grazzi et al., 2025) + optional Phantom/JFB gradient truncation (k_grad steps)
  - SeqDeltaNetCore: sequential token-by-token DeltaNet with beta in (0, 1] vs beta in (0, 2]
  - LRURingCore: complex diagonal polar recurrence with small-phase ring init (Orvieto et al., 2023)
  - RGLRUCore: real-valued input-gated diagonal recurrence baseline (Griffin/Hawk, De et al., 2024)
  - RadialDyTCore: phase-preserving Radial Dynamic Tanh stabilization (Zhu et al., CVPR 2025)
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class S2NegEigCore(nn.Module):
    """Looped S^2 Cayley-LLG core with optional beta in (0, 2] reflection & Phantom/JFB."""

    def __init__(
        self,
        n_spinors: int = 32,
        d_in: int = 64,
        d_out: int = 8,
        dt: float = 0.25,
        use_neg_eig: bool = True,
        jfb_grad_steps: int | None = None,
    ) -> None:
        super().__init__()
        self.n_spinors = n_spinors
        self.d_state = 3 * n_spinors
        self.dt = float(dt)
        self.use_neg_eig = bool(use_neg_eig)
        self.jfb_grad_steps = jfb_grad_steps

        self.w_core = nn.Parameter(torch.randn(self.d_state, self.d_state) / math.sqrt(self.d_state))
        self.w_in = nn.Parameter(torch.randn(d_in, self.d_state) / math.sqrt(d_in))
        self.w_out = nn.Parameter(torch.randn(self.d_state, d_out) / math.sqrt(self.d_state))
        self.b_core = nn.Parameter(torch.zeros(n_spinors, 3))
        self.omega = nn.Parameter(torch.randn(n_spinors, 3) * 0.1)
        self.gamma = nn.Parameter(torch.ones(n_spinors, 1))
        self.alpha = nn.Parameter(torch.full((n_spinors, 1), 0.2))
        if use_neg_eig:
            # Input-dependent reflection gate beta = 2 * sigmoid(...) in (0, 2] spanning [-1, 1]
            self.w_beta = nn.Parameter(torch.randn(self.d_state, n_spinors) * 0.05)
            self.b_beta = nn.Parameter(torch.zeros(n_spinors))
            self.w_axis = nn.Parameter(torch.randn(self.d_state, self.d_state) / math.sqrt(self.d_state))

    def _step(self, s: Tensor, u: Tensor) -> Tensor:
        b = s.shape[0]
        h = (s.reshape(b, self.d_state) @ self.w_core).view(b, self.n_spinors, 3)
        h = h + self.b_core.unsqueeze(0) + u + self.omega.unsqueeze(0)
        sxh = torch.linalg.cross(s, h, dim=-1)
        d = (0.5 * self.dt) * (self.gamma.unsqueeze(0) * h + self.alpha.unsqueeze(0) * sxh)
        d2 = (d * d).sum(dim=-1, keepdim=True)
        ds = (d * s).sum(dim=-1, keepdim=True)
        dxs = torch.linalg.cross(d, s, dim=-1)
        s_rot = ((1.0 - d2) * s + 2.0 * ds * d + 2.0 * dxs) / (1.0 + d2)

        if self.use_neg_eig:
            # Norm-preserving Householder reflection: (I - beta * k k^T) s, beta in (0, 2]
            # Eigenvalues along k are (1 - beta) in [-1, 1]; zero extra state bytes!
            h_flat = h.reshape(b, self.d_state)
            beta = 2.0 * torch.sigmoid(h_flat @ self.w_beta + self.b_beta).unsqueeze(-1)  # [B, N_s, 1]
            k_raw = (h_flat @ self.w_axis).view(b, self.n_spinors, 3)
            k_hat = k_raw / torch.linalg.vector_norm(k_raw, dim=-1, keepdim=True).clamp(min=1e-6)
            proj = (k_hat * s_rot).sum(dim=-1, keepdim=True)
            s_rot = s_rot - beta * proj * k_hat
        return s_rot

    def forward(self, x_in: Tensor, k_max: int = 16) -> Tensor:
        b = x_in.shape[0]
        u = (x_in @ self.w_in).view(b, self.n_spinors, 3)
        s = torch.zeros((b, self.n_spinors, 3), dtype=x_in.dtype, device=x_in.device)
        s[..., 2] = 1.0
        cutoff = (k_max - self.jfb_grad_steps) if (self.jfb_grad_steps is not None and self.jfb_grad_steps < k_max) else 0
        for k in range(k_max):
            if cutoff > 0 and k < cutoff:
                with torch.no_grad():
                    s = self._step(s, u)
            else:
                if cutoff > 0 and k == cutoff:
                    s = s.detach()
                s = self._step(s, u)
        return s.reshape(b, self.d_state) @ self.w_out


class SeqDeltaNetCore(nn.Module):
    """Sequential token-by-token DeltaNet state tracker (beta in (0,1] vs (0,2]).

    Clean test of Grazzi et al. (2025) negative-eigenvalue theorem on non-abelian S_5 sequences.
    """

    def __init__(
        self,
        vocab_in: int = 8,
        d_k: int = 32,
        d_v: int = 32,
        d_out: int = 5,
        neg_eig: bool = True,
    ) -> None:
        super().__init__()
        self.d_k = d_k
        self.d_v = d_v
        self.neg_eig = bool(neg_eig)
        self.emb = nn.Embedding(vocab_in, d_k)
        self.w_k = nn.Linear(d_k, d_k, bias=False)
        self.w_v = nn.Linear(d_k, d_v, bias=False)
        self.w_b = nn.Linear(d_k, 1, bias=True)
        self.w_q = nn.Parameter(torch.randn(d_k) / math.sqrt(d_k))
        self.head = nn.Linear(d_v, d_out)

    def forward(self, tok_seq: Tensor) -> Tensor:
        # tok_seq: [B, T] int64
        b, t_len = tok_seq.shape
        x = self.emb(tok_seq)
        k_all = F.normalize(self.w_k(x), dim=-1)  # [B, T, d_k]
        v_all = self.w_v(x)                       # [B, T, d_v]
        gate_raw = torch.sigmoid(self.w_b(x))     # [B, T, 1]
        beta_all = (2.0 * gate_raw) if self.neg_eig else gate_raw

        # State S: [B, d_k, d_v] initialized to I (or small identity-like anchor)
        state = torch.eye(self.d_k, self.d_v, device=tok_seq.device, dtype=x.dtype).unsqueeze(0).expand(b, -1, -1).clone()
        for t in range(t_len):
            kt = k_all[:, t, :]        # [B, d_k]
            vt = v_all[:, t, :]        # [B, d_v]
            bt = beta_all[:, t, :]     # [B, 1]
            pred = torch.bmm(kt.unsqueeze(1), state).squeeze(1)  # [B, d_v]
            err = vt - pred
            state = state + bt.unsqueeze(-1) * torch.bmm(kt.unsqueeze(-1), err.unsqueeze(1))
        q = F.normalize(self.w_q, dim=0)
        readout = torch.einsum("k,bkv->bv", q, state)
        return self.head(readout)


class LRURingCore(nn.Module):
    """Complex diagonal polar Linear Recurrent Unit (Orvieto et al., 2023).

    Supports both small-phase ring init (theta in [0, theta_max]) and naive random init ablation.
    """

    def __init__(
        self,
        d_in: int = 64,
        d_state: int = 48,  # complex dim (96 real scalars == 32k tier state dim!)
        d_out: int = 8,
        r_min: float = 0.80,
        r_max: float = 0.99,
        max_phase: float = math.pi / 16.0,
        ring_init: bool = True,
    ) -> None:
        super().__init__()
        self.d_state = d_state
        self.ring_init = bool(ring_init)

        if ring_init:
            u1 = torch.rand(d_state)
            u2 = torch.rand(d_state)
            nu_log = torch.log(-0.5 * torch.log(u1 * (r_max**2 - r_min**2) + r_min**2))
            theta_log = torch.log(max_phase * u2 + 1e-4)
        else:
            # Naive unconstrained init (reproduces documented collapse failure mode)
            nu_log = torch.randn(d_state) * 1.5
            theta_log = torch.randn(d_state) * 2.0

        self.nu_log = nn.Parameter(nu_log)
        self.theta_log = nn.Parameter(theta_log)
        mag = torch.exp(-torch.exp(nu_log))
        self.gamma_log = nn.Parameter(torch.log(torch.sqrt((1.0 - mag**2).clamp(min=1e-6))))

        self.b_re = nn.Parameter(torch.randn(d_in, d_state) / math.sqrt(2.0 * d_in))
        self.b_im = nn.Parameter(torch.randn(d_in, d_state) / math.sqrt(2.0 * d_in))
        self.c_re = nn.Parameter(torch.randn(d_state, d_out) / math.sqrt(d_state))
        self.c_im = nn.Parameter(torch.randn(d_state, d_out) / math.sqrt(d_state))
        self.d_skip = nn.Parameter(torch.randn(d_in, d_out) / math.sqrt(d_in))

    def _lambda(self) -> tuple[Tensor, Tensor, Tensor]:
        mag = torch.exp(-torch.exp(self.nu_log))
        theta = torch.exp(self.theta_log)
        gamma = torch.exp(self.gamma_log)
        return mag * torch.cos(theta), mag * torch.sin(theta), gamma

    def forward_seq(self, x_seq: Tensor) -> Tensor:
        # x_seq: [B, T, d_in] -> [B, T, d_out]
        b, t_len, _ = x_seq.shape
        l_re, l_im, gamma = self._lambda()
        bu_re = x_seq @ self.b_re
        bu_im = x_seq @ self.b_im
        h_re = torch.zeros((b, self.d_state), dtype=x_seq.dtype, device=x_seq.device)
        h_im = torch.zeros((b, self.d_state), dtype=x_seq.dtype, device=x_seq.device)
        outs = []
        for t in range(t_len):
            nh_re = l_re * h_re - l_im * h_im + gamma * bu_re[:, t, :]
            nh_im = l_re * h_im + l_im * h_re + gamma * bu_im[:, t, :]
            h_re, h_im = nh_re, nh_im
            outs.append(h_re @ self.c_re - h_im @ self.c_im)
        return torch.stack(outs, dim=1) + x_seq @ self.d_skip

    def forward_looped(self, x_in: Tensor, k_max: int = 8) -> Tensor:
        b = x_in.shape[0]
        l_re, l_im, gamma = self._lambda()
        bu_re = x_in @ self.b_re
        bu_im = x_in @ self.b_im
        h_re = torch.zeros((b, self.d_state), dtype=x_in.dtype, device=x_in.device)
        h_im = torch.zeros((b, self.d_state), dtype=x_in.dtype, device=x_in.device)
        for _ in range(k_max):
            nh_re = l_re * h_re - l_im * h_im + gamma * bu_re
            nh_im = l_re * h_im + l_im * h_re + gamma * bu_im
            h_re, h_im = nh_re, nh_im
        return (h_re @ self.c_re - h_im @ self.c_im) + x_in @ self.d_skip


class RGLRUCore(nn.Module):
    """Real-valued input-gated diagonal recurrence baseline (Griffin/Hawk, De et al., 2024)."""

    def __init__(self, d_in: int = 64, d_state: int = 96, d_out: int = 8, c_const: float = 8.0) -> None:
        super().__init__()
        self.d_state = d_state
        self.c_const = float(c_const)
        self.a_param = nn.Parameter(torch.linspace(-1.0, 2.0, d_state))
        self.w_r = nn.Linear(d_in, d_state)
        self.w_i = nn.Linear(d_in, d_state)
        self.w_x = nn.Linear(d_in, d_state)
        self.head = nn.Linear(d_state, d_out)
        self.skip = nn.Linear(d_in, d_out, bias=False)

    def _step(self, h: Tensor, x_t: Tensor) -> Tensor:
        r_t = torch.sigmoid(self.w_r(x_t))
        i_t = torch.sigmoid(self.w_i(x_t))
        a_base = torch.sigmoid(self.a_param)
        a_t = torch.pow(a_base, self.c_const * r_t)
        scale = torch.sqrt((1.0 - a_t * a_t).clamp(min=1e-6))
        return a_t * h + scale * (i_t * self.w_x(x_t))

    def forward_seq(self, x_seq: Tensor) -> Tensor:
        b, t_len, _ = x_seq.shape
        h = torch.zeros((b, self.d_state), dtype=x_seq.dtype, device=x_seq.device)
        outs = []
        for t in range(t_len):
            h = self._step(h, x_seq[:, t, :])
            outs.append(self.head(h))
        return torch.stack(outs, dim=1) + self.skip(x_seq)

    def forward_looped(self, x_in: Tensor, k_max: int = 8) -> Tensor:
        b = x_in.shape[0]
        h = torch.zeros((b, self.d_state), dtype=x_in.dtype, device=x_in.device)
        for _ in range(k_max):
            h = self._step(h, x_in)
        return self.head(h) + self.skip(x_in)


class RadialDyTCore(nn.Module):
    """Looped spinor core stabilized by phase-preserving Radial DyT (Zhu et al., CVPR 2025).

    RadialDyT(z) = gamma * tanh(alpha * ||z||) / (||z|| + eps) * z  (zero RMSNorm reductions).
    """

    def __init__(self, n_spinors: int = 32, d_in: int = 64, d_out: int = 8) -> None:
        super().__init__()
        self.n_spinors = n_spinors
        self.d_state = 3 * n_spinors
        self.w_core = nn.Parameter(torch.randn(self.d_state, self.d_state) / math.sqrt(self.d_state))
        self.w_in = nn.Parameter(torch.randn(d_in, self.d_state) / math.sqrt(d_in))
        self.w_out = nn.Parameter(torch.randn(self.d_state, d_out) / math.sqrt(self.d_state))
        self.b_core = nn.Parameter(torch.zeros(n_spinors, 3))
        self.alpha_dyt = nn.Parameter(torch.full((n_spinors, 1), 0.5))
        self.gamma_dyt = nn.Parameter(torch.ones(n_spinors, 1))
        self.res_scale = nn.Parameter(torch.full((n_spinors, 1), 0.25))

    def _radial_dyt(self, z: Tensor) -> Tensor:
        norm = torch.linalg.vector_norm(z, dim=-1, keepdim=True).clamp(min=1e-6)
        return self.gamma_dyt.unsqueeze(0) * (torch.tanh(self.alpha_dyt.unsqueeze(0) * norm) / norm) * z

    def forward_looped(self, x_in: Tensor, k_max: int = 8) -> Tensor:
        b = x_in.shape[0]
        u = (x_in @ self.w_in).view(b, self.n_spinors, 3)
        s = torch.zeros((b, self.n_spinors, 3), dtype=x_in.dtype, device=x_in.device)
        for _ in range(k_max):
            src = self._radial_dyt(s)
            h = (src.reshape(b, self.d_state) @ self.w_core).view(b, self.n_spinors, 3) + self.b_core.unsqueeze(0) + u
            s = s + self.res_scale.unsqueeze(0) * torch.tanh(h)
        return s.reshape(b, self.d_state) @ self.w_out
