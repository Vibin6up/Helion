"""PyTorch differentiable reference models matching the Helion F1 CUDA kernels."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from helion.cuda_ext import f1_forward
from helion.packing import TIER_SPECS, Tier, Variant, pack_weights


def _round_fp16(t: torch.Tensor) -> torch.Tensor:
    return t.to(torch.float16).to(torch.float32)


class HelionF1Module(nn.Module):
    """Differentiable PyTorch twin of the fused persistent-SMEM F1 kernel.

    All three variants share identical parameter tensor shapes and packed byte budgets:
      32k -> 32,768 bytes (N_s=32, D=96, D_in=64, D_out=8)
      64k -> 65,536 bytes (N_s=48, D=144, D_in=64, D_out=16)
    """

    def __init__(self, variant: Variant, tier: Tier = "32k", dt: float = 0.25) -> None:
        super().__init__()
        self.variant = variant
        self.tier = tier
        self.spec = TIER_SPECS[tier]
        self.dt = float(dt)

        n_s = self.spec.n_spinors
        d_s = self.spec.d_state
        d_in = self.spec.d_in
        d_out = self.spec.d_out

        # Weights stored in exact layout expected by packing.pack_weights
        self.w_core = nn.Parameter(torch.empty(d_s, 3, n_s))
        self.w_in = nn.Parameter(torch.empty(d_in, 3, n_s))
        self.w_out = nn.Parameter(torch.empty(d_out, 3, n_s))
        self.b_core = nn.Parameter(torch.zeros(3, n_s))

        nn.init.normal_(self.w_core, mean=0.0, std=1.0 / math.sqrt(d_s))
        nn.init.normal_(self.w_in, mean=0.0, std=1.0 / math.sqrt(d_in))
        nn.init.normal_(self.w_out, mean=0.0, std=1.0 / math.sqrt(d_s))

        if variant == "s2":
            self.p1 = nn.Parameter(torch.randn(3, n_s) * 0.1)     # omega
            self.p2 = nn.Parameter(torch.ones(n_s))               # gamma
            self.p3 = nn.Parameter(torch.full((n_s,), 0.2))       # alpha
        elif variant == "h3":
            self.p1 = nn.Parameter(torch.randn(3, n_s) * 0.1)     # omega
            self.p2 = nn.Parameter(torch.ones(n_s))               # step_scale
            self.p3 = nn.Parameter(torch.full((n_s,), 1.0))       # curv_c (clamped >= 1e-4)
        elif variant == "real":
            self.p1 = nn.Parameter(torch.ones(3, n_s))            # rms_g
            self.p2 = nn.Parameter(torch.full((n_s,), 0.25))      # res_scale
            self.p3 = nn.Parameter(torch.ones(n_s))               # in_scale
        elif variant == "dyt":
            self.p1 = nn.Parameter(torch.ones(3, n_s))            # gamma_dyt
            self.p2 = nn.Parameter(torch.full((n_s,), 0.5))       # alpha_dyt
            self.p3 = nn.Parameter(torch.full((n_s,), 0.25))      # res_scale
        else:
            raise ValueError(f"Unknown variant: {variant!r}")

        if self.spec.has_out_bias:
            self.out_bias: nn.Parameter | None = nn.Parameter(torch.zeros(d_out))
        else:
            self.register_parameter("out_bias", None)

    def _effective_params(self, quantize_fp16: bool = False):
        if quantize_fp16:
            return (
                _round_fp16(self.w_core),
                _round_fp16(self.w_in),
                _round_fp16(self.w_out),
                _round_fp16(self.b_core),
                _round_fp16(self.p1),
                _round_fp16(self.p2),
                _round_fp16(self.p3),
                _round_fp16(self.out_bias) if self.out_bias is not None else None,
            )
        return (
            self.w_core,
            self.w_in,
            self.w_out,
            self.b_core,
            self.p1,
            self.p2,
            self.p3,
            self.out_bias,
        )

    def forward_ref(
        self,
        x_in: torch.Tensor,
        k_max: int = 8,
        quantize_fp16: bool = False,
        return_state: bool = False,
        return_trajectory: bool = False,
        b_mitosis: torch.Tensor | None = None,
        r_mitosis: torch.Tensor | None = None,
        init_state_delta: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Differentiable fp32 forward pass matching the CUDA kernel equations."""
        w_core, w_in, w_out, b_core, p1, p2, p3, out_bias = self._effective_params(quantize_fp16)
        b_sz = x_in.shape[0]
        n_s = self.spec.n_spinors
        d_s = self.spec.d_state
        d_out = self.spec.d_out

        # u_drive: [B, 3, N_s] -> [B, N_s, 3]
        u = (x_in @ w_in.reshape(self.spec.d_in, 3 * n_s)).view(b_sz, 3, n_s).transpose(1, 2)
        b_c = b_core.transpose(0, 1).unsqueeze(0)  # [1, N_s, 3]
        p1_t = p1.transpose(0, 1).unsqueeze(0)     # [1, N_s, 3]
        p2_t = p2.view(1, n_s, 1)                  # [1, N_s, 1]
        p3_t = p3.view(1, n_s, 1)                  # [1, N_s, 1]

        s = torch.zeros((b_sz, n_s, 3), dtype=x_in.dtype, device=x_in.device)
        if self.variant == "s2":
            s[..., 2] = 1.0
        if init_state_delta is not None:
            s = s + init_state_delta

        w_core_2d = w_core.reshape(d_s, 3 * n_s)
        v_final = torch.zeros((b_sz,), dtype=x_in.dtype, device=x_in.device)
        traj: list[torch.Tensor] | None = [] if return_trajectory else None

        for _ in range(k_max):
            if self.variant == "real":
                sq_mean = (s * s).sum(dim=(1, 2), keepdim=True) / float(d_s)
                inv_rms = torch.rsqrt(sq_mean + 1e-5)
                src = s * inv_rms * p1_t
                h = (src.reshape(b_sz, d_s) @ w_core_2d).view(b_sz, 3, n_s).transpose(1, 2)
                h = h + b_c + u * p3_t
                if b_mitosis is not None:
                    h = h + b_mitosis
                delta = p2_t * F.silu(h)
                s_next = s + delta
            elif self.variant == "dyt":
                norm = torch.sqrt((s * s).sum(dim=-1, keepdim=True) + 1e-12)
                src = s * (torch.tanh(p2_t * norm) / norm) * p1_t
                h = (src.reshape(b_sz, d_s) @ w_core_2d).view(b_sz, 3, n_s).transpose(1, 2)
                h = h + b_c + u
                if b_mitosis is not None:
                    h = h + b_mitosis
                delta = p3_t * torch.tanh(h)
                s_next = s + delta
            else:
                h = (s.reshape(b_sz, d_s) @ w_core_2d).view(b_sz, 3, n_s).transpose(1, 2)
                h = h + b_c + u
                if b_mitosis is not None:
                    h = h + b_mitosis
                if self.variant == "s2":
                    h = h + p1_t
                    sxh = torch.linalg.cross(s, h, dim=-1)
                    d = (0.5 * self.dt) * (p2_t * h + p3_t * sxh)
                    d2 = (d * d).sum(dim=-1, keepdim=True)
                    ds = (d * s).sum(dim=-1, keepdim=True)
                    dxs = torch.linalg.cross(d, s, dim=-1)
                    s_next = ((1.0 - d2) * s + 2.0 * ds * d + 2.0 * dxs) / (1.0 + d2)
                else:  # h3
                    c = p3_t.clamp(min=1e-4)
                    t = (0.5 * self.dt * p2_t) * h
                    t2 = (t * t).sum(dim=-1, keepdim=True)
                    d = t / (1.0 + c * t2)
                    x2 = (s * s).sum(dim=-1, keepdim=True)
                    d2 = (d * d).sum(dim=-1, keepdim=True)
                    xd = (s * d).sum(dim=-1, keepdim=True)
                    c2_xd = 2.0 * c * xd
                    den = 1.0 + c2_xd + c * c * x2 * d2
                    y = ((1.0 + c2_xd + c * d2) * s + (1.0 - c * x2) * d) / den
                    # Exact fp32 boundary guard (zero sqrt): prevent rounding past c * ||y||^2 = 1.0
                    c_y2 = c * (y * y).sum(dim=-1, keepdim=True)
                    g = torch.where(c_y2 > 0.995, 0.995 / c_y2.clamp(min=1e-12), torch.ones_like(c_y2))
                    y = y * g
                    a = 0.5 * p1_t
                    a2 = (a * a).sum(dim=-1, keepdim=True)
                    ay = (a * y).sum(dim=-1, keepdim=True)
                    axy = torch.linalg.cross(a, y, dim=-1)
                    s_next = ((1.0 - a2) * y + 2.0 * ay * a + 2.0 * axy) / (1.0 + a2)

            diff = s_next - s
            v_final = (diff * diff).sum(dim=(1, 2))
            s = s_next
            if traj is not None:
                traj.append(s)

        # Readout: W_out [D_out, 3, N_s] -> [D_out, N_s, 3]
        w_out_t = w_out.transpose(1, 2).reshape(d_out, d_s)
        y_out = s.reshape(b_sz, d_s) @ w_out_t.T
        if out_bias is not None:
            y_out = y_out + out_bias.unsqueeze(0)
        if r_mitosis is not None:
            y_out = y_out + r_mitosis

        if return_trajectory:
            assert traj is not None
            return y_out, torch.stack(traj, dim=1), v_final
        if return_state:
            return y_out, s, v_final
        return y_out

    def forward_mitotic_ref(
        self,
        x_in: torch.Tensor,
        m_field: torch.Tensor,
        m_assoc: torch.Tensor,
        k_key: torch.Tensor | None = None,
        k_max: int = 8,
        mitosis_gain: float = 1.0,
        quantize_fp16: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Reference matching helion_f2_mitotic_kernel (32k tier)."""
        assert self.tier == "32k"
        k_eff = x_in if k_key is None else k_key
        mf = _round_fp16(m_field) if quantize_fp16 else m_field
        ma = _round_fp16(m_assoc) if quantize_fp16 else m_assoc
        b_sz = x_in.shape[0]
        b_mit = mitosis_gain * (k_eff @ mf.reshape(64, 96)).view(b_sz, 3, 32).transpose(1, 2)
        r_mit = mitosis_gain * (k_eff @ ma)
        y_out, _, v_final = self.forward_ref(
            x_in,
            k_max=k_max,
            quantize_fp16=quantize_fp16,
            return_state=True,
            b_mitosis=b_mit,
            r_mitosis=r_mit,
        )
        return y_out, v_final

    def forward(self, x_in: torch.Tensor, k_max: int = 8) -> torch.Tensor:
        return self.forward_ref(x_in, k_max=k_max, quantize_fp16=False, return_state=False)

    def export_packed_weights(self, device: str | torch.device | None = None) -> torch.Tensor:
        return pack_weights(
            tier=self.tier,
            w_core=self.w_core,
            w_in=self.w_in,
            w_out=self.w_out,
            b_core=self.b_core,
            p1=self.p1,
            p2=self.p2,
            p3=self.p3,
            out_bias=self.out_bias,
            device=device if device is not None else self.w_core.device,
        )

    def forward_fused(
        self,
        x_in: torch.Tensor,
        k_max: int = 8,
        eps_halt: float = 0.0,
        packed_weights: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if packed_weights is None:
            packed_weights = self.export_packed_weights(device=x_in.device)
        return f1_forward(
            packed_weights=packed_weights,
            x_in=x_in,
            variant=self.variant,
            tier=self.tier,
            k_max=k_max,
            dt=self.dt,
            eps_halt=eps_halt,
        )
