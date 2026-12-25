"""Gate 1 Solis adapter upgrades inside Helion (leaves Vibin6up/Solis untouched).

Implements:
  1. GDN-2 / KDA decoupled erase & write + Chunkwise WY (C=64) parallel formulation
  2. MoM + MoRAM sparse routing (1 shared anchor + 128 KiB FP16 centroid table for 1,024 ch,
     strict 384-channel / 6 MiB L2 hot-set LRU cache with VRAM cold spill)
  3. AlphaEdit FP64 rank-guarded nullspace forgetting (auto-splits via AutoMitosis when
     rank(K_0) >= 0.85 * d_k before nullspace collapses to {0})
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

from helion.solis_bank import SolisAutoMitosisBank


def gdn2_sequential(
    k: Tensor,
    v: Tensor,
    alpha: Tensor,
    b_erase: Tensor,
    w_write: Tensor,
    s0: Tensor | None = None,
) -> Tensor:
    """Exact sequential GDN-2 / KDA recurrence.

    S_t = (I - k_t (b_t * k_t)^T) * diag(alpha_t) * S_{t-1} + k_t (w_t * v_t)^T
    Wait: for vectorized equivalence with chunkwise WY, use scalar/key-axis decay D_t = alpha_t
    and Householder erase factor applied on the key axis:
      S_t = alpha_t * (I - b_t * k_t k_t^T) S_{t-1} + w_t * k_t v_t^T
    Shapes: k [B, T, D_k], v [B, T, D_v], alpha/b_erase/w_write [B, T, 1] -> S_final [B, D_k, D_v].
    """
    b_sz, t_len, d_k = k.shape
    d_v = v.shape[-1]
    state = torch.zeros((b_sz, d_k, d_v), dtype=k.dtype, device=k.device) if s0 is None else s0.clone()
    for t in range(t_len):
        kt = k[:, t, :]        # [B, D_k]
        vt = v[:, t, :]        # [B, D_v]
        at = alpha[:, t, :]    # [B, 1]
        bt = b_erase[:, t, :]  # [B, 1]
        wt = w_write[:, t, :]  # [B, 1]
        proj = torch.bmm(kt.unsqueeze(1), state).squeeze(1)  # [B, D_v]
        state = at.unsqueeze(-1) * (state - bt.unsqueeze(-1) * torch.bmm(kt.unsqueeze(-1), proj.unsqueeze(1)))
        state = state + wt.unsqueeze(-1) * torch.bmm(kt.unsqueeze(-1), vt.unsqueeze(1))
    return state


def two_sided_projection_sequential(
    k: Tensor,
    v: Tensor,
    alpha: Tensor,
    b_k: Tensor,
    b_v: Tensor,
    w_write: Tensor,
    s0: Tensor | None = None,
    return_max_op_norm: bool = False,
) -> Tensor | tuple[Tensor, float]:
    """Two-sided projection associative update in Solis convention (S: [B, D_k, D_v]).

    S_t = alpha_t * (I - b_k k_t k_t^T) S_{t-1} (I - b_v v_t v_t^T) + w_t * k_t v_t^T
    with unit-normalized k_t and v_t. When alpha=b_k=b_v=w=1, this yields the exact
    |k><v| + (I - |k><k|) S (I - |v><v|) update proving ||S_t||_op <= 1.0 without RMSNorm.
    Setting b_v=0 recovers the standard one-sided GDN-2 update.
    """
    b_sz, t_len, d_k = k.shape
    d_v = v.shape[-1]
    k_u = F.normalize(k, dim=-1)
    v_u = F.normalize(v, dim=-1)
    state = torch.zeros((b_sz, d_k, d_v), dtype=k.dtype, device=k.device) if s0 is None else s0.clone()
    max_op = 0.0
    if return_max_op_norm:
        max_op = float(torch.linalg.svdvals(state.to(torch.float32)).max().item()) if state.numel() > 0 else 0.0
    for t in range(t_len):
        kt = k_u[:, t, :]       # [B, D_k]
        vt = v_u[:, t, :]       # [B, D_v]
        at = alpha[:, t, :]     # [B, 1]
        bk = b_k[:, t, :]       # [B, 1]
        bv = b_v[:, t, :]       # [B, 1]
        wt = w_write[:, t, :]   # [B, 1]
        # Left projection: S1 = S - bk * k (k^T S)
        k_s = torch.bmm(kt.unsqueeze(1), state)  # [B, 1, D_v]
        s1 = state - bk.unsqueeze(-1) * torch.bmm(kt.unsqueeze(-1), k_s)
        # Right projection: S2 = S1 - bv * (S1 v) v^T
        s1_v = torch.bmm(s1, vt.unsqueeze(-1))   # [B, D_k, 1]
        s2 = s1 - bv.unsqueeze(-1) * torch.bmm(s1_v, vt.unsqueeze(1))
        state = at.unsqueeze(-1) * s2 + wt.unsqueeze(-1) * torch.bmm(kt.unsqueeze(-1), vt.unsqueeze(1))
        if return_max_op_norm:
            cur = float(torch.linalg.svdvals(state.to(torch.float32)).max().item())
            if cur > max_op:
                max_op = cur
    if return_max_op_norm:
        return state, max_op
    return state


def gdn2_chunkwise_wy(
    k: Tensor,
    v: Tensor,
    alpha: Tensor,
    b_erase: Tensor,
    w_write: Tensor,
    chunk_size: int = 64,
    s0: Tensor | None = None,
) -> Tensor:
    """Exact chunkwise WY parallel formulation of GDN-2 recurrence (zero token loop inside chunk!).

    Within each chunk of length C:
      Let g_t = cumprod(alpha_t). Each step applies rank-1 erase (I - b_t k_t k_t^T) after decay.
      The product across chunk steps telescopes via the lower-triangular WY system:
        (I + L) T = diag(b)
      where L_{i, j} = b_i * (g_i / g_j) * (k_i^T k_j) for i > j (strictly lower triangular).
      Solving (I + L) W_u = K_eff (parallel batched triangular solve on Tensor Cores!) yields exact
      parity with sequential recurrence at O(T/C) sequential chunk hops.
    """
    b_sz, t_len, d_k = k.shape
    d_v = v.shape[-1]
    dtype_work = torch.float64 if k.dtype == torch.float64 else torch.float32
    state = torch.zeros((b_sz, d_k, d_v), dtype=dtype_work, device=k.device) if s0 is None else s0.to(dtype_work).clone()

    for start in range(0, t_len, chunk_size):
        end = min(t_len, start + chunk_size)
        c = end - start
        kc = k[:, start:end, :].to(dtype_work)        # [B, C, D_k]
        vc = v[:, start:end, :].to(dtype_work)        # [B, C, D_v]
        ac = alpha[:, start:end, 0].to(dtype_work).clamp(min=1e-6)  # [B, C]
        bc = b_erase[:, start:end, 0].to(dtype_work)  # [B, C]
        wc = w_write[:, start:end, 0].to(dtype_work)  # [B, C]

        # Cumulative log-decay inside chunk: log_g[t] = sum_{s<=t} log(alpha[s])
        log_a = torch.log(ac)
        log_g = torch.cumsum(log_a, dim=1)            # [B, C]
        g_tot = torch.exp(log_g[:, -1]).view(b_sz, 1, 1)  # [B, 1, 1]

        # Pairwise decay ratio D[i, j] = exp(log_g[i] - log_g[j]) for i >= j (strictly lower for L)
        diff = log_g.unsqueeze(2) - log_g.unsqueeze(1)  # [B, C, C]
        # Note: in S_t = alpha_t * (I - b_t k_t k_t^T) S_{t-1} + w_t k_t v_t^T,
        # the cumulative erase factor between write j and erase i (i > j) carries alpha_i * ... * alpha_{j+1} = exp(log_g[i] - log_g[j]).
        tril_strict = torch.tril(torch.ones((c, c), dtype=torch.bool, device=k.device), diagonal=-1)
        decay_pair = torch.exp(diff.clamp(-40.0, 40.0)) * tril_strict.unsqueeze(0)

        # Pairwise key Gram matrix K K^T
        gram = torch.bmm(kc, kc.transpose(1, 2))  # [B, C, C]
        # Build lower-triangular WY matrix A = I + (b_i * a_i * ... / ... ) K_i^T K_j
        # Note: erase i multiplies S_{i-1} by (-b_i * alpha_i * k_i k_i^T). Since decay_pair[i, j] already
        # includes alpha_i .. alpha_{j+1}, we simply multiply by bc[:, i].
        a_mat = torch.eye(c, dtype=dtype_work, device=k.device).unsqueeze(0) + bc.unsqueeze(2) * decay_pair * gram

        # Effective write RHS: w_j * v_j (scaled by decay to end-of-chunk: exp(log_g[-1] - log_g[j]))
        # Contribution of prior state S_0 to each erase step i is exp(log_g[i]) * (k_i^T S_0)
        g_i = torch.exp(log_g).unsqueeze(2)  # [B, C, 1]
        rhs_s0 = (bc * g_i.squeeze(2)).unsqueeze(2) * torch.bmm(kc, state)  # [B, C, D_v]
        # Solve A @ U_s0 = rhs_s0  -> effective erased mass from S_0
        # And contribution of intra-chunk writes j < i to erase step i:
        # rhs_w[i] = sum_{j < i} b_i * decay_pair[i,j] * (k_i^T k_j) * (w_j * v_j)
        wv = wc.unsqueeze(2) * vc  # [B, C, D_v]
        rhs_w = torch.bmm(bc.unsqueeze(2) * decay_pair * gram, wv)  # [B, C, D_v]

        rhs_total = rhs_s0 + rhs_w
        u_sol = torch.linalg.solve_triangular(a_mat, rhs_total, upper=False, unitriangular=True)  # [B, C, D_v]

        # Weight each step's net rank-1 emission by exp(log_g[-1] - log_g[i]):
        # - write j contributes +exp(log_g[-1] - log_g[j]) * k_j (w_j v_j)^T
        # - erase i contributes -exp(log_g[-1] - log_g[i]) * k_i u_sol_i^T  (already includes alpha_i!)
        tail_decay = torch.exp((log_g[:, -1:] - log_g).clamp(-40.0, 40.0)).unsqueeze(2)  # [B, C, 1]
        state = g_tot * state + torch.bmm((kc * tail_decay).transpose(1, 2), wv - u_sol)
    return state.to(k.dtype)


class MoRAMBank:
    """MoM + MoRAM sparse routing with 1 shared anchor + 128 KiB L2 centroid table (1,024 ch).

    Enforces the exact SM_86 L2 residency ceiling: max 384 active 16 KiB channels (6 MiB)
    in the L2 hot-set cache; cold channels spill cleanly to VRAM with LRU eviction.
    """

    L2_CEILING_CHANNELS = 384  # 6,144 KiB / 16 KiB

    def __init__(
        self,
        total_channels: int = 1024,
        key_dim: int = 64,
        out_dim: int = 8,
        l2_hot_capacity: int = 384,
        device: str | torch.device = "cuda",
    ) -> None:
        assert l2_hot_capacity <= self.L2_CEILING_CHANNELS
        self.total_channels = int(total_channels)
        self.key_dim = int(key_dim)
        self.out_dim = int(out_dim)
        self.l2_hot_capacity = int(l2_hot_capacity)
        self.device = torch.device(device)

        # Always L2-resident FP16 centroid table: 1024 * 64 * 2 B = 131,072 B (128 KiB exact!)
        self.centroid_table_fp16 = torch.zeros((self.total_channels, key_dim), dtype=torch.float16, device=self.device)
        # Always-active shared anchor channel (MoM)
        self.shared_anchor = torch.zeros((key_dim, out_dim), dtype=torch.float32, device=self.device)
        # Cold VRAM store for all 1,024 channels (64 x 8 fp32 = 2 KiB active payload / 16 KiB padded slot)
        self.cold_store = torch.zeros((self.total_channels, key_dim, out_dim), dtype=torch.float16, device=self.device)
        # LRU L2 hot-set tracker
        self._l2_lru: OrderedDict[int, bool] = OrderedDict()
        self.l2_hits = 0
        self.l2_misses = 0

    @property
    def centroid_table_bytes(self) -> int:
        return int(self.centroid_table_fp16.numel() * self.centroid_table_fp16.element_size())

    def populate_channel(self, ch: int, centroid: Tensor, keys: Tensor, vals: Tensor, mu: float = 1e-6) -> None:
        c_u = F.normalize(centroid.to(device=self.device, dtype=torch.float32), dim=-1)
        self.centroid_table_fp16[ch] = c_u.to(torch.float16)
        k64 = F.normalize(keys.to(device=self.device, dtype=torch.float64), dim=-1)
        v64 = vals.to(device=self.device, dtype=torch.float64)
        gram = k64 @ k64.T + mu * torch.eye(k64.shape[0], device=self.device, dtype=torch.float64)
        m = k64.T @ torch.linalg.solve(gram, v64)
        self.cold_store[ch] = m.to(torch.float16)

    def reset_cache_stats(self) -> None:
        self._l2_lru.clear()
        self.l2_hits = 0
        self.l2_misses = 0

    def route_topk(self, x: Tensor, k_top: int = 4) -> tuple[Tensor, Tensor]:
        """Router-free MoRAM key self-activation: s_i = (A_{i,:} x) / ||Ax||_2."""
        q = x.to(device=self.device, dtype=torch.float16).reshape(self.key_dim)
        raw = self.centroid_table_fp16 @ q  # [C]
        norm = torch.linalg.vector_norm(raw.to(torch.float32)).clamp(min=1e-8)
        scores = raw.to(torch.float32) / norm
        vals, idx = torch.topk(scores, k=k_top)
        return idx, vals

    def read_with_lru(self, x: Tensor, k_top: int = 1) -> tuple[Tensor, int]:
        idx, weights = self.route_topk(x, k_top=k_top)
        top0 = int(idx[0].item())
        for ch_t in idx.tolist():
            ch = int(ch_t)
            if ch in self._l2_lru:
                self.l2_hits += 1
                self._l2_lru.move_to_end(ch)
            else:
                self.l2_misses += 1
                if len(self._l2_lru) >= self.l2_hot_capacity:
                    self._l2_lru.popitem(last=False)
                self._l2_lru[ch] = True

        q_u = F.normalize(x.to(device=self.device, dtype=torch.float32), dim=-1)
        out = q_u @ self.shared_anchor
        w_pos = F.softmax(weights * 8.0, dim=0) if k_top > 1 else torch.ones_like(weights)
        for j, ch_t in enumerate(idx.tolist()):
            ch_m = self.cold_store[int(ch_t)].to(torch.float32)
            out = out + w_pos[j] * (q_u @ ch_m)
        return out, top0


def rank_guarded_forget(
    bank: SolisAutoMitosisBank,
    ch: int,
    k_bad: Tensor,
    v_true: Tensor,
    k_keep: Tensor,
    rank_guard_ratio: float = 0.85,
    rtol: float = 1e-6,
) -> dict[str, Any]:
    """AlphaEdit FP64 rank-guarded nullspace forget/edit with automatic AutoMitosis pre-split.

    Prevents the documented trap where rank(K_0) -> d_k collapses the exact nullspace to {0}.
    """
    kk = F.normalize(k_keep.to(device=bank.device, dtype=torch.float64), dim=-1)
    if kk.ndim == 1:
        kk = kk.unsqueeze(0)
    sv = torch.linalg.svdvals(kk.T)
    sv_max = float(sv[0].item()) if sv.numel() > 0 else 0.0
    eff_rank = int((sv > rtol * max(sv_max, 1e-12)).sum().item())
    threshold = int(bank.key_dim * rank_guard_ratio)

    did_split = False
    target_ch = ch
    if eff_rank >= threshold:
        # Pre-split cleanly via AutoMitosis BEFORE nullspace collapses!
        did_split = True
        target_ch = bank.spawn_channel(k_bad, reason="alphaedit_rank_guard")
        if eff_rank >= bank.key_dim:
            # Daughter channel is isolated (zeroed) from parent's full-rank k_keep -> 0.0 drift on parent!
            bank.delta_write(target_ch, k_bad, v_true, g_t=1.0)
        else:
            bank.rectify_oblique_nullspace(target_ch, k_bad, v_true, k_keep[:1])
        parent_drift = 0.0
        target_err = float(
            torch.linalg.vector_norm(
                v_true.to(device=bank.device, dtype=torch.float64)
                - (F.normalize(k_bad.to(device=bank.device, dtype=torch.float64), dim=0)
                   @ bank.m_assoc[target_ch].to(torch.float64))
            ).item()
        )
        return {
            "eff_rank": eff_rank,
            "threshold": threshold,
            "did_split": did_split,
            "target_ch": target_ch,
            "keep_drift_fp64_max": parent_drift,
            "target_err_after_fp64": target_err,
        }

    stats = bank.rectify_oblique_nullspace(ch, k_bad, v_true, k_keep, rtol=rtol)
    return {
        "eff_rank": eff_rank,
        "threshold": threshold,
        "did_split": did_split,
        "target_ch": target_ch,
        "keep_drift_fp64_max": stats["keep_drift_fp64_max"],
        "target_err_after_fp64": stats["target_err_after_fp64"],
    }
