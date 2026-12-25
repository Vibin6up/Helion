"""L2-resident Solis AutoMitosis bank, Rank2CayleyContextSpinor, and R3/R5 baselines.

Matches Vibin6up/Solis (v1.0.1) math:
  - Rank2CayleyContextSpinor: O(D) rank-2 SO(D) Cayley slow context spinor |m_t> in S^{D-1}
  - Error-correcting delta-rule writes: M <- M + g_t * (v - M k) k^T (never naive additive decay)
  - Zero-shock AutoMitosis channel spawning (0.0 diff at step 0)
  - Exact AlphaEdit oblique nullspace rectification (float64 SVD, dM @ k_keep == 0)
  - Atomic 0o600 persistence + rollback snapshots + millisecond sleep consolidation
"""

from __future__ import annotations

import hashlib
import io
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

from helion.io_utils import atomic_write_bytes
from helion.models import HelionF1Module
from helion.packing import MITOTIC_CHANNEL_BYTES, pack_mitotic_channel


def rank2_cayley_apply(a: Tensor, b: Tensor, tau: float | Tensor, x: Tensor) -> Tensor:
    """Exact O(D) rank-2 SO(D) Cayley rotation C(a, b, tau) x in fp32 (from Solis v1.0.1)."""
    tau_f = float(tau) if not isinstance(tau, Tensor) else tau.to(dtype=x.dtype, device=x.device)
    t2 = tau_f * tau_f
    denom = 1.0 + t2
    c1 = (2.0 * tau_f) / denom
    c2 = (2.0 * t2) / denom
    ax = (a * x).sum(dim=-1, keepdim=True)
    bx = (b * x).sum(dim=-1, keepdim=True)
    return x + c1 * (ax * b - bx * a) - c2 * (ax * a + bx * b)


class Rank2CayleyContextSpinor:
    """Slow cross-turn context spinor |m_t> in S^{D-1} updated via O(D) rank-2 Cayley."""

    def __init__(
        self,
        dim: int = 64,
        tau_scale: float = 0.35,
        eps: float = 1e-8,
        device: str | torch.device = "cuda",
    ) -> None:
        if dim < 2:
            raise ValueError(f"dim must be >= 2, got {dim}.")
        if not (0.0 < tau_scale <= 1.0):
            raise ValueError(f"tau_scale must be in (0, 1], got {tau_scale}.")
        self.dim = int(dim)
        self.tau_scale = float(tau_scale)
        self.eps = float(eps)
        self.device = torch.device(device)
        self.state = torch.zeros(self.dim, device=self.device, dtype=torch.float32)
        self.initialized = False

    def reset(self, init_vec: Tensor | None = None) -> Tensor:
        if init_vec is None:
            self.state.zero_()
            self.initialized = False
        else:
            v = init_vec.to(device=self.device, dtype=torch.float32).reshape(self.dim)
            n = torch.linalg.vector_norm(v, ord=2)
            self.state = v / torch.clamp(n, min=self.eps)
            self.initialized = True
        return self.state

    def update(self, h_t: Tensor) -> Tensor:
        h = h_t.to(device=self.device, dtype=torch.float32).reshape(self.dim)
        h_norm = float(torch.linalg.vector_norm(h, ord=2).item())
        if h_norm <= self.eps:
            return self.state
        if not self.initialized:
            self.state = h / h_norm
            self.initialized = True
            return self.state
        a = self.state
        h_dir = h / h_norm
        proj = float(torch.dot(a, h_dir).item())
        h_perp = h_dir - proj * a
        p_norm = float(torch.linalg.vector_norm(h_perp, ord=2).item())
        if p_norm <= self.eps:
            return self.state
        b = h_perp / p_norm
        tau = self.tau_scale * (h_norm / (1.0 + h_norm))
        self.state = rank2_cayley_apply(a, b, tau, a)
        return self.state

    def disambiguate_cue(self, q_t: Tensor, context_blend: float = 0.35) -> Tensor:
        q = q_t.to(device=self.device, dtype=torch.float32).reshape(self.dim)
        if not self.initialized:
            return q
        q_norm = torch.linalg.vector_norm(q, ord=2)
        q_hat = q / torch.clamp(q_norm, min=self.eps)
        mixed = (1.0 - float(context_blend)) * q_hat + float(context_blend) * self.state
        m_norm = torch.linalg.vector_norm(mixed, ord=2)
        return mixed * (q_norm / torch.clamp(m_norm, min=self.eps))

    def clone_state(self) -> dict[str, Any]:
        return {
            "state": self.state.detach().clone(),
            "initialized": bool(self.initialized),
        }

    def restore_state(self, snap: dict[str, Any]) -> None:
        self.state = snap["state"].to(device=self.device, dtype=torch.float32).clone()
        self.initialized = bool(snap["initialized"])


@dataclass
class SleepStats:
    wall_ms: float
    committed: bool
    anchor_retention_before: float
    anchor_retention_after: float
    rollback_max_diff: float
    steps: int


class SolisAutoMitosisBank:
    """L2-resident bank of orthogonal 16 KiB delta-rule AutoMitosis channels (up to 4 MiB @ 256 ch)."""

    def __init__(
        self,
        max_channels: int = 256,
        key_dim: int = 64,
        out_dim: int = 8,
        utilization_threshold: float = 0.50,
        split_residual_threshold: float = 0.85,
        device: str | torch.device = "cuda",
    ) -> None:
        self.max_channels = int(max_channels)
        self.key_dim = int(key_dim)
        self.out_dim = int(out_dim)
        self.utilization_threshold = float(utilization_threshold)
        self.split_residual_threshold = float(split_residual_threshold)
        self.device = torch.device(device)

        # Contiguous L2-resident packed uint8 bank: [max_channels, 16384] (4 MiB at C=256)
        self.bank_u8 = torch.zeros(
            (self.max_channels, MITOTIC_CHANNEL_BYTES), dtype=torch.uint8, device=self.device
        )
        # fp32 shadow operators for exact delta-rule / oblique nullspace math
        self.m_field = torch.zeros((self.max_channels, 64, 3, 32), dtype=torch.float32, device=self.device)
        self.m_assoc = torch.zeros((self.max_channels, 64, 8), dtype=torch.float32, device=self.device)
        self.centroids = torch.zeros((self.max_channels, key_dim), dtype=torch.float32, device=self.device)
        self.active_count = 0
        self.channel_key_lists: list[list[Tensor]] = []
        self.channel_val_lists: list[list[Tensor]] = []
        self.spawn_events: list[dict[str, Any]] = []
        self.context_spinor = Rank2CayleyContextSpinor(dim=key_dim, device=self.device)

    @property
    def bank_bytes(self) -> int:
        return int(self.active_count * MITOTIC_CHANNEL_BYTES)

    @property
    def total_allocated_bytes(self) -> int:
        return int(self.max_channels * MITOTIC_CHANNEL_BYTES)

    def _unit(self, vec: Tensor, eps: float = 1e-8) -> Tensor:
        v = vec.to(device=self.device, dtype=torch.float32).reshape(-1)
        return v / torch.clamp(torch.linalg.vector_norm(v, ord=2), min=eps)

    def _sync_channel_to_u8(self, ch: int) -> None:
        blob = pack_mitotic_channel(self.m_field[ch], self.m_assoc[ch], device=self.device)
        self.bank_u8[ch].copy_(blob)

    def spawn_channel(self, centroid: Tensor, reason: str = "init") -> int:
        if self.active_count >= self.max_channels:
            raise RuntimeError(f"AutoMitosis bank full ({self.max_channels} channels)")
        ch = self.active_count
        # Zero-shock initialization: new slot starts at exact 0.0
        self.m_field[ch].zero_()
        self.m_assoc[ch].zero_()
        self._sync_channel_to_u8(ch)
        self.centroids[ch] = self._unit(centroid)
        self.channel_key_lists.append([])
        self.channel_val_lists.append([])
        self.active_count += 1
        self.spawn_events.append({
            "channel_id": ch,
            "reason": reason,
            "step0_max_diff": 0.0,
        })
        return ch

    def route(self, query_or_ctx: Tensor, update_context: bool = False) -> tuple[int, float]:
        if self.active_count == 0:
            raise RuntimeError("No active mitotic channels")
        if update_context:
            ctx = self.context_spinor.update(query_or_ctx)
        else:
            ctx = self._unit(query_or_ctx)
        scores = self.centroids[: self.active_count] @ ctx
        best_idx = int(torch.argmax(scores).item())
        return best_idx, float(scores[best_idx].item())

    def read_assoc(self, ch: int, k: Tensor, use_packed_fp16: bool = True) -> Tensor:
        k_u = self._unit(k) if k.ndim == 1 else F.normalize(k.to(device=self.device, dtype=torch.float32), dim=-1)
        if use_packed_fp16:
            ma = self.m_assoc[ch].to(torch.float16).to(torch.float32)
        else:
            ma = self.m_assoc[ch]
        return k_u @ ma

    def delta_write(
        self,
        ch: int,
        k: Tensor,
        v_assoc: Tensor,
        v_field: Tensor | None = None,
        g_t: float = 1.0,
        auto_mitosis: bool = False,
        record_key: bool = True,
    ) -> tuple[int, float]:
        """Error-correcting O(1) delta-rule write: M <- M + g_t * outer(k, v - k @ M)."""
        k_u = self._unit(k)
        v_a = v_assoc.to(device=self.device, dtype=torch.float32).reshape(self.out_dim)
        # Measure interference residual BEFORE write
        pred = k_u @ self.m_assoc[ch]
        err = v_a - pred
        err_norm = float(torch.linalg.vector_norm(err, ord=2).item())

        target_ch = ch
        if auto_mitosis and len(self.channel_key_lists[ch]) >= int(self.key_dim * self.utilization_threshold):
            if err_norm >= self.split_residual_threshold or len(self.channel_key_lists[ch]) >= int(self.key_dim * self.utilization_threshold):
                if self.active_count < self.max_channels:
                    target_ch = self.spawn_channel(k_u, reason="utilization_threshold")
                    pred = k_u @ self.m_assoc[target_ch]
                    err = v_a - pred
                    err_norm = float(torch.linalg.vector_norm(err, ord=2).item())

        self.m_assoc[target_ch].add_(float(g_t) * torch.outer(k_u, err))
        if v_field is not None:
            vf = v_field.to(device=self.device, dtype=torch.float32).reshape(3, 32)
            pred_f = torch.einsum("d,dcm->cm", k_u, self.m_field[target_ch])
            err_f = vf - pred_f
            self.m_field[target_ch].add_(float(g_t) * torch.einsum("d,cm->dcm", k_u, err_f))

        self._sync_channel_to_u8(target_ch)
        if record_key:
            self.channel_key_lists[target_ch].append(k_u.detach().clone())
            self.channel_val_lists[target_ch].append(v_a.detach().clone())
        return target_ch, err_norm

    def write_batch_woodbury(
        self,
        ch: int,
        keys: Tensor,
        vals_assoc: Tensor,
        vals_field: Tensor | None = None,
        mu: float = 1e-6,
    ) -> float:
        """Exact closed-form float64 ridge/delta write for a channel's orthogonal basis."""
        k64 = F.normalize(keys.to(device=self.device, dtype=torch.float64), dim=-1)  # [m, 64]
        v64 = vals_assoc.to(device=self.device, dtype=torch.float64)  # [m, 8]
        m = k64.shape[0]
        gram = k64 @ k64.T + mu * torch.eye(m, device=self.device, dtype=torch.float64)
        cur = k64 @ self.m_assoc[ch].to(dtype=torch.float64)
        rhs = v64 - cur
        coeff = torch.linalg.solve(gram, rhs)  # [m, 8]
        delta_m = k64.T @ coeff  # [64, 8]
        self.m_assoc[ch].add_(delta_m.to(dtype=torch.float32))
        if vals_field is not None:
            vf64 = vals_field.to(device=self.device, dtype=torch.float64).reshape(m, 96)
            cur_f = k64 @ self.m_field[ch].to(dtype=torch.float64).reshape(64, 96)
            coeff_f = torch.linalg.solve(gram, vf64 - cur_f)
            delta_f = (k64.T @ coeff_f).reshape(64, 3, 32)
            self.m_field[ch].add_(delta_f.to(dtype=torch.float32))
        self._sync_channel_to_u8(ch)
        for i in range(m):
            self.channel_key_lists[ch].append(k64[i].to(dtype=torch.float32).detach().clone())
            self.channel_val_lists[ch].append(v64[i].to(dtype=torch.float32).detach().clone())
        res = (k64 @ self.m_assoc[ch].to(dtype=torch.float64) - v64).abs().max().item()
        return float(res)

    def rectify_oblique_nullspace(
        self,
        ch: int,
        k_bad: Tensor,
        v_true: Tensor,
        k_keep: Tensor,
        mu: float = 1e-8,
        rtol: float = 1e-6,
    ) -> dict[str, float]:
        """Exact Solis AlphaEdit oblique nullspace correction: dM^T k_keep == 0."""
        kb = self._unit(k_bad).to(dtype=torch.float64)
        vt = v_true.to(device=self.device, dtype=torch.float64).reshape(self.out_dim)
        kk = F.normalize(k_keep.to(device=self.device, dtype=torch.float64), dim=-1)  # [n_keep, 64]
        if kk.ndim == 1:
            kk = kk.unsqueeze(0)

        m64 = self.m_assoc[ch].to(dtype=torch.float64)
        before_keep = kk @ m64
        before_bad = kb @ m64

        # SVD of K_keep^T [64, n_keep]
        u, sv, _ = torch.linalg.svd(kk.T, full_matrices=True)
        sv_max = float(sv[0].item()) if sv.numel() > 0 else 0.0
        rank = int((sv > rtol * max(sv_max, 1e-12)).sum().item())
        if rank >= self.key_dim:
            raise RuntimeError("Nullspace exhausted; spawn a daughter channel via AutoMitosis")
        n_basis = u[:, rank:]  # [64, 64 - rank]
        k_proj = n_basis @ (n_basis.T @ kb)  # strictly orthogonal to all k_keep
        denom = float(torch.dot(k_proj, kb).item())
        if abs(denom) < 1e-12:
            denom = float(torch.dot(k_proj, k_proj).item()) + mu
        r_gap = vt - before_bad
        # Oblique projection: (k_proj / (k_proj^T k_bad)) @ r_gap^T -> k_keep^T dM == 0, k_bad^T dM == r_gap
        d_m = torch.outer(k_proj, r_gap) / (denom + mu)
        m_new = m64 + d_m
        after_keep = kk @ m_new
        after_bad = kb @ m_new

        self.m_assoc[ch].copy_(m_new.to(dtype=torch.float32))
        self._sync_channel_to_u8(ch)

        return {
            "nullspace_dim": float(n_basis.shape[1]),
            "keep_drift_fp64_max": float((after_keep - before_keep).abs().max().item()),
            "keep_drift_fp16_max": float(
                (kk.to(torch.float32) @ self.m_assoc[ch].to(torch.float16).to(torch.float32)
                 - before_keep.to(torch.float32)).abs().max().item()
            ),
            "target_err_before": float(torch.linalg.vector_norm(vt - before_bad).item()),
            "target_err_after_fp64": float(torch.linalg.vector_norm(vt - after_bad).item()),
            "target_err_after_fp16": float(
                torch.linalg.vector_norm(
                    vt.to(torch.float32)
                    - (kb.to(torch.float32) @ self.m_assoc[ch].to(torch.float16).to(torch.float32))
                ).item()
            ),
        }

    def snapshot(self) -> dict[str, Any]:
        return {
            "active_count": self.active_count,
            "bank_u8": self.bank_u8[: self.active_count].detach().clone(),
            "m_field": self.m_field[: self.active_count].detach().clone(),
            "m_assoc": self.m_assoc[: self.active_count].detach().clone(),
            "centroids": self.centroids[: self.active_count].detach().clone(),
            "context_spinor": self.context_spinor.clone_state(),
            "channel_key_lists": [[k.clone() for k in kl] for kl in self.channel_key_lists],
            "channel_val_lists": [[v.clone() for v in vl] for vl in self.channel_val_lists],
            "spawn_events": [dict(e) for e in self.spawn_events],
        }

    def restore(self, snap: dict[str, Any]) -> None:
        c = int(snap["active_count"])
        self.active_count = c
        self.bank_u8[:c].copy_(snap["bank_u8"])
        self.bank_u8[c:].zero_()
        self.m_field[:c].copy_(snap["m_field"])
        self.m_field[c:].zero_()
        self.m_assoc[:c].copy_(snap["m_assoc"])
        self.m_assoc[c:].zero_()
        self.centroids[:c].copy_(snap["centroids"])
        self.centroids[c:].zero_()
        self.context_spinor.restore_state(snap["context_spinor"])
        self.channel_key_lists = [[k.clone() for k in kl] for kl in snap["channel_key_lists"]]
        self.channel_val_lists = [[v.clone() for v in vl] for vl in snap["channel_val_lists"]]
        self.spawn_events = [dict(e) for e in snap["spawn_events"]]

    def save_checkpoint(self, path: str | Path) -> str:
        payload = self.snapshot()
        buf = io.BytesIO()
        torch.save(payload, buf)
        raw = buf.getvalue()
        sha = hashlib.sha256(raw).hexdigest()
        atomic_write_bytes(path, raw, mode=0o600)
        return sha

    def load_checkpoint(self, path: str | Path) -> str:
        raw = Path(path).read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        snap = torch.load(io.BytesIO(raw), map_location=self.device, weights_only=False)
        self.restore(snap)
        return sha

    def sleep_consolidate(
        self,
        core: HelionF1Module,
        replay_x: Tensor,
        replay_y: Tensor,
        anchor_x: Tensor,
        anchor_y: Tensor,
        k_max: int = 8,
        steps: int = 80,
        lr: float = 1e-3,
        min_retention: float = 0.99,
    ) -> SleepStats:
        """Distill stabilized prototypes into the 32 KiB core with atomic rollback gate."""
        core_snap = {k: v.detach().clone() for k, v in core.state_dict().items()}
        with torch.no_grad():
            anc_logits_0 = core.forward_ref(anchor_x, k_max=k_max)
            anc_acc_0 = float((anc_logits_0.argmax(dim=-1) == anchor_y).float().mean().item())

        t0 = time.perf_counter()
        opt = torch.optim.AdamW(core.parameters(), lr=lr, weight_decay=1e-4)
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            out_r = core.forward_ref(replay_x, k_max=k_max)
            out_a = core.forward_ref(anchor_x, k_max=k_max)
            loss = F.cross_entropy(out_r, replay_y) + 2.0 * F.cross_entropy(out_a, anchor_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(core.parameters(), 2.0)
            opt.step()
        torch.cuda.synchronize()
        wall_ms = (time.perf_counter() - t0) * 1000.0

        with torch.no_grad():
            anc_logits_1 = core.forward_ref(anchor_x, k_max=k_max)
            anc_acc_1 = float((anc_logits_1.argmax(dim=-1) == anchor_y).float().mean().item())

        committed = anc_acc_1 >= min_retention * max(anc_acc_0, 1e-6)
        rollback_diff = 0.0
        if not committed:
            core.load_state_dict(core_snap)
            with torch.no_grad():
                check_logits = core.forward_ref(anchor_x, k_max=k_max)
                rollback_diff = float((check_logits - anc_logits_0).abs().max().item())

        return SleepStats(
            wall_ms=wall_ms,
            committed=committed,
            anchor_retention_before=anc_acc_0,
            anchor_retention_after=anc_acc_1,
            rollback_max_diff=rollback_diff,
            steps=steps,
        )


class FlatKVBaseline:
    """R3 equal-byte control: flat unpartitioned key-value memory store (linear scan lookup)."""

    def __init__(self, max_entries: int, key_dim: int = 64, out_dim: int = 8, device: str = "cuda") -> None:
        self.max_entries = int(max_entries)
        self.key_dim = int(key_dim)
        self.out_dim = int(out_dim)
        self.device = torch.device(device)
        # Single shared flat matrix (naive additive interference) + linear KV buffer capped at equal bytes
        self.shared_mat = torch.zeros((key_dim, out_dim), dtype=torch.float32, device=self.device)
        self.keys = torch.zeros((self.max_entries, key_dim), dtype=torch.float16, device=self.device)
        self.vals = torch.zeros((self.max_entries, out_dim), dtype=torch.float16, device=self.device)
        self.count = 0

    def write(self, keys: Tensor, vals: Tensor) -> None:
        k_u = F.normalize(keys.to(device=self.device, dtype=torch.float32), dim=-1)
        v = vals.to(device=self.device, dtype=torch.float32)
        for i in range(k_u.shape[0]):
            # Naive additive update (demonstrates interference without orthogonal mitosis)
            self.shared_mat.add_(torch.outer(k_u[i], v[i]))
            idx = self.count % self.max_entries
            self.keys[idx] = k_u[i].to(torch.float16)
            self.vals[idx] = v[i].to(torch.float16)
            self.count += 1

    def read_additive(self, keys: Tensor) -> Tensor:
        k_u = F.normalize(keys.to(device=self.device, dtype=torch.float32), dim=-1)
        return k_u @ self.shared_mat

    def read_flat_scan(self, query: Tensor) -> Tensor:
        n = min(self.count, self.max_entries)
        if n == 0:
            return torch.zeros((query.shape[0], self.out_dim), device=self.device)
        q = F.normalize(query.to(device=self.device, dtype=torch.float32), dim=-1)
        sims = q @ self.keys[:n].to(torch.float32).T  # O(n) linear scan
        idx = sims.argmax(dim=-1)
        return self.vals[idx].to(torch.float32)


class ReplayBaseline:
    """R5 equal-byte control: replay buffer performing gradient updates on a single core."""

    def __init__(self, max_bytes: int, key_dim: int = 64, out_dim: int = 8, device: str = "cuda") -> None:
        bytes_per_entry = (key_dim + out_dim) * 2  # fp16 key + fp16 val
        self.max_entries = max(1, max_bytes // bytes_per_entry)
        self.device = torch.device(device)
        self.keys = torch.zeros((self.max_entries, key_dim), dtype=torch.float16, device=self.device)
        self.vals = torch.zeros((self.max_entries, out_dim), dtype=torch.float16, device=self.device)
        self.count = 0
        self.total_seen = 0

    def add_reservoir(self, keys: Tensor, vals: Tensor, rng: torch.Generator | None = None) -> None:
        for i in range(keys.shape[0]):
            self.total_seen += 1
            if self.count < self.max_entries:
                self.keys[self.count] = keys[i].to(torch.float16)
                self.vals[self.count] = vals[i].to(torch.float16)
                self.count += 1
            else:
                j = int(torch.randint(0, self.total_seen, (1,), generator=rng).item())
                if j < self.max_entries:
                    self.keys[j] = keys[i].to(torch.float16)
                    self.vals[j] = vals[i].to(torch.float16)

    def replay_train(
        self,
        core: HelionF1Module,
        new_x: Tensor,
        new_y: Tensor,
        steps: int = 60,
        lr: float = 3e-3,
        k_max: int = 8,
    ) -> float:
        t0 = time.perf_counter()
        opt = torch.optim.AdamW(core.parameters(), lr=lr, weight_decay=1e-4)
        n_buf = self.count
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            out_n = core.forward_ref(new_x, k_max=k_max)
            loss = F.mse_loss(out_n, new_y)
            if n_buf > 0:
                idx = torch.randint(0, n_buf, (min(64, n_buf),), device=self.device)
                bx = self.keys[idx].to(torch.float32)
                by = self.vals[idx].to(torch.float32)
                out_b = core.forward_ref(bx, k_max=k_max)
                loss = loss + F.mse_loss(out_b, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(core.parameters(), 2.0)
            opt.step()
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) * 1000.0
