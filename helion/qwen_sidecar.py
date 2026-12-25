"""Path B: Frozen Local Qwen3-1.7B + Helion x Solis Sidecar (Tiers 1, 2, & 3).

Provides:
  - PlainVectorRAG: baseline cosine-similarity vector DB control (no AM-Sentry, no surgical
    nullspace unlearning, no calibrated abstention).
  - QwenHiddenEmbedder: strictly local_files_only=True extractor projecting frozen Qwen3-1.7B
    mid-layer hidden states via fixed orthonormal JL matrix (d_qwen -> 64) for Tier 2 routing.
  - LatentHippocampusAdapter: ~1.1M-param zero-gate residual adapter injecting Solis+s2 memory
    readouts directly into a middle transformer layer of frozen Qwen3-1.7B for Tier 3.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


@dataclass
class RAGEntry:
    key: np.ndarray
    text: str
    label: int


class PlainVectorRAG:
    """Minimal baseline vector-DB RAG control (append-only cosine search, zero safety tiers)."""

    def __init__(self, sim_threshold: float = 0.0) -> None:
        self.entries: list[RAGEntry] = []
        self.sim_threshold = float(sim_threshold)

    def add(self, key: np.ndarray, text: str, label: int, trust_tier: Any = None, salience: float = 1.0) -> None:
        k = np.asarray(key, dtype=np.float64)
        k = k / (np.linalg.norm(k) + 1e-12)
        self.entries.append(RAGEntry(key=k, text=text, label=int(label)))

    def query(self, key: np.ndarray) -> tuple[int | None, float]:
        if not self.entries:
            return None, 0.0
        q = np.asarray(key, dtype=np.float64)
        q = q / (np.linalg.norm(q) + 1e-12)
        sims = [float(np.dot(q, e.key)) for e in self.entries]
        best_i = int(np.argmax(sims))
        if sims[best_i] < self.sim_threshold:
            return None, sims[best_i]
        return self.entries[best_i].label, sims[best_i]

    def naive_forget_exact(self, text: str) -> int:
        before = len(self.entries)
        self.entries = [e for e in self.entries if e.text != text]
        return before - len(self.entries)


class LatentHippocampusAdapter(nn.Module):
    """Lightweight residual adapter feeding Solis 64-d memory readout into frozen Qwen mid-layer.

    Uses bias=False by default so zero/empty Solis readouts map strictly to 0.0 and
    constant-bias collapse (arXiv:2612.26220) is structurally prevented.
    """

    def __init__(self, d_mem: int = 64, d_hidden: int = 256, d_qwen: int = 2048, bias: bool = False) -> None:
        super().__init__()
        self.fc1 = nn.Linear(d_mem, d_hidden, bias=bias)
        self.fc2 = nn.Linear(d_hidden, d_qwen, bias=bias)
        self.gate = nn.Parameter(torch.zeros(1))  # zero-init so base Qwen is exact identity when untrained!
        nn.init.normal_(self.fc2.weight, std=0.01)
        if bias:
            nn.init.zeros_(self.fc2.bias)

    def forward(self, mem_vec: Tensor) -> Tensor:
        h = F.gelu(self.fc1(mem_vec))
        return torch.tanh(self.gate) * self.fc2(h)


def make_jl_proj(d_in: int, d_out: int = 64, seed: int = 42, device: str = "cuda") -> Tensor:
    """Fixed orthonormal Johnson-Lindenstrauss projection matrix [d_in, d_out]."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    mat = torch.randn((d_in, d_out), generator=g, dtype=torch.float32)
    q, _ = torch.linalg.qr(mat)
    return q.to(device=device)


def load_cached_qwen(model_id: str = "Qwen/Qwen3-1.7B", device: str = "cuda") -> tuple[Any, Any]:
    """Load strictly locally-cached Qwen3-1.7B in bf16 (zero network calls)."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        local_files_only=True,
        torch_dtype=torch.bfloat16,
        device_map=device,
    )
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, tok


def compute_delta_geometry(deltas: Tensor) -> dict[str, float]:
    """Compute input-dependence geometry diagnostics on [N, D] residual deltas Δh(q).

    Checks against the constant-prefix collapse mode (arXiv:2612.26220):
      - mean_pairwise_cos: mean off-diagonal cosine similarity (<< 1.0 when input-dependent)
      - effective_rank: Roy & Vetterli spectral entropy effective rank of deltas
      - centered_effective_rank: effective rank of mean-centered deltas
      - l2_norm_mean / l2_norm_std / l2_norm_var
    """
    d = deltas.detach().to(dtype=torch.float32)
    if d.ndim != 2 or d.shape[0] < 2:
        raise ValueError(f"deltas must be 2D with N >= 2, got shape {tuple(d.shape)}")
    norms = torch.linalg.vector_norm(d, dim=-1)
    d_unit = d / norms.unsqueeze(-1).clamp(min=1e-12)
    gram = d_unit @ d_unit.T
    mask = ~torch.eye(d.shape[0], dtype=torch.bool, device=d.device)
    mean_pw_cos = float(gram[mask].mean().item())

    def _eff_rank(mat: Tensor) -> float:
        sv = torch.linalg.svdvals(mat)
        p = sv / sv.sum().clamp(min=1e-12)
        p_pos = p[p > 1e-12]
        ent = -torch.sum(p_pos * torch.log(p_pos))
        return float(torch.exp(ent).item())

    return {
        "mean_pairwise_cos": round(mean_pw_cos, 6),
        "effective_rank": round(_eff_rank(d), 4),
        "centered_effective_rank": round(_eff_rank(d - d.mean(dim=0, keepdim=True)), 4),
        "l2_norm_mean": round(float(norms.mean().item()), 6),
        "l2_norm_std": round(float(norms.std(unbiased=False).item()), 6),
        "l2_norm_var": round(float(norms.var(unbiased=False).item()), 6),
    }


def check_tier3_collapse_gate(res: dict[str, Any]) -> bool:
    """Return True iff Tier 3 latent transfer passes all arXiv:2612.26220 anti-collapse gates."""
    geom = res.get("delta_geometry", res)
    return bool(
        res["on_matched"] >= 0.95
        and res["on_mean"] <= 0.10
        and res["on_shuffled"] <= 0.10
        and geom["mean_pairwise_cos"] < 0.90
        and res["base_nll_drift"] <= 1e-5
    )


def check_tier3_causal_follow_gate(res: dict[str, Any], swapped_min: float = 0.90) -> bool:
    """Strict causal vector-following gate: requires anti-collapse gate AND swapped-target obedience."""
    if not check_tier3_collapse_gate(res):
        return False
    if "on_shuffled_follows_swapped_target" not in res:
        return False
    val = float(res["on_shuffled_follows_swapped_target"])
    if not math.isfinite(val):
        return False
    return val >= float(swapped_min)
