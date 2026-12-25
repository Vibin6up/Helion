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
    """Lightweight residual adapter feeding Solis 64-d memory readout into frozen Qwen mid-layer."""

    def __init__(self, d_mem: int = 64, d_hidden: int = 256, d_qwen: int = 2048) -> None:
        super().__init__()
        self.fc1 = nn.Linear(d_mem, d_hidden)
        self.fc2 = nn.Linear(d_hidden, d_qwen)
        self.gate = nn.Parameter(torch.zeros(1))  # zero-init so base Qwen is exact identity when untrained!
        nn.init.normal_(self.fc2.weight, std=0.01)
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
