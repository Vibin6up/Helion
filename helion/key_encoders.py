"""Leak-free, strictly dev-fitted 64-d unit-sphere key encoders for Path B (n037_a2).

Implements three clean encoders with zero task-specific vocabulary and zero answer/ID/channel
leakage, frozen immediately after fit_dev():
  1. CenteredL14JL64Encoder: mean-pooled frozen Qwen L14 with separate dev-only write/query
     template centering before JL-64 projection.
  2. EntitySpanL14JL64Encoder: general non-sentence-initial TitleCase/numeric entity-span
     extractor (fallback: drop standard English function words) -> frozen Qwen L14 mean-pool
     -> JL-64 -> dev-only shrinkage ZCA whitening.
  3. BM25LexicalHybridEncoder: BM25-weighted word + char-3gram multi-hash (blake2b) into 64-d
     unit sphere with dev-only IDF table and gentle proper-token field boost.
"""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

_EN_FUNC = frozenset(
    {
        "the", "a", "an", "for", "to", "of", "in", "on", "at", "by",
        "is", "are", "was", "were", "be", "been", "what", "which", "who",
        "its", "this", "that", "with", "from",
    }
)


def extract_entity_span_general(text: str) -> str:
    """Extract entity-identifying span without any task-specific word list.

    Prefers non-sentence-initial TitleCase or numeric tokens; falls back to dropping
    standard English function words (_EN_FUNC) when none are found.
    """
    words = re.findall(r"[A-Za-z0-9]+", text)
    prop = [w for i, w in enumerate(words) if i > 0 and (w[0].isupper() or w.isdigit())]
    if prop:
        return " ".join(prop)
    kept = [w for w in words if w.lower() not in _EN_FUNC]
    return " ".join(kept) if kept else text.strip()


def calibrate_balanced_threshold(pos_scores: Sequence[float] | np.ndarray, neg_scores: Sequence[float] | np.ndarray) -> float:
    """Dev-only balanced-accuracy (Youden-J) threshold maximizing 0.5 * (TPR + TNR)."""
    pos = np.asarray(pos_scores, dtype=np.float64).reshape(-1)
    neg = np.asarray(neg_scores, dtype=np.float64).reshape(-1)
    if pos.size == 0 or neg.size == 0:
        raise ValueError("pos_scores and neg_scores must be non-empty")
    vals = np.unique(np.concatenate([pos, neg]))
    if vals.size == 1:
        return float(vals[0])
    mids = 0.5 * (vals[:-1] + vals[1:])
    cands = np.concatenate([[vals[0] - 1e-6], mids, [vals[-1] + 1e-6]])
    best_t = float(cands[0])
    best_bal = -1.0
    for t in cands:
        tpr = float((pos >= t).mean())
        tnr = float((neg < t).mean())
        bal = 0.5 * (tpr + tnr)
        if bal > best_bal + 1e-12:
            best_bal = bal
            best_t = float(t)
    return best_t


class CenteredL14JL64Encoder:
    """Mean-pooled Qwen L14 with separate dev-only write & query template centering before JL-64."""

    name = "centered_l14_jl64"

    def __init__(self, jl: Tensor) -> None:
        self.jl = jl.detach().float()
        self.mu_w: Tensor | None = None
        self.mu_q: Tensor | None = None
        self._fitted = False

    def fit_dev(self, write_vecs: Tensor, query_vecs: Tensor) -> None:
        if self._fitted:
            raise RuntimeError("CenteredL14JL64Encoder is frozen after fit_dev()")
        self.mu_w = write_vecs.detach().float().mean(dim=0, keepdim=True).clone()
        self.mu_q = query_vecs.detach().float().mean(dim=0, keepdim=True).clone()
        self._fitted = True

    def encode_write(self, raw: Tensor) -> Tensor:
        assert self._fitted and self.mu_w is not None, "Call fit_dev() first"
        proj = (raw.detach().float() - self.mu_w) @ self.jl
        return F.normalize(proj, dim=-1)

    def encode_query(self, raw: Tensor) -> Tensor:
        assert self._fitted and self.mu_q is not None, "Call fit_dev() first"
        proj = (raw.detach().float() - self.mu_q) @ self.jl
        return F.normalize(proj, dim=-1)


class EntitySpanL14JL64Encoder:
    """Entity-span Qwen L14 -> JL-64 -> dev-only shrinkage ZCA whitening."""

    name = "entity_span_l14_jl64"

    def __init__(self, jl: Tensor, shrinkage: float = 0.15) -> None:
        self.jl = jl.detach().float()
        self.shrinkage = float(shrinkage)
        self.mu_s: Tensor | None = None
        self.w_white: Tensor | None = None
        self._fitted = False

    def fit_dev(self, dev_span_raw_l14: Tensor) -> None:
        if self._fitted:
            raise RuntimeError("EntitySpanL14JL64Encoder is frozen after fit_dev()")
        x = dev_span_raw_l14.detach().float() @ self.jl
        mu = x.mean(dim=0, keepdim=True)
        xc = x - mu
        denom = max(x.shape[0] - 1, 1)
        cov = (xc.T @ xc) / denom
        d = cov.shape[0]
        lam = self.shrinkage * float(torch.trace(cov).item()) / max(d, 1)
        lam = max(lam, 1e-6)
        evals, evecs = torch.linalg.eigh(cov + lam * torch.eye(d, device=cov.device, dtype=cov.dtype))
        w = evecs @ torch.diag(evals.clamp(min=1e-6).rsqrt()) @ evecs.T
        self.mu_s = mu.clone()
        self.w_white = w.clone()
        self._fitted = True

    def encode(self, raw_span_l14: Tensor) -> Tensor:
        assert self._fitted and self.mu_s is not None and self.w_white is not None, "Call fit_dev() first"
        x = raw_span_l14.detach().float() @ self.jl
        return F.normalize((x - self.mu_s) @ self.w_white, dim=-1)


class BM25LexicalHybridEncoder:
    """Zero-training BM25 + char-3gram multi-hash (blake2b) 64-d unit-sphere encoder."""

    name = "bm25_lexical_hybrid"

    def __init__(self, dim: int = 64, k1: float = 1.2, proper_boost: float = 2.0, lower_boost: float = 0.5) -> None:
        self.dim = int(dim)
        self.k1 = float(k1)
        self.proper_boost = float(proper_boost)
        self.lower_boost = float(lower_boost)
        self.df_w: dict[str, int] = {}
        self.n_docs: int = 0
        self._fitted = False

    def fit_dev(self, dev_texts: Sequence[str]) -> None:
        if self._fitted:
            raise RuntimeError("BM25LexicalHybridEncoder is frozen after fit_dev()")
        df: Counter[str] = Counter()
        for doc in dev_texts:
            for w in set(re.findall(r"[a-z0-9]+", doc.lower())):
                df[w] += 1
        self.df_w = dict(df)
        self.n_docs = len(dev_texts)
        self._fitted = True

    def encode_text(self, text: str, device: str | torch.device = "cuda") -> Tensor:
        assert self._fitted, "Call fit_dev() first"
        raw_words = re.findall(r"[A-Za-z0-9]+", text)
        v = np.zeros(self.dim, dtype=np.float64)
        tf = Counter(w.lower() for w in raw_words)
        prop_set = {w.lower() for i, w in enumerate(raw_words) if i > 0 and (w[0].isupper() or w.isdigit())}
        for w, c in tf.items():
            if w in _EN_FUNC:
                continue
            df_val = self.df_w.get(w, 0)
            idf = float(np.log((self.n_docs - df_val + 0.5) / (df_val + 0.5) + 1.0))
            boost = self.proper_boost if w in prop_set else self.lower_boost
            wt = boost * idf * (c * (self.k1 + 1.0)) / (c + self.k1)
            feats = [f"w:{w}"] + [f"g:{w[i : i + 3]}" for i in range(max(1, len(w) - 2))]
            for fi, feat in enumerate(feats):
                f_wt = wt if fi == 0 else 0.35 * wt
                h = hashlib.blake2b(feat.encode("utf-8"), digest_size=16).digest()
                for j in range(2):
                    idx = int.from_bytes(h[j * 4 : j * 4 + 4], "little") % self.dim
                    sgn = 1.0 if (h[8 + j] & 1) else -1.0
                    v[idx] += sgn * f_wt
        norm = float(np.linalg.norm(v))
        if norm > 1e-12:
            v /= norm
        return torch.from_numpy(v.astype(np.float32)).to(device=device)

    def encode_batch(self, texts: Sequence[str], device: str | torch.device = "cuda") -> Tensor:
        return torch.stack([self.encode_text(t, device=device) for t in texts], dim=0)
