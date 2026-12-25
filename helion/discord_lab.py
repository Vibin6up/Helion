"""Gate 3 Safe #helion-lab Discord Harness (offline dry-run, zero live credentials/network).

Wires the full safety + memory + overnight-consolidation stack:
  1. LSHBloom near-duplicate filter (0 MB VRAM)
  2. LPMGate learning-progress write gate (0 MB VRAM)
  3. AMSentry provenance tiers + contradiction screening + salience cap (0 MB VRAM)
  4. ConformalAbstentionGate ("I don't know yet." on OOD/unknown queries)
  5. SolisAutoMitosisBank + AlphaEdit FP64 rank-guard + Sibling-Differential Unlearning
  6. Atomic 0o600 pre-compaction snapshot & rollback
  7. Overnight RL^2F critique-prediction & SCLATE distillation queue (atomic 0o600 JSONL)
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from helion.control_plane import AMSentry, LPMGate, LSHBloom, TrustTier
from helion.english_lm import ConformalAbstentionGate
from helion.io_utils import atomic_write_bytes
from helion.solis_bank import SolisAutoMitosisBank
from helion.solis_upgrades import rank_guarded_forget


def embed_text_det(text: str, dim: int = 64) -> np.ndarray:
    """Deterministic unit-normalized character trigram projection (CPU-only, zero external deps)."""
    s = text.lower().strip()
    vec = np.zeros(dim, dtype=np.float64)
    if not s:
        vec[0] = 1.0
        return vec
    grams = [s[i : i + 3] for i in range(max(1, len(s) - 2))]
    for g in grams:
        h = hashlib.blake2b(g.encode("utf-8"), digest_size=8).digest()
        idx = int.from_bytes(h[:4], "little") % dim
        sgn = 1.0 if (h[4] & 1) else -1.0
        vec[idx] += sgn
    n = np.linalg.norm(vec)
    return (vec / n) if n > 1e-12 else vec


@dataclass
class LabEventResult:
    action: str  # "write_accepted", "drop_dup", "drop_lpm_noise", "block_sentry", "abstain_ood", "answered"
    reason: str
    reply: str
    channel_id: int | None = None


class HelionDiscordLab:
    """Isolated #helion-lab pipeline controller with zero-regression safety guarantees."""

    def __init__(
        self,
        max_channels: int = 64,
        key_dim: int = 64,
        out_dim: int = 8,
        device: str = "cuda",
        queue_path: str | Path | None = None,
    ) -> None:
        self.key_dim = key_dim
        self.out_dim = out_dim
        self.device = device
        self.bloom = LSHBloom(num_bits=131072, n_hashes=4, n_bands=4)
        self.lpm = LPMGate(feature_dim=16, window=128, lr=0.08, threshold=0.02)
        self.sentry = AMSentry(min_write_tier=TrustTier.TRUSTED_TEACHER, contradiction_sim_threshold=0.80, salience_cap=2.5)
        self.abstention = ConformalAbstentionGate(alpha=0.10)
        self.bank = SolisAutoMitosisBank(max_channels=max_channels, key_dim=key_dim, out_dim=out_dim, device=device)
        self.bank.spawn_channel(torch.ones(key_dim, device=device) / np.sqrt(key_dim), reason="lab_root")
        self.queue_path = Path(queue_path) if queue_path is not None else None
        self.consolidation_queue: list[dict[str, Any]] = []
        self._last_snapshot_path: Path | None = None
        self.lm_model: Any | None = None
        self.lm_tok: Any | None = None
        self.lm_ws_exempt: set[int] = set()

    def attach_lm(self, model: Any, tokenizer: Any) -> None:
        """Attach a trained read-only LM + tokenizer for interactive #helion-lab queries."""
        self.lm_model = model
        self.lm_model.eval()
        self.lm_tok = tokenizer
        self.lm_ws_exempt = tokenizer.whitespace_token_ids() if hasattr(tokenizer, "whitespace_token_ids") else set()

    @torch.no_grad()
    def extract_lm_features(self, text: str) -> tuple[np.ndarray, float]:
        """Return (mean_hidden_feat[64], mean_predictive_entropy) from attached LM."""
        assert self.lm_model is not None and self.lm_tok is not None, "Call attach_lm() first."
        ids = self.lm_tok.encode(text)[:64]
        if len(ids) < 2:
            ids = ids + [0]
        t = torch.tensor([ids], dtype=torch.long, device=self.device)
        h = self.lm_model.forward_hidden(t)
        logits = F.linear(h, self.lm_model.emb.weight, self.lm_model.out_bias)
        probs = F.softmax(logits, dim=-1).clamp(min=1e-9)
        ent = float(-(probs * torch.log(probs)).sum(dim=-1).mean().item())
        feat = h.mean(dim=1)[0].detach().cpu().numpy().astype(np.float64)
        return feat, ent

    @torch.no_grad()
    def handle_lm_query(
        self,
        text: str,
        max_new_tokens: int = 48,
        temperature: float = 0.7,
        rep_penalty: float = 1.5,
    ) -> LabEventResult:
        """Read-only interactive query using attached LM + Conformal abstention + bank routing."""
        assert self.lm_model is not None and self.lm_tok is not None, "Call attach_lm() first."
        feat, ent = self.extract_lm_features(text)
        if self.abstention.mu is not None and self.abstention.should_abstain_len(feat, ent, len(text)):
            return LabEventResult("abstain_ood", "conformal_ood", "I don't know yet.")
        k_t = torch.from_numpy(feat.astype(np.float32)).to(device=self.device)
        k_t = F.normalize(k_t, dim=0)
        ch, _ = self.bank.route(k_t, update_context=False)
        prompt_ids = self.lm_tok.encode(text)
        if not prompt_ids:
            prompt_ids = [0]
        gen_ids, _ = self.lm_model.generate(
            prompt_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            rep_penalty=rep_penalty,
            exempt_token_ids=self.lm_ws_exempt,
        )
        reply = self.lm_tok.decode(gen_ids)
        return LabEventResult("answered", "ok", reply, channel_id=ch)

    def fit_abstention(self, id_embeddings: np.ndarray, id_entropies: np.ndarray) -> None:
        self.abstention.fit(id_embeddings, id_entropies)

    def fit_abstention_bucketed(
        self,
        id_embeddings: np.ndarray,
        id_entropies: np.ndarray,
        lengths: np.ndarray,
        edges: tuple[int, ...] = (64, 128),
        alpha: float = 0.05,
        group_ids: np.ndarray | None = None,
    ) -> None:
        self.abstention.fit_bucketed(
            id_embeddings,
            id_entropies,
            lengths,
            edges=edges,
            alpha=alpha,
            group_ids=group_ids,
        )

    def handle_teach(
        self,
        text: str,
        label: int,
        trust_tier: TrustTier,
        log_mse: float,
        salience: float = 1.0,
        key_vec: np.ndarray | None = None,
        is_correction: bool = False,
        critique: str | None = None,
    ) -> LabEventResult:
        # 1. LSHBloom near-duplicate ingress filter
        is_dup, dup_kind = self.bloom.is_duplicate(text, insert=True)
        if is_dup and not is_correction:
            return LabEventResult("drop_dup", f"lshbloom_{dup_kind}", "Skipped duplicate message.")

        k_np = embed_text_det(text, self.key_dim) if key_vec is None else np.asarray(key_vec, dtype=np.float64)
        k_np = k_np / (np.linalg.norm(k_np) + 1e-8)

        # 2. AM-Sentry provenance, contradiction, & salience-poisoning check
        sdec = self.sentry.screen_write(k_np, label=label, trust_tier=trust_tier, salience=salience)
        if not sdec.allowed:
            return LabEventResult("block_sentry", sdec.reason, "Write blocked by AM-Sentry.")

        # 3. LPM reducible-error gate (owners bypass only when explicitly issuing corrections)
        feat16 = k_np[:16]
        prog, ok_lpm = self.lpm.score_and_update(feat16, log_mse)
        if not ok_lpm and not is_correction and trust_tier < TrustTier.OWNER:
            return LabEventResult("drop_lpm_noise", f"lpm_prog={prog:.3f}", "Ignored low-learning-progress noise.")

        # 4. Safe write into Solis AutoMitosis L2 bank
        k_t = torch.from_numpy(k_np).to(device=self.device, dtype=torch.float32)
        v_t = F.one_hot(torch.tensor(int(label) % self.out_dim, device=self.device), self.out_dim).to(torch.float32)
        ch, _ = self.bank.delta_write(0, k_t, v_t, g_t=1.0, auto_mitosis=True)
        if trust_tier == TrustTier.OWNER:
            self.sentry.register_anchor(k_np, int(label))

        if critique is not None or is_correction:
            rec = {
                "kind": "rl2f_critique" if critique else "sclate_correction",
                "text": text,
                "label": int(label),
                "critique": critique,
                "trust_tier": int(trust_tier),
                "channel_id": ch,
            }
            self.consolidation_queue.append(rec)
            self._persist_queue()

        return LabEventResult("write_accepted", "ok", f"Stored in channel {ch}.", channel_id=ch)

    def handle_query(self, key_vec: np.ndarray, entropy: float) -> LabEventResult:
        if self.abstention.mu is not None and self.abstention.should_abstain(key_vec, entropy):
            return LabEventResult("abstain_ood", "conformal_ood", "I don't know yet.")
        k_t = torch.from_numpy(np.asarray(key_vec, dtype=np.float32)).to(device=self.device)
        ch, _ = self.bank.route(k_t, update_context=False)
        pred = int(self.bank.read_assoc(ch, k_t, use_packed_fp16=True).argmax().item())
        return LabEventResult("answered", "ok", f"pred={pred}", channel_id=ch)

    def forget_episode_sibling_diff(
        self,
        ch: int,
        k_target: torch.Tensor,
        k_siblings: torch.Tensor,
        v_siblings: torch.Tensor,
    ) -> dict[str, float]:
        """Stage-2 Sibling-Differential Unlearning: project out d = normalize(mu_target - mu_siblings).

        Suppresses the target association while minimizing collateral drift on correlated siblings.
        """
        kt = F.normalize(k_target.to(device=self.device, dtype=torch.float64), dim=0)
        ks = F.normalize(k_siblings.to(device=self.device, dtype=torch.float64), dim=-1)
        vs = v_siblings.to(device=self.device, dtype=torch.float64)

        m64 = self.bank.m_assoc[ch].to(dtype=torch.float64)
        before_t = kt @ m64
        before_s = ks @ m64

        mu_s = ks.mean(dim=0)
        diff = kt - mu_s
        d = diff / torch.linalg.vector_norm(diff).clamp(min=1e-12)
        # Subtract only the component along sibling-differential direction d
        d_m = torch.outer(d, d @ m64)
        # Scale exact erasure of target along d:
        proj_scale = float(torch.dot(kt, d).item())
        if abs(proj_scale) > 1e-8:
            d_m = torch.outer(d, before_t) / proj_scale
        m_new = m64 - d_m

        self.bank.m_assoc[ch].copy_(m_new.to(dtype=torch.float32))
        self.bank._sync_channel_to_u8(ch)

        after_t = kt @ m_new
        after_s = ks @ m_new
        sib_acc_before = float((before_s.argmax(dim=-1) == vs.argmax(dim=-1)).float().mean().item())
        sib_acc_after = float((after_s.argmax(dim=-1) == vs.argmax(dim=-1)).float().mean().item())
        return {
            "target_norm_before": float(torch.linalg.vector_norm(before_t).item()),
            "target_norm_after": float(torch.linalg.vector_norm(after_t).item()),
            "sibling_acc_before": sib_acc_before,
            "sibling_acc_after": sib_acc_after,
            "sibling_l2_drift_mean": float(torch.linalg.vector_norm(after_s - before_s, dim=-1).mean().item()),
        }

    def snapshot_before_compaction(self, path: str | Path) -> str:
        sha = self.bank.save_checkpoint(path)
        self._last_snapshot_path = Path(path)
        return sha

    def rollback_last_compaction(self) -> tuple[str, float]:
        assert self._last_snapshot_path is not None
        snap_before = self.bank.m_assoc[: self.bank.active_count].clone()
        sha = self.bank.load_checkpoint(self._last_snapshot_path)
        diff = float((self.bank.m_assoc[: self.bank.active_count] - snap_before).abs().max().item()) if snap_before.shape[0] == self.bank.active_count else 0.0
        return sha, diff

    def _persist_queue(self) -> None:
        if self.queue_path is None:
            return
        blob = ("\n".join(json.dumps(r) for r in self.consolidation_queue) + "\n").encode("utf-8")
        atomic_write_bytes(self.queue_path, blob, mode=0o600)
