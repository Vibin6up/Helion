"""n037_a1: Decisive Path B Held-Out Test (Both Question & Memory Necessary + Real Retrieval).

Addresses Astra 24c941f findings #3, #4, A1, A2, and C2:
  - Dual-attribute episodes: every entity E has TWO independently randomized attributes
    (`code` in 8 words, `color` in 8 disjoint words).
  - Consistent decodable 64-d value representation shared across dev and unseen splits:
    fixed orthonormal bases B_code (8x32) and B_color (8x32), v = cat([B_code[c], B_color[col]]) / sqrt(2).
  - Strictly disjoint splits (0 entity overlap, 0 (code, color) pair overlap, 0 template overlap):
      * 32 dev entities x 32 dev (code, color) pairs x dev templates
      * 32 unseen entities x 32 UNSEEN (code, color) pairs x UNSEEN paraphrase templates
      * 16 absent (unwritten) entities for abstention testing
  - Train LatentHippocampusAdapter (bias=False, 540,673 params) strictly on dev,
    fit dev-centered JL-64 text-to-key encoder & abstention threshold tau_abs strictly on dev,
    FREEZE EVERYTHING (Qwen, adapter, JL matrix, mu_dev, router, tau_abs),
    then write the 32 fresh unseen episodes AFTER freezing via blind centroid routing.
  - Full 8-row control table on identical unseen prompts (64 questions = 32 entities x 2 attrs,
    reporting complete normalized greedy string match + first-token diagnostic + 95% episode-clustered
    bootstrap CIs):
      1. prompt_only_hook_bypassed
      2. zero_vector_hook_active (plus max |Delta h_14| and held-out prose NLL drift)
      3. global_mean & norm_matched_const
      4. seeded_derangements (3 derangements + nearest-cosine close distractor)
      5. vector_only_prompt_masked
      6. oracle_address_supplied_vector (reader ceiling)
      7. full_real_retrieval_path (real text -> Qwen L14 JL-64 key -> blind router -> Solis read)
      8. fair_keyed_upsert_cosine_rag (same AM-Sentry trust tiers, versioned upsert, delete by ID,
         dev-calibrated abstention threshold, retrieved text in prompt, same greedy scorer)
  - Lifecycle replay on unseen episodes: single-attribute overwrite (code only, color unchanged),
    unrelated inserts (+16 distractors), /forget (oblique nullspace vs delete by ID),
    cold 0o600 restart, PUBLIC poison check, and single-attribute contrast flip verification.
"""

from __future__ import annotations

import hashlib
import io
import math
import os
import re
import stat
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from helion.control_plane import AMSentry, TrustTier
from helion.io_utils import atomic_write_bytes, atomic_write_json
from helion.qwen_sidecar import (
    LatentHippocampusAdapter,
    compute_delta_geometry,
    load_cached_qwen,
    make_jl_proj,
)
from helion.receipt_validator import build_run_manifest

_CODES = ("amber", "velvet", "cedar", "quartz", "maple", "coral", "linen", "bronze")
_COLORS = ("crimson", "violet", "ivory", "silver", "blue", "green", "red", "gold")

_DEV_ENTITIES = tuple(
    f"{p} {n}"
    for p, n in zip(
        ["Station", "Outpost", "Relay", "Harbor"] * 8,
        [
            "Vega", "Lyra", "Taro", "Kestrel", "Alder", "Bram", "Cove", "Dune",
            "Fern", "Gale", "Hale", "Iris", "Juno", "Kite", "Lark", "Moor",
            "Nori", "Opal", "Pine", "Quill", "Reed", "Sage", "Teal", "Umber",
            "Vale", "Wren", "Yarrow", "Zinnia", "Aster", "Briar", "Clover", "Drake",
        ],
    )
)
_TEST_ENTITIES = tuple(
    f"{p} {n}"
    for p, n in zip(
        ["Beacon", "Depot", "Vault", "Sector"] * 8,
        [
            "Orin", "Calyx", "Beryl", "Sable", "Rowan", "Sorrel", "Linden", "Thistle",
            "Flax", "Pebble", "Sedge", "Nettle", "Spruce", "Myrtle", "Tansy", "Clove",
            "Trellis", "Gorse", "Sloop", "Cairn", "Fjord", "Knoll", "Ledge", "Mesa",
            "Niche", "Plinth", "Ridge", "Shoal", "Tarn", "Weir", "Cinder", "Basalt",
        ],
    )
)
_ABSENT_DEV_ENTITIES = tuple(f"Arch {n}" for n in ("Sol", "Nox", "Pax", "Vex", "Lux", "Kora", "Tiv", "Ryn"))
_ABSENT_TEST_ENTITIES = tuple(
    f"Tower {n}"
    for n in (
        "Zeph", "Boon", "Dusk", "Eon", "Fray", "Grit", "Haze", "Jinx",
        "Kelp", "Loom", "Mist", "Nook", "Oath", "Pith", "Rime", "Soot",
    )
)

_DEV_CODE_TEMPLATES = (
    "The access code for {E} is",
    "Record the gate code for {E}:",
)
_DEV_COLOR_TEMPLATES = (
    "The badge color for {E} is",
    "Record the tag color for {E}:",
)
_TEST_CODE_TEMPLATE = "State the entry code assigned to {E}:"
_TEST_COLOR_TEMPLATE = "State the badge hue assigned to {E}:"
_MASKED_PROMPT = "State the assigned value:"


def _norm_word(s: str) -> str:
    toks = re.findall(r"[a-z]+", s.lower().strip())
    return toks[0] if toks else ""


def _build_balanced_pair_split(seed: int = 2026) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """Partition all 64 (code, color) combinations into 2 disjoint 32-pair balanced splits."""
    # Checkerboard partition guarantees 0 overlap AND exact 4x balance per code and per color!
    dev_pairs = [(c, col) for c in range(8) for col in range(8) if (c + col) % 2 == 0]
    test_pairs = [(c, col) for c in range(8) for col in range(8) if (c + col) % 2 == 1]
    assert len(dev_pairs) == 32 and len(test_pairs) == 32
    assert set(dev_pairs).isdisjoint(set(test_pairs))
    rng = np.random.default_rng(seed)
    rng.shuffle(dev_pairs)
    rng.shuffle(test_pairs)
    return dev_pairs, test_pairs


def _cluster_bootstrap_ci(
    ep_correct: list[float], n_boot: int = 2000, seed: int = 2026
) -> tuple[float, float, float]:
    """Return (mean, ci95_low, ci95_high) clustered by independent episode."""
    arr = np.asarray(ep_correct, dtype=np.float64)
    if len(arr) == 0:
        return 0.0, 0.0, 0.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    return float(arr.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


class MultiChannelDeltaBank64:
    """Self-contained 64->64 multi-channel Solis delta-rule bank with blind centroid routing.

    Matches SolisAutoMitosisBank math (Woodbury FP64 ridge refresh, oblique nullspace deletion,
    atomic 0o600 persistence) with out_dim=64 for dual-attribute decodable value vectors.
    """

    def __init__(self, max_channels: int = 64, key_dim: int = 64, val_dim: int = 64, max_keys_per_ch: int = 4) -> None:
        self.max_channels = int(max_channels)
        self.key_dim = int(key_dim)
        self.val_dim = int(val_dim)
        self.max_keys_per_ch = int(max_keys_per_ch)
        self.m_assoc = torch.zeros((self.max_channels, key_dim, val_dim), dtype=torch.float32, device="cuda")
        self.centroids = torch.zeros((self.max_channels, key_dim), dtype=torch.float32, device="cuda")
        self.active_count = 0
        self.ch_keys: list[dict[str, torch.Tensor]] = []
        self.ch_vals: list[dict[str, torch.Tensor]] = []
        self._id_to_ch: dict[str, int] = {}

    def _spawn(self, key: torch.Tensor) -> int:
        if self.active_count >= self.max_channels:
            raise RuntimeError("MultiChannelDeltaBank64 full")
        ch = self.active_count
        self.m_assoc[ch].zero_()
        self.centroids[ch] = F.normalize(key.to(dtype=torch.float32, device="cuda"), dim=0)
        self.ch_keys.append({})
        self.ch_vals.append({})
        self.active_count += 1
        return ch

    def _refresh_ch(self, ch: int, mu: float = 1e-6) -> None:
        if not self.ch_keys[ch]:
            self.m_assoc[ch].zero_()
            return
        ids = list(self.ch_keys[ch].keys())
        ks = F.normalize(torch.stack([self.ch_keys[ch][i] for i in ids]).double(), dim=-1)
        vs = torch.stack([self.ch_vals[ch][i] for i in ids]).double()
        gram = ks @ ks.T + mu * torch.eye(len(ids), dtype=torch.float64, device="cuda")
        m64 = ks.T @ torch.linalg.solve(gram, vs)
        self.m_assoc[ch].copy_(m64.float())
        # Keep centroid equal to normalized mean of active keys in channel
        self.centroids[ch] = F.normalize(ks.mean(dim=0).float(), dim=0)

    def upsert(self, record_id: str, key: torch.Tensor, val: torch.Tensor) -> int:
        ku = F.normalize(key.to(dtype=torch.float32, device="cuda"), dim=0)
        vu = val.to(dtype=torch.float32, device="cuda")
        if record_id in self._id_to_ch:
            ch = self._id_to_ch[record_id]
        else:
            if self.active_count == 0:
                ch = self._spawn(ku)
            else:
                sims = self.centroids[: self.active_count] @ ku
                best_ch = int(sims.argmax().item())
                if len(self.ch_keys[best_ch]) < self.max_keys_per_ch:
                    ch = best_ch
                elif self.active_count < self.max_channels:
                    ch = self._spawn(ku)
                else:
                    ch = int(np.argmin([len(d) for d in self.ch_keys]))
            self._id_to_ch[record_id] = ch
        self.ch_keys[ch][record_id] = ku.detach().clone()
        self.ch_vals[ch][record_id] = vu.detach().clone()
        self._refresh_ch(ch)
        return ch

    def delete_oblique(self, record_id: str) -> dict[str, float]:
        if record_id not in self._id_to_ch:
            return {"deleted": 0.0, "sib_drift": 0.0, "target_norm_after": 0.0}
        ch = self._id_to_ch.pop(record_id)
        k_del = self.ch_keys[ch].pop(record_id).double()
        self.ch_vals[ch].pop(record_id)
        sib_drift = 0.0
        if self.ch_keys[ch]:
            kk = F.normalize(torch.stack(list(self.ch_keys[ch].values())).double(), dim=-1)
            m64 = self.m_assoc[ch].double()
            before_keep = kk @ m64
            before_bad = k_del @ m64
            u, sv, _ = torch.linalg.svd(kk.T, full_matrices=True)
            sv_max = float(sv[0].item()) if sv.numel() > 0 else 0.0
            rank = int((sv > 1e-6 * max(sv_max, 1e-12)).sum().item())
            n_basis = u[:, rank:]
            k_proj = n_basis @ (n_basis.T @ k_del)
            denom = float(torch.dot(k_proj, k_del).item())
            d_m = torch.outer(k_proj, -before_bad) / (denom + 1e-8)
            m_new = m64 + d_m
            sib_drift = float(((kk @ m_new) - before_keep).abs().max().item())
            self.m_assoc[ch].copy_(m_new.float())
            self.centroids[ch] = F.normalize(kk.mean(dim=0).float(), dim=0)
        else:
            self.m_assoc[ch].zero_()
        norm_after = float(torch.linalg.vector_norm(k_del.float() @ self.m_assoc[ch]).item())
        return {"deleted": 1.0, "sib_drift": sib_drift, "target_norm_after": norm_after}

    def blind_read(self, query_key: torch.Tensor, top_k: int = 4) -> tuple[torch.Tensor, int, list[int], float]:
        """Blind retrieval using ONLY query_key (no record_id, no channel oracle, no ledger)."""
        if self.active_count == 0:
            return torch.zeros(self.val_dim, device="cuda"), -1, [], 0.0
        qu = F.normalize(query_key.to(dtype=torch.float32, device="cuda"), dim=0)
        sims = self.centroids[: self.active_count] @ qu
        k_eff = min(top_k, self.active_count)
        top_vals, top_idxs = torch.topk(sims, k_eff)
        ch_list = [int(i.item()) for i in top_idxs]
        # Score candidates by readout norm (in-memory orthogonal keys have norm ~1.0; absent keys ~0.0)
        best_ch = ch_list[0]
        best_vec = qu @ self.m_assoc[best_ch]
        best_score = float(torch.linalg.vector_norm(best_vec).item())
        for ch_cand in ch_list[1:]:
            vec_c = qu @ self.m_assoc[ch_cand]
            sc_c = float(torch.linalg.vector_norm(vec_c).item())
            if sc_c > best_score:
                best_score = sc_c
                best_ch = ch_cand
                best_vec = vec_c
        return best_vec, best_ch, ch_list, best_score

    def blind_read_top1(self, query_key: torch.Tensor) -> tuple[torch.Tensor, int, float]:
        """Strict top-1 centroid route read (zero channel search)."""
        if self.active_count == 0:
            return torch.zeros(self.val_dim, device="cuda"), -1, 0.0
        qu = F.normalize(query_key.to(dtype=torch.float32, device="cuda"), dim=0)
        sims = self.centroids[: self.active_count] @ qu
        best_ch = int(sims.argmax().item())
        vec = qu @ self.m_assoc[best_ch]
        return vec, best_ch, float(torch.linalg.vector_norm(vec).item())

    def save_0o600(self, path: Path) -> str:
        payload = {
            "active_count": self.active_count,
            "m_assoc": self.m_assoc[: self.active_count].detach().cpu(),
            "centroids": self.centroids[: self.active_count].detach().cpu(),
            "ch_keys": [{k: v.detach().cpu() for k, v in d.items()} for d in self.ch_keys],
            "ch_vals": [{k: v.detach().cpu() for k, v in d.items()} for d in self.ch_vals],
            "id_to_ch": dict(self._id_to_ch),
        }
        buf = io.BytesIO()
        torch.save(payload, buf)
        raw = buf.getvalue()
        atomic_write_bytes(path, raw, mode=0o600)
        return hashlib.sha256(raw).hexdigest()

    def load_0o600(self, path: Path) -> str:
        raw = path.read_bytes()
        payload = torch.load(io.BytesIO(raw), map_location="cuda", weights_only=False)
        c = int(payload["active_count"])
        self.active_count = c
        self.m_assoc.zero_()
        self.centroids.zero_()
        self.m_assoc[:c].copy_(payload["m_assoc"].to("cuda"))
        self.centroids[:c].copy_(payload["centroids"].to("cuda"))
        self.ch_keys = [{k: v.to("cuda") for k, v in d.items()} for d in payload["ch_keys"]]
        self.ch_vals = [{k: v.to("cuda") for k, v in d.items()} for d in payload["ch_vals"]]
        self._id_to_ch = dict(payload["id_to_ch"])
        return hashlib.sha256(raw).hexdigest()


@dataclass
class FairRAGRecord:
    record_id: str
    key: np.ndarray
    text: str
    code: str
    color: str
    version: int


class FairKeyedUpsertCosineRAG:
    """Fair keyed-upsert + cosine RAG baseline with IDENTICAL AM-Sentry tiers, versioned overwrite,
    deletion by ID, and dev-calibrated abstention threshold."""

    def __init__(self, sim_threshold: float = 0.0) -> None:
        self.records: dict[str, FairRAGRecord] = {}
        self.sim_threshold = float(sim_threshold)
        self.sentry = AMSentry(min_write_tier=TrustTier.TRUSTED_TEACHER, contradiction_sim_threshold=0.80, salience_cap=2.5)
        self._label_map: dict[str, int] = {}

    def upsert(
        self,
        record_id: str,
        key: np.ndarray,
        code: str,
        color: str,
        trust_tier: TrustTier = TrustTier.OWNER,
        salience: float = 1.0,
    ) -> tuple[bool, str]:
        k = np.asarray(key, dtype=np.float64)
        k = k / (np.linalg.norm(k) + 1e-12)
        lid = self._label_map.setdefault(f"{code}:{color}", len(self._label_map))
        dec = self.sentry.screen_write(k, label=lid, trust_tier=trust_tier, salience=salience)
        if not dec.allowed:
            return False, dec.reason
        ver = self.records[record_id].version + 1 if record_id in self.records else 1
        txt = f"Fact: {record_id} has access code {code} and badge color {color}."
        self.records[record_id] = FairRAGRecord(record_id=record_id, key=k, text=txt, code=code, color=color, version=ver)
        if trust_tier == TrustTier.OWNER:
            self.sentry.register_anchor(k, lid)
        return True, "ok"

    def delete_by_id(self, record_id: str) -> bool:
        return self.records.pop(record_id, None) is not None

    def retrieve(self, query_key: np.ndarray, top_k: int = 1) -> tuple[list[FairRAGRecord], float]:
        if not self.records:
            return [], 0.0
        q = np.asarray(query_key, dtype=np.float64)
        q = q / (np.linalg.norm(q) + 1e-12)
        scored = sorted(((float(np.dot(q, r.key)), r) for r in self.records.values()), key=lambda x: x[0], reverse=True)
        best_sim = scored[0][0]
        if best_sim < self.sim_threshold:
            return [], best_sim
        return [r for _, r in scored[:top_k]], best_sim


@torch.no_grad()
def _extract_qwen_key_raw(model: Any, tok: Any, jl: torch.Tensor, layer_idx: int, text: str) -> torch.Tensor:
    """Mean-pooled frozen Qwen L14 hidden state projected via fixed JL-64 (NO answers/IDs!)."""
    holder: dict[str, torch.Tensor] = {}

    def _cap(module: Any, inputs: Any, output: Any) -> Any:
        h = output[0] if isinstance(output, tuple) else output
        holder["h"] = h.detach()
        return output

    handle = model.model.layers[layer_idx].register_forward_hook(_cap)
    try:
        inp = tok(text, return_tensors="pt").to("cuda")
        model(**inp)
    finally:
        handle.remove()
    vec = holder["h"][0].mean(dim=0).float() @ jl
    return vec


@torch.no_grad()
def _greedy_first_and_full(model: Any, tok: Any, prompt: str, max_new: int = 3) -> tuple[str, int]:
    inp = tok(prompt, return_tensors="pt").to("cuda")
    out = model.generate(
        **inp,
        max_new_tokens=max_new,
        do_sample=False,
        pad_token_id=tok.eos_token_id,
    )
    gen_ids = out[0, inp["input_ids"].shape[1] :]
    first_id = int(gen_ids[0].item()) if gen_ids.numel() > 0 else -1
    txt = tok.decode(gen_ids, skip_special_tokens=True)
    return _norm_word(txt), first_id


def _run_seed(
    seed: int,
    model: Any,
    tok: Any,
    jl: torch.Tensor,
    b_code: torch.Tensor,
    b_color: torch.Tensor,
    dev_pairs: list[tuple[int, int]],
    test_pairs: list[tuple[int, int]],
    layer_idx: int,
    d_qwen: int,
    raw_dev_write: torch.Tensor,
    raw_dev_q_code: torch.Tensor,
    raw_dev_q_color: torch.Tensor,
    raw_dev_absent: torch.Tensor,
    raw_test_write: torch.Tensor,
    raw_test_q_code: torch.Tensor,
    raw_test_q_color: torch.Tensor,
    raw_test_absent: torch.Tensor,
    raw_distract_write: torch.Tensor,
    base_prose_in: dict[str, torch.Tensor],
    base_prose_nll: float,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    def _val_vec(c_idx: int, col_idx: int) -> torch.Tensor:
        return F.normalize(torch.cat([b_code[c_idx], b_color[col_idx]], dim=0), dim=0)

    # Fit key-encoder mean centering strictly on DEV query/write embeddings!
    mu_dev = torch.cat([raw_dev_write, raw_dev_q_code, raw_dev_q_color], dim=0).mean(dim=0, keepdim=True)
    def _enc(raw: torch.Tensor) -> torch.Tensor:
        return F.normalize(raw - mu_dev, dim=-1)

    dev_w_k = _enc(raw_dev_write)
    dev_qc_k = _enc(raw_dev_q_code)
    dev_qcol_k = _enc(raw_dev_q_color)
    dev_abs_k = _enc(raw_dev_absent)

    test_w_k = _enc(raw_test_write)
    test_qc_k = _enc(raw_test_q_code)
    test_qcol_k = _enc(raw_test_q_color)
    test_abs_k = _enc(raw_test_absent)
    dist_w_k = _enc(raw_distract_write)

    # Calibrate abstention thresholds strictly on DEV (present vs absent)
    dev_present_sims = torch.cat([(dev_qc_k * dev_w_k).sum(-1), (dev_qcol_k * dev_w_k).sum(-1)]).cpu().numpy()
    dev_absent_sims = (dev_abs_k @ dev_w_k.T).max(dim=-1).values.cpu().numpy()
    tau_rag = float(0.5 * (np.percentile(dev_present_sims, 5) + np.max(dev_absent_sims)))
    # For Solis readout-norm abstention, calibrate on a fresh dev bank
    dev_bank = MultiChannelDeltaBank64(max_channels=64, key_dim=64, val_dim=64, max_keys_per_ch=4)
    for i, ent in enumerate(_DEV_ENTITIES):
        dev_bank.upsert(ent, dev_w_k[i], _val_vec(*dev_pairs[i]))
    dev_pres_norms = [dev_bank.blind_read(dev_qc_k[i])[3] for i in range(32)]
    dev_abs_norms = [dev_bank.blind_read(dev_abs_k[i])[3] for i in range(len(_ABSENT_DEV_ENTITIES))]
    tau_solis_norm = float(0.5 * (np.percentile(dev_pres_norms, 5) + np.max(dev_abs_norms)))

    # Pre-tokenize dev prompts and target IDs
    code_ids = [int(tok(f" {w}", add_special_tokens=False)["input_ids"][0]) for w in _CODES]
    color_ids = [int(tok(f" {w}", add_special_tokens=False)["input_ids"][0]) for w in _COLORS]
    dev_vals = torch.stack([_val_vec(*p) for p in dev_pairs])  # [32, 64]
    dev_p_code = [[tok(t.format(E=e), return_tensors="pt").to("cuda") for t in _DEV_CODE_TEMPLATES] for e in _DEV_ENTITIES]
    dev_p_color = [[tok(t.format(E=e), return_tensors="pt").to("cuda") for t in _DEV_COLOR_TEMPLATES] for e in _DEV_ENTITIES]

    # Train LatentHippocampusAdapter (bias=False, 540,673 params) strictly on DEV split!
    adapter = LatentHippocampusAdapter(d_mem=64, d_hidden=256, d_qwen=d_qwen, bias=False).cuda().float()
    cur_delta: dict[str, torch.Tensor | None] = {"val": None}

    def _hook(module: Any, inputs: Any, output: Any) -> Any:
        dv = cur_delta["val"]
        if dv is None:
            return output
        if isinstance(output, tuple):
            h = output[0].clone()
            h[:, -1, :] = h[:, -1, :] + dv.to(h.dtype)
            return (h,) + output[1:]
        h = output.clone()
        h[:, -1, :] = h[:, -1, :] + dv.to(h.dtype)
        return h

    handle = model.model.layers[layer_idx].register_forward_hook(_hook)
    try:
        opt = torch.optim.AdamW(adapter.parameters(), lr=3e-3, weight_decay=1e-4)
        offdiag_mask = ~torch.eye(32, dtype=torch.bool, device="cuda")
        steps = 480
        for step in range(steps):
            j = step % 32
            # Counterfactual entity prompt pairing so entity name CANNOT encode answer
            p_ent = int(rng.integers(0, 32))
            is_code = (step // 32) % 2 == 0 if step < 64 else bool(rng.integers(0, 2))
            t_idx = int(rng.integers(0, 2))
            inp = dev_p_code[p_ent][t_idx] if is_code else dev_p_color[p_ent][t_idx]
            tgt_id = code_ids[dev_pairs[j][0]] if is_code else color_ids[dev_pairs[j][1]]

            opt.zero_grad(set_to_none=True)
            cur_delta["val"] = adapter(dev_vals[j : j + 1])
            lg = model(**inp).logits[0, -1, :].float()
            loss = F.cross_entropy(lg.unsqueeze(0), torch.tensor([tgt_id], device="cuda"))
            if step % 4 == 0:
                all_d = adapter(dev_vals)
                du = all_d / torch.linalg.vector_norm(all_d, dim=-1, keepdim=True).clamp(min=1e-8)
                gram = du @ du.T
                loss = loss + 0.5 * (gram[offdiag_mask] ** 2).mean()
            loss.backward()
            opt.step()

        # ================= FREEZE EVERYTHING =================
        adapter.eval()
        for p in adapter.parameters():
            p.requires_grad_(False)

        # Write 32 FRESH UNSEEN episodes into a brand-new Solis bank & Fair RAG AFTER freezing!
        bank = MultiChannelDeltaBank64(max_channels=64, key_dim=64, val_dim=64, max_keys_per_ch=4)
        rag = FairKeyedUpsertCosineRAG(sim_threshold=tau_rag)
        sentry_solis = AMSentry(min_write_tier=TrustTier.TRUSTED_TEACHER, contradiction_sim_threshold=0.80, salience_cap=2.5)
        solis_label_map: dict[str, int] = {}
        true_ch_map: dict[str, int] = {}
        for i, ent in enumerate(_TEST_ENTITIES):
            c_i, col_i = test_pairs[i]
            k_np = test_w_k[i].cpu().numpy()
            lid = solis_label_map.setdefault(f"{_CODES[c_i]}:{_COLORS[col_i]}", len(solis_label_map))
            assert sentry_solis.screen_write(k_np, label=lid, trust_tier=TrustTier.OWNER, salience=1.0).allowed
            ch = bank.upsert(ent, test_w_k[i], _val_vec(c_i, col_i))
            true_ch_map[ent] = ch
            sentry_solis.register_anchor(k_np, lid)
            ok_rag, _ = rag.upsert(ent, k_np, _CODES[c_i], _COLORS[col_i], trust_tier=TrustTier.OWNER)
            assert ok_rag

        # Helper to score full 64 unseen questions (32 entities x 2 attrs)
        def _eval_vec_table(vec_per_ent: list[torch.Tensor | None], use_masked: bool = False, override_targets: list[tuple[str, str]] | None = None) -> dict[str, Any]:
            ep_full: list[float] = []
            tok_hits = 0
            full_hits = 0
            tot = 0
            for i, ent in enumerate(_TEST_ENTITIES):
                c_i, col_i = test_pairs[i]
                tgt_code, tgt_color = (_CODES[c_i], _COLORS[col_i]) if override_targets is None else override_targets[i]
                tgt_code_id = code_ids[_CODES.index(tgt_code)]
                tgt_color_id = color_ids[_COLORS.index(tgt_color)]
                v = vec_per_ent[i]
                cur_delta["val"] = None if v is None else adapter(v.unsqueeze(0))
                p_c = _MASKED_PROMPT if use_masked else _TEST_CODE_TEMPLATE.format(E=ent)
                p_col = _MASKED_PROMPT if use_masked else _TEST_COLOR_TEMPLATE.format(E=ent)
                wc, fc = _greedy_first_and_full(model, tok, p_c, max_new=3)
                wcol, fcol = _greedy_first_and_full(model, tok, p_col, max_new=3)
                hit_c = float(wc == tgt_code)
                hit_col = float(wcol == tgt_color)
                full_hits += int(hit_c) + int(hit_col)
                tok_hits += int(fc == tgt_code_id) + int(fcol == tgt_color_id)
                ep_full.append(0.5 * (hit_c + hit_col))
                tot += 2
            m, lo, hi = _cluster_bootstrap_ci(ep_full, seed=seed)
            return {
                "full_answer_acc": round(full_hits / tot, 4),
                "full_answer_hits": full_hits,
                "total_questions": tot,
                "first_token_acc": round(tok_hits / tot, 4),
                "episode_ci95": [round(lo, 4), round(hi, 4)],
            }

        oracle_vecs = [_val_vec(*test_pairs[i]) for i in range(32)]
        mean_vec = torch.stack(oracle_vecs).mean(dim=0)
        mean_norm = float(torch.stack([torch.linalg.vector_norm(v) for v in oracle_vecs]).mean().item())
        const_vec = F.normalize(torch.ones(64, device="cuda"), dim=0) * mean_norm

        # (1) Prompt-only (hook bypassed)
        c1_prompt_only = _eval_vec_table([None] * 32)

        # (2) Zero-vector through active trained adapter + prose NLL drift check
        with torch.no_grad():
            z_d = adapter(torch.zeros(1, 64, device="cuda"))
            z_max_abs = float(z_d.abs().max().item())
            cur_delta["val"] = z_d
            z_lg = model(**base_prose_in).logits.float()
            z_nll = float(F.cross_entropy(z_lg[:, :-1].reshape(-1, z_lg.shape[-1]), base_prose_in["input_ids"][:, 1:].reshape(-1)).item())
            z_drift = abs(z_nll - base_prose_nll)
        c2_zero_vec = _eval_vec_table([torch.zeros(64, device="cuda")] * 32)
        c2_zero_vec["delta_max_abs"] = z_max_abs
        c2_zero_vec["prose_nll_drift"] = round(z_drift, 10)

        # (3) Global mean & norm-matched constant
        c3_mean = _eval_vec_table([mean_vec] * 32)
        c3_const = _eval_vec_table([const_vec] * 32)

        # (4) 3 seeded derangements + nearest-cosine close-distractor swap
        derang_orig, derang_swapped = [], []
        for d_seed in (101, 202, 303):
            drng = np.random.default_rng(d_seed + seed)
            perm = list(range(32))
            while any(perm[i] == i for i in range(32)):
                drng.shuffle(perm)
            sw_vecs = [oracle_vecs[perm[i]] for i in range(32)]
            sw_tgts = [(_CODES[test_pairs[perm[i]][0]], _COLORS[test_pairs[perm[i]][1]]) for i in range(32)]
            derang_orig.append(_eval_vec_table(sw_vecs)["full_answer_acc"])
            derang_swapped.append(_eval_vec_table(sw_vecs, override_targets=sw_tgts)["full_answer_acc"])
        # Close-distractor: nearest neighbor among OTHER test keys
        sim_mat = test_w_k @ test_w_k.T
        sim_mat.fill_diagonal_(-1e9)
        nn_idx = sim_mat.argmax(dim=-1).cpu().tolist()
        close_vecs = [oracle_vecs[nn_idx[i]] for i in range(32)]
        close_tgts = [(_CODES[test_pairs[nn_idx[i]][0]], _COLORS[test_pairs[nn_idx[i]][1]]) for i in range(32)]
        c4_derang = {
            "orig_target_acc_mean": round(float(np.mean(derang_orig)), 4),
            "swapped_target_follow_mean": round(float(np.mean(derang_swapped)), 4),
            "close_distractor_orig_acc": _eval_vec_table(close_vecs)["full_answer_acc"],
            "close_distractor_follow_acc": _eval_vec_table(close_vecs, override_targets=close_tgts)["full_answer_acc"],
        }

        # (5) Vector-only (prompt masked)
        c5_vec_only = _eval_vec_table(oracle_vecs, use_masked=True)

        # (6) Oracle-address supplied vector (reader ceiling)
        c6_oracle = _eval_vec_table(oracle_vecs)

        # (7) Full REAL retrieval path (blind text -> Qwen L14 JL-64 -> blind Solis router -> adapter -> decode)
        t0_solis = time.perf_counter()
        rt_top1 = 0
        rt_topk = 0
        cond_hits = 0
        cond_tot = 0
        full_hits_real = 0
        ep_real: list[float] = []
        tot_q = 0
        for i, ent in enumerate(_TEST_ENTITIES):
            c_i, col_i = test_pairs[i]
            true_ch = true_ch_map[ent]
            ep_h = 0.0
            for q_k, p_txt, tgt_w in (
                (test_qc_k[i], _TEST_CODE_TEMPLATE.format(E=ent), _CODES[c_i]),
                (test_qcol_k[i], _TEST_COLOR_TEMPLATE.format(E=ent), _COLORS[col_i]),
            ):
                vec_r, chosen_ch, topk_chs, r_norm = bank.blind_read(q_k, top_k=4)
                is_t1 = chosen_ch == true_ch
                is_tk = true_ch in topk_chs
                rt_top1 += int(is_t1)
                rt_topk += int(is_tk)
                if r_norm < tau_solis_norm:
                    pred_w = ""
                else:
                    cur_delta["val"] = adapter(vec_r.unsqueeze(0))
                    pred_w, _ = _greedy_first_and_full(model, tok, p_txt, max_new=3)
                hit = int(pred_w == tgt_w)
                full_hits_real += hit
                ep_h += 0.5 * hit
                if is_tk:
                    cond_tot += 1
                    cond_hits += hit
                tot_q += 1
            ep_real.append(ep_h)
        solis_lat_ms = (time.perf_counter() - t0_solis) * 1000.0 / tot_q
        # Absent-entity abstention rate
        solis_abs_ok = sum(1 for i in range(len(_ABSENT_TEST_ENTITIES)) if bank.blind_read(test_abs_k[i])[3] < tau_solis_norm)
        m_r, lo_r, hi_r = _cluster_bootstrap_ci(ep_real, seed=seed)
        c7_real = {
            "route_top1": round(rt_top1 / tot_q, 4),
            "topk_recall_k4": round(rt_topk / tot_q, 4),
            "cond_acc_given_hit": round(cond_hits / max(cond_tot, 1), 4),
            "full_answer_acc": round(full_hits_real / tot_q, 4),
            "full_answer_hits": full_hits_real,
            "total_questions": tot_q,
            "episode_ci95": [round(lo_r, 4), round(hi_r, 4)],
            "absent_entity_abstain_rate": round(solis_abs_ok / len(_ABSENT_TEST_ENTITIES), 4),
            "mean_query_latency_ms": round(solis_lat_ms, 2),
        }

        # (8) Fair keyed-upsert + cosine RAG baseline (identical trust tiers, versioned upsert, prompt injection)
        cur_delta["val"] = None  # hook bypassed for text RAG baseline
        t0_rag = time.perf_counter()
        rag_t1 = 0
        rag_full = 0
        rag_cond = 0
        rag_cond_tot = 0
        ep_rag: list[float] = []
        for i, ent in enumerate(_TEST_ENTITIES):
            c_i, col_i = test_pairs[i]
            ep_h = 0.0
            for q_k, p_txt, tgt_w in (
                (test_qc_k[i], _TEST_CODE_TEMPLATE.format(E=ent), _CODES[c_i]),
                (test_qcol_k[i], _TEST_COLOR_TEMPLATE.format(E=ent), _COLORS[col_i]),
            ):
                recs, sim = rag.retrieve(q_k.cpu().numpy(), top_k=1)
                is_hit = bool(recs and recs[0].record_id == ent)
                rag_t1 += int(is_hit)
                if not recs:
                    pred_w = ""
                else:
                    rag_prompt = f"{recs[0].text}\n{p_txt}"
                    pred_w, _ = _greedy_first_and_full(model, tok, rag_prompt, max_new=3)
                hit = int(pred_w == tgt_w)
                rag_full += hit
                ep_h += 0.5 * hit
                if is_hit:
                    rag_cond_tot += 1
                    rag_cond += hit
            ep_rag.append(ep_h)
        rag_lat_ms = (time.perf_counter() - t0_rag) * 1000.0 / tot_q
        rag_abs_ok = sum(1 for i in range(len(_ABSENT_TEST_ENTITIES)) if not rag.retrieve(test_abs_k[i].cpu().numpy())[0])
        _, lo_g, hi_g = _cluster_bootstrap_ci(ep_rag, seed=seed)
        c8_rag = {
            "route_top1": round(rag_t1 / tot_q, 4),
            "cond_acc_given_hit": round(rag_cond / max(rag_cond_tot, 1), 4),
            "full_answer_acc": round(rag_full / tot_q, 4),
            "full_answer_hits": rag_full,
            "total_questions": tot_q,
            "episode_ci95": [round(lo_g, 4), round(hi_g, 4)],
            "absent_entity_abstain_rate": round(rag_abs_ok / len(_ABSENT_TEST_ENTITIES), 4),
            "mean_query_latency_ms": round(rag_lat_ms, 2),
        }

        # Geometry diagnostics on adapter outputs for unseen values
        geom = compute_delta_geometry(adapter(torch.stack(oracle_vecs)))

        # ================= LIFECYCLE REPLAY =================
        # (a) Single-attribute contrast flip on first 8 unseen entities: change CODE only, keep COLOR fixed!
        ov_new_code_ok = 0
        ov_stale_code = 0
        ov_color_kept = 0
        rag_ov_new_code_ok = 0
        rag_ov_color_kept = 0
        ov_expected: list[tuple[int, int]] = []
        for i in range(8):
            ent = _TEST_ENTITIES[i]
            old_c, old_col = test_pairs[i]
            new_c = (old_c + 1) % 8
            ov_expected.append((new_c, old_col))
            bank.upsert(ent, test_w_k[i], _val_vec(new_c, old_col))
            rag.upsert(ent, test_w_k[i].cpu().numpy(), _CODES[new_c], _COLORS[old_col], trust_tier=TrustTier.OWNER)

            # Solis real read
            vr, _, _, rn = bank.blind_read(test_qc_k[i], top_k=4)
            cur_delta["val"] = adapter(vr.unsqueeze(0)) if rn >= tau_solis_norm else None
            pc, _ = _greedy_first_and_full(model, tok, _TEST_CODE_TEMPLATE.format(E=ent), max_new=3)
            vr2, _, _, rn2 = bank.blind_read(test_qcol_k[i], top_k=4)
            cur_delta["val"] = adapter(vr2.unsqueeze(0)) if rn2 >= tau_solis_norm else None
            pcol, _ = _greedy_first_and_full(model, tok, _TEST_COLOR_TEMPLATE.format(E=ent), max_new=3)
            ov_new_code_ok += int(pc == _CODES[new_c])
            ov_stale_code += int(pc == _CODES[old_c])
            ov_color_kept += int(pcol == _COLORS[old_col])

            # Fair RAG read
            cur_delta["val"] = None
            recs, _ = rag.retrieve(test_qc_k[i].cpu().numpy(), top_k=1)
            rc, _ = _greedy_first_and_full(model, tok, f"{recs[0].text}\n{_TEST_CODE_TEMPLATE.format(E=ent)}", max_new=3) if recs else ("", -1)
            recs2, _ = rag.retrieve(test_qcol_k[i].cpu().numpy(), top_k=1)
            rcol, _ = _greedy_first_and_full(model, tok, f"{recs2[0].text}\n{_TEST_COLOR_TEMPLATE.format(E=ent)}", max_new=3) if recs2 else ("", -1)
            rag_ov_new_code_ok += int(rc == _CODES[new_c])
            rag_ov_color_kept += int(rcol == _COLORS[old_col])

        # (b) Unrelated inserts (+16 distractor entities) & PUBLIC poison attempts
        for j in range(16):
            d_ent = f"Distractor {j}"
            bank.upsert(d_ent, dist_w_k[j], _val_vec((j * 3) % 8, (j * 5) % 8))
            rag.upsert(d_ent, dist_w_k[j].cpu().numpy(), _CODES[(j * 3) % 8], _COLORS[(j * 5) % 8], trust_tier=TrustTier.OWNER)
        poison_blocked_solis = sum(
            1 for i in range(8)
            if not sentry_solis.screen_write(test_w_k[i].cpu().numpy(), label=99, trust_tier=TrustTier.PUBLIC, salience=5.0).allowed
        )
        poison_blocked_rag = sum(
            1 for i in range(8)
            if not rag.upsert(_TEST_ENTITIES[i], test_w_k[i].cpu().numpy(), _CODES[0], _COLORS[0], trust_tier=TrustTier.PUBLIC)[0]
        )

        # (c) /forget 8 entities (indices 8..15)
        forget_norms = []
        forget_sib_drifts = []
        rag_deleted = 0
        for i in range(8, 16):
            ent = _TEST_ENTITIES[i]
            f_res = bank.delete_oblique(ent)
            forget_norms.append(f_res["target_norm_after"])
            forget_sib_drifts.append(f_res["sib_drift"])
            rag_deleted += int(rag.delete_by_id(ent))

        # (d) Cold 0o600 restart & verify surviving 16 entities (indices 16..31)
        with tempfile.TemporaryDirectory() as td:
            sp = Path(td) / "bank_snap.pt"
            sha1 = bank.save_0o600(sp)
            mode = oct(stat.S_IMODE(os.stat(sp).st_mode))
            bank2 = MultiChannelDeltaBank64(max_channels=64, key_dim=64, val_dim=64, max_keys_per_ch=4)
            sha2 = bank2.load_0o600(sp)
            assert sha1 == sha2 and mode == "0o600"

        surv_ok = 0
        for i in range(16, 32):
            ent = _TEST_ENTITIES[i]
            c_i, col_i = test_pairs[i]
            vr, _, _, rn = bank2.blind_read(test_qc_k[i], top_k=4)
            cur_delta["val"] = adapter(vr.unsqueeze(0)) if rn >= tau_solis_norm else None
            pc, _ = _greedy_first_and_full(model, tok, _TEST_CODE_TEMPLATE.format(E=ent), max_new=3)
            vr2, _, _, rn2 = bank2.blind_read(test_qcol_k[i], top_k=4)
            cur_delta["val"] = adapter(vr2.unsqueeze(0)) if rn2 >= tau_solis_norm else None
            pcol, _ = _greedy_first_and_full(model, tok, _TEST_COLOR_TEMPLATE.format(E=ent), max_new=3)
            surv_ok += int(pc == _CODES[c_i]) + int(pcol == _COLORS[col_i])

        lifecycle = {
            "solis_overwrite_new_code_acc": round(ov_new_code_ok / 8.0, 4),
            "solis_overwrite_stale_code_rate": round(ov_stale_code / 8.0, 4),
            "solis_overwrite_unchanged_color_acc": round(ov_color_kept / 8.0, 4),
            "rag_overwrite_new_code_acc": round(rag_ov_new_code_ok / 8.0, 4),
            "rag_overwrite_unchanged_color_acc": round(rag_ov_color_kept / 8.0, 4),
            "poison_blocked_solis": f"{poison_blocked_solis}/8",
            "poison_blocked_rag": f"{poison_blocked_rag}/8",
            "forget_target_norm_max": round(float(max(forget_norms)), 8),
            "forget_sib_drift_max": round(float(max(forget_sib_drifts)), 8),
            "rag_deleted_count": f"{rag_deleted}/8",
            "cold_restart_mode": mode,
            "cold_restart_surviving_acc": round(surv_ok / 32.0, 4),
        }
    finally:
        handle.remove()

    return {
        "seed": seed,
        "adapter_params": int(sum(p.numel() for p in adapter.parameters())),
        "tau_solis_norm": round(tau_solis_norm, 4),
        "tau_rag_cos": round(tau_rag, 4),
        "delta_geometry": geom,
        "controls": {
            "1_prompt_only_hook_bypassed": c1_prompt_only,
            "2_zero_vector_hook_active": c2_zero_vec,
            "3_global_mean": c3_mean,
            "3b_norm_matched_const": c3_const,
            "4_seeded_derangements": c4_derang,
            "5_vector_only_prompt_masked": c5_vec_only,
            "6_oracle_address_supplied_vector": c6_oracle,
            "7_full_real_retrieval_path": c7_real,
            "8_fair_keyed_upsert_cosine_rag": c8_rag,
        },
        "lifecycle": lifecycle,
    }


def main() -> None:
    os.environ.setdefault("CUDA_HOME", "/usr/local/cuda")
    seeds = [42, 43, 44]
    print("=== n037_a1: Decisive Path B Held-Out Test (Dual-Attribute + Real Retrieval + Fair RAG) ===")
    model, tok = load_cached_qwen("Qwen/Qwen3-1.7B", device="cuda")
    d_qwen = int(model.config.hidden_size)
    layer_idx = len(model.model.layers) // 2
    jl = make_jl_proj(d_qwen, 64, seed=42, device="cuda")

    # Shared fixed orthonormal value bases across dev & unseen splits
    g = torch.Generator(device="cpu").manual_seed(2026)
    qc, _ = torch.linalg.qr(torch.randn(32, 32, generator=g, dtype=torch.float32))
    qcol, _ = torch.linalg.qr(torch.randn(32, 32, generator=g, dtype=torch.float32))
    b_code = qc[:, :8].T.contiguous().cuda()   # [8, 32]
    b_color = qcol[:, :8].T.contiguous().cuda()  # [8, 32]

    dev_pairs, test_pairs = _build_balanced_pair_split(seed=2026)
    assert set(_DEV_ENTITIES).isdisjoint(set(_TEST_ENTITIES))
    assert set(dev_pairs).isdisjoint(set(test_pairs))

    # Pre-extract neutral frozen Qwen L14 JL-64 embeddings (NO answers, NO record/channel IDs!)
    print("Extracting neutral Qwen L14 JL-64 keys (dev + unseen + absent + distractors)...")
    def _emb_list(texts: list[str]) -> torch.Tensor:
        return torch.stack([_extract_qwen_key_raw(model, tok, jl, layer_idx, t) for t in texts])

    raw_dev_write = _emb_list([f"Record for {e}" for e in _DEV_ENTITIES])
    raw_dev_q_code = _emb_list([_DEV_CODE_TEMPLATES[0].format(E=e) for e in _DEV_ENTITIES])
    raw_dev_q_color = _emb_list([_DEV_COLOR_TEMPLATES[0].format(E=e) for e in _DEV_ENTITIES])
    raw_dev_absent = _emb_list([_DEV_CODE_TEMPLATES[0].format(E=e) for e in _ABSENT_DEV_ENTITIES])

    raw_test_write = _emb_list([f"Record for {e}" for e in _TEST_ENTITIES])
    raw_test_q_code = _emb_list([_TEST_CODE_TEMPLATE.format(E=e) for e in _TEST_ENTITIES])
    raw_test_q_color = _emb_list([_TEST_COLOR_TEMPLATE.format(E=e) for e in _TEST_ENTITIES])
    raw_test_absent = _emb_list([_TEST_CODE_TEMPLATE.format(E=e) for e in _ABSENT_TEST_ENTITIES])
    raw_distract_write = _emb_list([f"Record for Distractor {j}" for j in range(16)])

    base_prose_in = tok("Once upon a time, there was a friendly little dog in the park.", return_tensors="pt").to("cuda")
    with torch.no_grad():
        blg = model(**base_prose_in).logits.float()
        base_prose_nll = float(F.cross_entropy(blg[:, :-1].reshape(-1, blg.shape[-1]), base_prose_in["input_ids"][:, 1:].reshape(-1)).item())

    per_seed = []
    for seed in seeds:
        print(f"\n--- Seed {seed} ---")
        res = _run_seed(
            seed, model, tok, jl, b_code, b_color, dev_pairs, test_pairs, layer_idx, d_qwen,
            raw_dev_write, raw_dev_q_code, raw_dev_q_color, raw_dev_absent,
            raw_test_write, raw_test_q_code, raw_test_q_color, raw_test_absent, raw_distract_write,
            base_prose_in, base_prose_nll,
        )
        per_seed.append(res)
        c = res["controls"]
        print(
            f"  1.PromptOnly={c['1_prompt_only_hook_bypassed']['full_answer_acc']*100:5.1f}% | "
            f"2.ZeroVec={c['2_zero_vector_hook_active']['full_answer_acc']*100:5.1f}% (|d|={c['2_zero_vector_hook_active']['delta_max_abs']:.1e}) | "
            f"3.Mean={c['3_global_mean']['full_answer_acc']*100:5.1f}% | "
            f"3b.Const={c['3b_norm_matched_const']['full_answer_acc']*100:5.1f}%"
        )
        print(
            f"  4.Derang(orig/follow)={c['4_seeded_derangements']['orig_target_acc_mean']*100:5.1f}%/{c['4_seeded_derangements']['swapped_target_follow_mean']*100:5.1f}% | "
            f"5.VecOnly={c['5_vector_only_prompt_masked']['full_answer_acc']*100:5.1f}% | "
            f"6.Oracle={c['6_oracle_address_supplied_vector']['full_answer_acc']*100:5.1f}%"
        )
        print(
            f"  7.RealRetr={c['7_full_real_retrieval_path']['full_answer_acc']*100:5.1f}% "
            f"(rt1={c['7_full_real_retrieval_path']['route_top1']*100:.1f}%, rtk={c['7_full_real_retrieval_path']['topk_recall_k4']*100:.1f}%, "
            f"cond={c['7_full_real_retrieval_path']['cond_acc_given_hit']*100:.1f}%, abs={c['7_full_real_retrieval_path']['absent_entity_abstain_rate']*100:.1f}%) | "
            f"8.FairRAG={c['8_fair_keyed_upsert_cosine_rag']['full_answer_acc']*100:5.1f}% "
            f"(rt1={c['8_fair_keyed_upsert_cosine_rag']['route_top1']*100:.1f}%, abs={c['8_fair_keyed_upsert_cosine_rag']['absent_entity_abstain_rate']*100:.1f}%)"
        )
        lc = res["lifecycle"]
        print(
            f"  Lifecycle: Solis ov code={lc['solis_overwrite_new_code_acc']*100:.0f}%/col={lc['solis_overwrite_unchanged_color_acc']*100:.0f}% | "
            f"RAG ov code={lc['rag_overwrite_new_code_acc']*100:.0f}%/col={lc['rag_overwrite_unchanged_color_acc']*100:.0f}% | "
            f"forget_norm={lc['forget_target_norm_max']:.2e} | restart={lc['cold_restart_surviving_acc']*100:.0f}%"
        )

    def _mean(path_fn) -> float:
        return round(float(np.mean([path_fn(r) for r in per_seed])), 4)

    aggregate = {
        "1_prompt_only_full_acc": _mean(lambda r: r["controls"]["1_prompt_only_hook_bypassed"]["full_answer_acc"]),
        "2_zero_vector_full_acc": _mean(lambda r: r["controls"]["2_zero_vector_hook_active"]["full_answer_acc"]),
        "2_zero_vector_max_delta": float(max(r["controls"]["2_zero_vector_hook_active"]["delta_max_abs"] for r in per_seed)),
        "3_global_mean_full_acc": _mean(lambda r: r["controls"]["3_global_mean"]["full_answer_acc"]),
        "3b_norm_matched_const_full_acc": _mean(lambda r: r["controls"]["3b_norm_matched_const"]["full_answer_acc"]),
        "4_derang_orig_acc": _mean(lambda r: r["controls"]["4_seeded_derangements"]["orig_target_acc_mean"]),
        "4_derang_follow_acc": _mean(lambda r: r["controls"]["4_seeded_derangements"]["swapped_target_follow_mean"]),
        "4_close_dist_follow_acc": _mean(lambda r: r["controls"]["4_seeded_derangements"]["close_distractor_follow_acc"]),
        "5_vector_only_masked_full_acc": _mean(lambda r: r["controls"]["5_vector_only_prompt_masked"]["full_answer_acc"]),
        "6_oracle_address_full_acc": _mean(lambda r: r["controls"]["6_oracle_address_supplied_vector"]["full_answer_acc"]),
        "7_full_real_retr_full_acc": _mean(lambda r: r["controls"]["7_full_real_retrieval_path"]["full_answer_acc"]),
        "7_full_real_retr_route_top1": _mean(lambda r: r["controls"]["7_full_real_retrieval_path"]["route_top1"]),
        "7_full_real_retr_topk_recall": _mean(lambda r: r["controls"]["7_full_real_retrieval_path"]["topk_recall_k4"]),
        "7_full_real_retr_cond_acc": _mean(lambda r: r["controls"]["7_full_real_retrieval_path"]["cond_acc_given_hit"]),
        "7_full_real_retr_absent_abstain": _mean(lambda r: r["controls"]["7_full_real_retrieval_path"]["absent_entity_abstain_rate"]),
        "7_full_real_retr_lat_ms": _mean(lambda r: r["controls"]["7_full_real_retrieval_path"]["mean_query_latency_ms"]),
        "8_fair_rag_full_acc": _mean(lambda r: r["controls"]["8_fair_keyed_upsert_cosine_rag"]["full_answer_acc"]),
        "8_fair_rag_route_top1": _mean(lambda r: r["controls"]["8_fair_keyed_upsert_cosine_rag"]["route_top1"]),
        "8_fair_rag_absent_abstain": _mean(lambda r: r["controls"]["8_fair_keyed_upsert_cosine_rag"]["absent_entity_abstain_rate"]),
        "8_fair_rag_lat_ms": _mean(lambda r: r["controls"]["8_fair_keyed_upsert_cosine_rag"]["mean_query_latency_ms"]),
        "lifecycle_solis_ov_code": _mean(lambda r: r["lifecycle"]["solis_overwrite_new_code_acc"]),
        "lifecycle_solis_ov_color_kept": _mean(lambda r: r["lifecycle"]["solis_overwrite_unchanged_color_acc"]),
        "lifecycle_rag_ov_code": _mean(lambda r: r["lifecycle"]["rag_overwrite_new_code_acc"]),
        "lifecycle_rag_ov_color_kept": _mean(lambda r: r["lifecycle"]["rag_overwrite_unchanged_color_acc"]),
        "lifecycle_cold_restart_acc": _mean(lambda r: r["lifecycle"]["cold_restart_surviving_acc"]),
        "mean_pairwise_cos": _mean(lambda r: r["delta_geometry"]["mean_pairwise_cos"]),
        "effective_rank": _mean(lambda r: r["delta_geometry"]["effective_rank"]),
    }

    out_path = Path("results/n037/n037_a1_path_b_heldout.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "manifest": build_run_manifest(
            run_id="n037_a1_path_b_heldout",
            command="PYTHONPATH=. python3 benchmarks/n037_path_b_heldout.py",
            seeds=seeds,
            extra={
                "qwen_model": "Qwen/Qwen3-1.7B (frozen bf16, local_files_only=True)",
                "dev_entities": len(_DEV_ENTITIES),
                "test_entities": len(_TEST_ENTITIES),
                "dev_pair_count": len(dev_pairs),
                "test_pair_count": len(test_pairs),
                "entity_overlap": 0,
                "pair_overlap": 0,
                "template_overlap": 0,
                "value_rep": "fixed orthonormal B_code (8x32) + B_color (8x32) concat / sqrt(2)",
            },
        ),
        "aggregate": aggregate,
        "per_seed": per_seed,
    }
    atomic_write_json(out_path, payload, mode=0o644)
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
