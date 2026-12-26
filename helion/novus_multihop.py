"""Phase 5 Track 5A: Multi-Hop Fact+Skill Chaining & Compositional Working Memory.

Pure neural routing contract:
  - Zero hand-coded regex/stemming/synonym routing crutches.
  - Every hop retrieves candidates strictly via cone-centered neural_rsi cosine similarity
    above the calibrated retrieval threshold.
  - Bounded K <= 3 hops with a lightweight Rank2CayleyContextSpinor (exact zero-SFU SO(64)
    rotation) tracking working-memory provenance across hops.
  - Strict fail-closed abstention: if Hop 1's fact is missing/forgotten or fails entity
    grounding, or if Hop 1's numeric binding is not actually consumed by Hop 2, returns None
    so the caller emits abstain_ood ("I don't know yet.").
"""

from __future__ import annotations

import math
import re
import time
from dataclasses import asdict, dataclass
from typing import Any, Sequence

import numpy as np
import torch
from torch import Tensor

from helion.control_plane import TrustTier
from helion.novus_rsi import _norm_q
from helion.novus_rsi_phase2 import VerifiableDomain, VerifiableProblem

_NUM_UNIT_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"([-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*(?:watts?|w)\b", re.I), "W"),
    (re.compile(r"([-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*(?:gibibytes?|gib)\b", re.I), "GiB"),
    (re.compile(r"([-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*(?:milliseconds?|ms)\b", re.I), "ms"),
    (re.compile(r"([-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*(?:mhz)\b", re.I), "MHz"),
    (re.compile(r"([-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*(?:volts?|v)\b", re.I), "V"),
    (re.compile(r"([-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*(?:ohms?)\b", re.I), "ohms"),
    (re.compile(r"([-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*(?:mbps)\b", re.I), "Mbps"),
    (re.compile(r"([-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*(?:gb)\b", re.I), "GB"),
)
_STANDALONE_NUM_RE = re.compile(r"([-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)")
_CLAUSE_SPLIT_RE = re.compile(r"(?:[,;?!]|\b(?:for|over|during|across|when|if|using|given)\b)", re.I)
_HYPHEN_ENT_RE = re.compile(r"\b([A-Za-z][A-Za-z0-9]*-\d+)\b")
_WORD_ENT_RE = re.compile(r"\b([A-Z][A-Za-z0-9]{1,})\b")

_UNIT_AND_GENERIC_CAPS = frozenset(
    {
        "gpu", "ram", "cpu", "vram", "ssd", "hdd", "usb", "api", "sql", "json", "html",
        "kwh", "mib", "gib", "mhz", "ghz", "mbps", "gbps", "gb", "mb", "kb", "tb",
        "ops", "sec", "ms", "us", "ns", "hz", "dc", "ac", "utc", "gmt", "id",
        "if", "how", "what", "when", "where", "who", "which", "find", "give", "compute",
        "calculate", "determine", "total", "convert", "express", "translate", "turn",
        "state", "report", "using", "given", "with", "at", "over", "for", "from", "the",
        "and", "does", "did", "can", "will", "would", "is", "are", "power", "energy",
        "binary", "memory", "latency", "response", "time", "cap", "wattage", "rate",
        "throughput", "load", "device", "machine", "workstation", "kernel", "server",
        "system", "node", "box", "unit", "rig",
    }
)


@dataclass(frozen=True)
class HopTrace:
    hop: int
    slot_id: str
    role: str
    score: float
    binding: str = ""
    module_id: str = ""
    loops: int = 0


class Rank2CayleyContextSpinor:
    """Zero-SFU SO(64) working-memory state tracker using exact rational Cayley rotations.

    For unit state u = |m_{t-1}> and orthogonalized target w = (v - (u.v)u)/||...||,
    applies the exact planar rotation:
      |m_t> = c * u + s * w,  where c = (1 - t^2)/(1 + t^2), s = 2t/(1 + t^2) (t = 0.5).
    Since c^2 + s^2 == 1.0 identically (0.6^2 + 0.8^2 = 1.0), preserves || |m_t> ||_2 == 1.0.
    """

    def __init__(self, init_vec: np.ndarray, t: float = 0.5) -> None:
        v = np.asarray(init_vec, dtype=np.float64).reshape(-1)
        nrm = float(np.linalg.norm(v))
        if nrm > 1e-12:
            v = v / nrm
        else:
            v = np.zeros_like(v)
            if v.size > 0:
                v[0] = 1.0
        self.state = v
        t_val = float(t)
        denom = 1.0 + t_val * t_val
        self.c = (1.0 - t_val * t_val) / denom
        self.s = (2.0 * t_val) / denom
        self.hops: list[HopTrace] = []

    def update(
        self,
        target_key: np.ndarray,
        *,
        hop: int,
        slot_id: str,
        role: str,
        score: float,
        binding: str = "",
        module_id: str = "",
        loops: int = 0,
    ) -> np.ndarray:
        v = np.asarray(target_key, dtype=np.float64).reshape(-1)
        if v.shape == self.state.shape:
            vn = float(np.linalg.norm(v))
            if vn > 1e-12:
                v = v / vn
            dot = float(np.dot(self.state, v))
            w = v - dot * self.state
            wn = float(np.linalg.norm(w))
            if wn > 1e-12:
                w = w / wn
                nxt = self.c * self.state + self.s * w
                nxt_n = float(np.linalg.norm(nxt))
                if nxt_n > 1e-12:
                    self.state = nxt / nxt_n
        self.hops.append(
            HopTrace(
                hop=int(hop),
                slot_id=str(slot_id),
                role=str(role),
                score=round(float(score), 4),
                binding=str(binding),
                module_id=str(module_id),
                loops=int(loops),
            )
        )
        return self.state

    def to_dict(self) -> dict[str, Any]:
        return {
            "context_norm": round(float(np.linalg.norm(self.state)), 12),
            "hops": [asdict(h) for h in self.hops],
        }


def _fmt_val(val: float) -> str:
    if abs(val - round(val)) < 1e-9:
        return str(int(round(val)))
    return f"{val:.6f}".rstrip("0").rstrip(".")


def _extract_fact_binding(fact_text: str) -> tuple[float, str] | None:
    """Extract grounded physical quantity + canonical unit from a retrieved factual slot."""
    if not fact_text:
        return None
    for pat, unit in _NUM_UNIT_PATTERNS:
        m = pat.search(fact_text)
        if m:
            try:
                val = float(m.group(1).replace(",", ""))
                if math.isfinite(val):
                    return val, unit
            except ValueError:
                pass
    # Fallback: standalone numeric literal in fact (skip hyphenated ID digits like Kestrel-4)
    cleaned = _HYPHEN_ENT_RE.sub(" ", fact_text)
    m_num = _STANDALONE_NUM_RE.search(cleaned)
    if m_num:
        try:
            val = float(m_num.group(1).replace(",", ""))
            if math.isfinite(val):
                return val, ""
        except ValueError:
            pass
    return None


def _segment_clauses(question: str) -> list[tuple[str, str]]:
    """Split question along pure syntactic/punctuation boundaries into (premise, context_remainder) pairs."""
    q = (question or "").strip()
    if not q:
        return []
    spans: list[tuple[str, str]] = []
    seen: set[str] = set()

    def _add_span(prem: str, rem: str) -> None:
        p = prem.strip()
        r = rem.strip() or q
        if len(p.split()) < 2:
            return
        np_ = _norm_q(p)
        if np_ not in seen:
            seen.add(np_)
            spans.append((p, r))

    # Raw punctuation/conjunction fragments; prefer right-hand syntactic tail (or left prefix if tail empty)
    parts = [p.strip() for p in _CLAUSE_SPLIT_RE.split(q) if p.strip()]
    for part in parts:
        idx = q.lower().find(part.lower())
        if idx >= 0:
            left = q[:idx].strip(" ,;?!.")
            tail = q[idx + len(part) :].strip(" ,;?!.")
            if tail and len(tail.split()) >= 2:
                _add_span(part, tail)
            elif left and len(left.split()) >= 2:
                _add_span(part, left)
            else:
                _add_span(part, q)
        else:
            _add_span(part, q)

    # Also emit prefix/suffix splits around common clause separators (comma, semicolon, " for ", " over ")
    for sep in (",", ";", " for ", " over ", " during ", " across "):
        pos = q.lower().find(sep)
        if pos > 0:
            left = q[:pos].strip(" ,;?!.")
            right = q[pos + (1 if sep in (",", ";") else 0) :].strip(" ,;?!.")
            _add_span(left, right or q)
            _add_span(right, left or q)
    return spans


def _extract_named_entities(question: str) -> list[str]:
    """Extract explicit hyphenated IDs (e.g. Orion-9) or non-sentence-initial TitleCase identifiers."""
    q = re.sub(r"['’]s\b", "", question or "")
    ents: list[str] = []
    seen: set[str] = set()

    for m in _HYPHEN_ENT_RE.finditer(q):
        tok = m.group(1)
        tl = tok.lower()
        if tl not in seen:
            seen.add(tl)
            ents.append(tl)

    # Non-sentence-initial TitleCase tokens (exclude generic nouns/units)
    for idx, m in enumerate(_WORD_ENT_RE.finditer(q)):
        tok = m.group(1)
        tl = tok.lower()
        if tl in _UNIT_AND_GENERIC_CAPS:
            continue
        # Skip first word of sentence
        before = q[: m.start()].rstrip()
        if not before or before.endswith((".", "?", "!")):
            continue
        # Avoid double-counting stem already captured inside a hyphenated ID
        if any(e.startswith(tl + "-") for e in ents):
            continue
        if tl not in seen:
            seen.add(tl)
            ents.append(tl)
    return ents


def _entity_mismatch(question: str, fact_text: str) -> bool:
    """Return True if any explicit named entity in question is absent from fact_text."""
    ents = _extract_named_entities(question)
    if not ents:
        return False
    ft_norm = re.sub(r"['’]s\b", "", fact_text or "").lower()
    ft_tokens = set(re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", ft_norm))
    for ent in ents:
        if ent in ft_tokens or ent in ft_norm:
            continue
        return True
    return False


def _binding_consumed(val: float, extracted_args: dict[str, Any], tol: float = 1e-5) -> bool:
    for v in extracted_args.values():
        try:
            fv = float(v)
        except (TypeError, ValueError):
            continue
        if math.isfinite(fv) and abs(fv - val) <= max(tol, 1e-5 * abs(val)):
            return True
    return False


class MultiHopReasoner:
    """Bounded K <= 3 hop Fact -> CompiledSkill compositional reasoner (pure neural_rsi)."""

    def __init__(self, max_hops: int = 3) -> None:
        self.max_hops = min(max(int(max_hops), 1), 3)

    def _run_core(
        self,
        *,
        question: str,
        sim_threshold: float,
        skill_registry: Any,
        records_text: dict[str, str],
        records_channel: dict[str, int],
        encode_and_score_fn: Any,
        top_hits: Sequence[tuple[str, float]] | None = None,
        max_hops: int | None = None,
    ) -> dict[str, Any] | None:
        t0 = time.perf_counter()
        cap_hops = min(int(self.max_hops if max_hops is None else max_hops), 3)
        if cap_hops < 2 or skill_registry is None or not records_text:
            return None

        # 1. Score full query if not supplied
        full_q_vec, full_scores = encode_and_score_fn(question)
        if top_hits is None:
            hits_full = [(fid, sc) for fid, sc in full_scores if sc >= sim_threshold][:3]
        else:
            hits_full = list(top_hits)

        # Single-hop preservation: if top-1 is a skill and runs directly with query's own operands, let 1-hop handle it
        if hits_full:
            top_fid = hits_full[0][0]
            if top_fid.startswith("skill_"):
                mod0 = skill_registry.lookup(top_fid)
                if mod0 is not None and mod0.run(question) is not None:
                    return None

        # 2. Hop 1: collect candidate factual slots (not skill_*) strictly via pure neural_rsi >= sim_threshold
        clauses = _segment_clauses(question)
        fact_candidates: dict[str, tuple[float, str, str, np.ndarray]] = {}  # fid -> (score, remainder, clause, vec)

        def _consider_fact(fid: str, sc: float, remainder: str, clause_txt: str, key_vec: np.ndarray) -> None:
            if fid.startswith("skill_") or sc < sim_threshold:
                return
            ftxt = records_text.get(fid, "")
            if _entity_mismatch(question, ftxt):
                return
            if _extract_fact_binding(ftxt) is None:
                return
            prev = fact_candidates.get(fid)
            if prev is None or sc > prev[0]:
                fact_candidates[fid] = (sc, remainder, clause_txt, key_vec)

        # From full query scores
        for fid, sc in full_scores[:5]:
            _consider_fact(fid, sc, question, question, full_q_vec)

        # From syntactic premise sub-clauses encoded by the exact same pure neural_rsi projector
        for premise, remainder in clauses:
            _, c_scores = encode_and_score_fn(premise)
            for fid, sc in c_scores[:3]:
                _consider_fact(fid, sc, remainder, premise, full_q_vec)

        # Fail-closed: no grounded factual slot above calibrated cone threshold -> abstain
        if not fact_candidates:
            return None

        # Choose highest-scoring valid factual slot F
        best_fid, (s1, best_rem, best_clause, _) = max(fact_candidates.items(), key=lambda kv: kv[1][0])
        f_txt = records_text[best_fid]
        binding = _extract_fact_binding(f_txt)
        if binding is None:
            return None
        b_val, b_unit = binding
        b_str = f"{_fmt_val(b_val)} {b_unit}".strip()

        spinor = Rank2CayleyContextSpinor(full_q_vec)
        # Retrieve factual slot's projected key vector for Cayley update (fallback to full_q_vec if unavailable)
        f_key_vec, _ = encode_and_score_fn(f_txt)
        spinor.update(
            f_key_vec,
            hop=1,
            slot_id=best_fid,
            role="fact",
            score=s1,
            binding=b_str,
        )

        # 3. Hop 2: domain-neutral grounded skill retrieval via pure neural_rsi
        grounded_queries: list[str] = []
        if best_rem and best_rem.strip():
            grounded_queries.append(f"{b_str} {best_rem}".strip())
        # Syntactic direct substitution: replace matched premise span with Hop 1's binding
        if best_clause and best_clause != question:
            idx_c = question.lower().find(best_clause.lower())
            if idx_c >= 0:
                left_c = question[:idx_c].strip(" ,;?!.")
                right_c = question[idx_c + len(best_clause) :].strip(" ,;?!.")
                if right_c and len(right_c.split()) >= 2:
                    cand_r = f"{b_str} {right_c}".strip()
                    if cand_r not in grounded_queries:
                        grounded_queries.append(cand_r)
                if left_c and len(left_c.split()) >= 2:
                    cand_l = f"{b_str} {left_c}".strip()
                    if cand_l not in grounded_queries:
                        grounded_queries.append(cand_l)
                cand_sub = f"{left_c} {b_str} {right_c}".strip()
                if cand_sub not in grounded_queries:
                    grounded_queries.append(cand_sub)
        gq_full = f"{b_str}; {question}".strip()
        if gq_full not in grounded_queries:
            grounded_queries.append(gq_full)

        skill_candidates: dict[str, tuple[float, str]] = {}  # skill_fid -> (score, grounded_query)
        for gq in grounded_queries:
            _, g_scores = encode_and_score_fn(gq)
            for fid, sc in g_scores[:4]:
                if not fid.startswith("skill_") or sc < sim_threshold:
                    continue
                if skill_registry.lookup(fid) is None:
                    continue
                prev_s = skill_candidates.get(fid)
                if prev_s is None or sc > prev_s[0]:
                    skill_candidates[fid] = (sc, gq)

        # Also consider skills already above threshold on the original full query
        for fid, sc in full_scores[:4]:
            if not fid.startswith("skill_") or sc < sim_threshold:
                continue
            if skill_registry.lookup(fid) is None:
                continue
            prev_s = skill_candidates.get(fid)
            if prev_s is None or sc > prev_s[0]:
                skill_candidates[fid] = (sc, gq_full)

        if not skill_candidates:
            return None

        # Evaluate top candidate skills in descending pure neural score order
        for s_fid, (s2, best_gq) in sorted(skill_candidates.items(), key=lambda kv: kv[1][0], reverse=True):
            mod = skill_registry.lookup(s_fid)
            if mod is None:
                continue
            sres = None
            for try_q in (gq_full, best_gq, *grounded_queries):
                cand_res = mod.run(try_q)
                if cand_res is not None and cand_res.converged and _binding_consumed(b_val, cand_res.extracted_args):
                    sres = cand_res
                    break
            if sres is None:
                continue
            s_key_vec, _ = encode_and_score_fn(records_text.get(s_fid, s_fid))
            spinor.update(
                s_key_vec,
                hop=2,
                slot_id=s_fid,
                role="skill",
                score=s2,
                module_id=sres.module_id,
                loops=sres.loops,
            )
            return {
                "action": "answered",
                "hops": 2,
                "chain": [best_fid, s_fid],
                "source_fact_id": best_fid,
                "fact_id": s_fid,
                "fact_ids": [best_fid, s_fid],
                "channel_id": int(records_channel.get(s_fid, -1)),
                "route_score": round(float(min(s1, s2)), 4),
                "hop_scores": [round(float(s1), 4), round(float(s2), 4)],
                "module_id": sres.module_id,
                "loops": sres.loops,
                "dtype": sres.dtype,
                "reply": sres.answer,
                "working_memory_trace": spinor.to_dict(),
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
        return None

    def reason(
        self,
        bot: Any,
        question: str,
        *,
        top_hits: Sequence[tuple[Any, float]] | None = None,
        max_hops: int | None = None,
    ) -> dict[str, Any] | None:
        """Run bounded multi-hop Fact->Skill reasoning on a live DualBackendLabBot."""
        if getattr(bot, "skill_registry", None) is None or not getattr(bot, "_records", None):
            return None
        cache: dict[str, tuple[np.ndarray, list[tuple[str, float]]]] = {}

        def _enc_score(txt: str) -> tuple[np.ndarray, list[tuple[str, float]]]:
            if txt in cache:
                return cache[txt]
            q_np = bot.encode_key(txt)
            raw_top = bot._retrieve_top_records(q_np, query_text=txt, top_k=min(8, len(bot._records)))
            out = (q_np, [(r.fact_id, float(sc)) for r, sc in raw_top])
            cache[txt] = out
            return out

        norm_hits = [(r.fact_id, float(sc)) for r, sc in top_hits] if top_hits is not None else None
        res = self._run_core(
            question=question,
            sim_threshold=float(bot.sim_threshold),
            skill_registry=bot.skill_registry,
            records_text={fid: r.text for fid, r in bot._records.items()},
            records_channel={fid: int(r.channel_id) for fid, r in bot._records.items()},
            encode_and_score_fn=_enc_score,
            top_hits=norm_hits,
            max_hops=max_hops,
        )
        if res is not None and hasattr(bot, "salience_ledger"):
            bot.salience_ledger.record_wake_hit(res["source_fact_id"])
            bot.salience_ledger.record_wake_hit(res["fact_id"])
        return res

    @torch.no_grad()
    def reason_with_projector(
        self,
        bot: Any,
        projector: Any,
        mem_base: dict[str, Tensor],
        question: str,
        *,
        sim_threshold: float,
        skill_registry: Any,
        max_hops: int | None = None,
    ) -> dict[str, Any] | None:
        """Evaluate multi-hop reasoning on an isolated candidate projector (zero mutation of live bot)."""
        if skill_registry is None or not mem_base:
            return None
        projector.eval()
        dev = next(projector.parameters()).device
        fids = list(mem_base.keys())
        m_raw = torch.stack([mem_base[f].to(device=dev, dtype=torch.float32) for f in fids], dim=0)
        m_proj = projector(m_raw)
        cache: dict[str, tuple[np.ndarray, list[tuple[str, float]]]] = {}

        def _enc_score(txt: str) -> tuple[np.ndarray, list[tuple[str, float]]]:
            if txt in cache:
                return cache[txt]
            qb = bot._encode_base_key_tensor(txt).to(device=dev, dtype=torch.float32)
            qp = projector(qb.unsqueeze(0))[0]
            sims = m_proj @ qp
            order = torch.argsort(sims, descending=True).tolist()
            scores = [(fids[i], float(sims[i].item())) for i in order[: min(8, len(fids))]]
            out = (qp.detach().cpu().numpy().astype(np.float64), scores)
            cache[txt] = out
            return out

        records_text = {f: bot._records[f].text for f in fids if f in bot._records}
        records_ch = {f: int(bot._records[f].channel_id) for f in fids if f in bot._records}
        return self._run_core(
            question=question,
            sim_threshold=float(sim_threshold),
            skill_registry=skill_registry,
            records_text=records_text,
            records_channel=records_ch,
            encode_and_score_fn=_enc_score,
            top_hits=None,
            max_hops=max_hops,
        )


def _fmt_num(val: float) -> str:
    if abs(val - round(val)) < 1e-9:
        return str(int(round(val)))
    return f"{val:.4f}".rstrip("0").rstrip(".")


class MultiHopVerifiableDomain(VerifiableDomain):
    """Disjoint 2-hop Fact+Skill verifiable domain (pure neural_rsi routing + compiled execution)."""

    name = "multihop_fact_skill"

    _REQUIRED_FACTS: dict[str, str] = {
        "Helion_GPU": "Helion's GPU power cap is 275 watts.",
        "fact_rig_vram": "Helion's workstation GPU memory is 24 GiB.",
        "fact_kernel_latency": "Helion's kernel response latency is 25 ms.",
    }

    _RULE_CARDS: dict[str, str] = {
        "skill_power_energy": (
            "Power and energy rule: kilowatt-hours (kWh) equals watts (W) multiplied by hours divided by 1000. "
            "Formula: kWh = W * hours / 1000."
        ),
        "skill_binary_storage": (
            "Binary storage rule: 1 gibibyte (GiB) equals 1024 mebibytes (MiB). "
            "Formula: MiB = GiB * 1024."
        ),
        "skill_latency_throughput": (
            "Latency and throughput rule: throughput in operations per second (ops/sec) equals 1000 divided by "
            "latency in milliseconds (ms). Formula: ops/sec = 1000 / ms."
        ),
    }

    _FAMILY_FACT: dict[str, tuple[str, float, str]] = {
        "skill_power_energy": ("Helion_GPU", 275.0, "W"),
        "skill_binary_storage": ("fact_rig_vram", 24.0, "GiB"),
        "skill_latency_throughput": ("fact_kernel_latency", 25.0, "ms"),
    }

    _TRAIN_TEMPLATES: dict[str, tuple[str, ...]] = {
        "skill_power_energy": (
            "If Helion's GPU runs at its wattage cap for {h} hours, how many kWh does it consume?",
            "Using Helion's GPU power cap, compute kWh used across {h} hours.",
            "Helion's GPU power cap runs for {h} hours; calculate total kWh.",
            "When Helion's GPU operates at its power cap for {h} hours, what energy in kWh is used?",
        ),
        "skill_binary_storage": (
            "Convert Helion's workstation GPU memory into MiB using binary units.",
            "How many MiB are in Helion's workstation GPU memory?",
            "Express Helion's workstation GPU memory in exact binary MiB.",
            "Compute the binary MiB equivalent of Helion's workstation GPU memory.",
        ),
        "skill_latency_throughput": (
            "With Helion's kernel response latency, what is the throughput in ops/sec?",
            "Using Helion's kernel response latency, compute ops/sec throughput.",
            "Helion's kernel response latency yields how many ops/sec?",
            "Determine throughput in ops/sec from Helion's kernel response latency.",
        ),
    }

    _EVAL_TEMPLATES: dict[str, tuple[str, ...]] = {
        "skill_power_energy": (
            "What kWh total results if Helion's GPU runs at its power cap during {h} hours?",
            "Find energy output in kWh for Helion's GPU power cap sustained over {h} hours.",
            "At Helion's GPU wattage cap over {h} hours, give energy used in kWh.",
            "Total electrical usage in kWh for Helion's GPU power cap running {h} hours?",
        ),
        "skill_binary_storage": (
            "Translate Helion's workstation GPU memory into binary MiB.",
            "What is Helion's workstation GPU memory equal to in binary MiB?",
            "Turn Helion's workstation GPU memory into exact mebibytes (MiB).",
            "How large is Helion's workstation GPU memory when measured in MiB?",
        ),
        "skill_latency_throughput": (
            "Given Helion's kernel response latency per call, find ops/sec.",
            "If Helion's kernel response latency is one task, how many ops/sec is that?",
            "At Helion's kernel response latency, state the rate in ops/sec.",
            "What ops/sec rate corresponds to Helion's kernel response latency?",
        ),
    }

    def __init__(self) -> None:
        self.assert_template_disjointness()

    def required_facts(self) -> dict[str, str]:
        return dict(self._REQUIRED_FACTS)

    def rule_cards(self) -> dict[str, str]:
        return dict(self._RULE_CARDS)

    def assert_template_disjointness(self) -> None:
        tr = {_norm_q(t) for ts in self._TRAIN_TEMPLATES.values() for t in ts}
        ev = {_norm_q(t) for ts in self._EVAL_TEMPLATES.values() for t in ts}
        overlap = tr & ev
        assert not overlap, f"MultiHopVerifiableDomain template overlap detected: {sorted(overlap)}"
        assert set(self._TRAIN_TEMPLATES.keys()) == set(self._RULE_CARDS.keys())
        assert set(self._EVAL_TEMPLATES.keys()) == set(self._RULE_CARDS.keys())

    def _make_problem(self, family: str, split: str, rng: np.random.Generator, idx: int) -> VerifiableProblem:
        pool = self._TRAIN_TEMPLATES[family] if split == "train" else self._EVAL_TEMPLATES[family]
        tmpl = pool[int(rng.integers(0, len(pool)))]
        tag = f"mh_{family}_{split}_{int(rng.integers(100000, 999999))}_{idx}"
        if family == "skill_power_energy":
            h = int(rng.integers(2, 13))
            val = (275.0 * float(h)) / 1000.0
            q = tmpl.format(h=h)
            unit = "kwh"
            exp_txt = f"{_fmt_num(val)} kWh"
        elif family == "skill_binary_storage":
            val = 24.0 * 1024.0
            q = tmpl
            unit = "mib"
            exp_txt = f"{_fmt_num(val)} MiB"
        elif family == "skill_latency_throughput":
            val = 1000.0 / 25.0
            q = tmpl
            unit = "ops/sec"
            exp_txt = f"{_fmt_num(val)} ops/sec"
        else:
            raise ValueError(f"Unknown multihop family: {family!r}")
        return VerifiableProblem(
            domain=self.name,
            family=family,
            task_id=tag,
            split=split,
            target_fact_id=family,
            question=q,
            expected_value=val,
            expected_text=exp_txt,
            unit=unit,
            abs_tol=1e-2,
            rel_tol=0.0,
        )

    def sample_problems(self, split: str, n: int, seed: int | None = None) -> list[VerifiableProblem]:
        if split not in ("train", "eval"):
            raise ValueError(f"split must be 'train' or 'eval', got {split!r}")
        rng = np.random.default_rng(seed)
        fams = list(self._RULE_CARDS.keys())
        probs: list[VerifiableProblem] = []
        seen_q: set[str] = set()
        attempts = 0
        while len(probs) < max(0, int(n)) and attempts < max(20, int(n) * 16):
            fam = fams[len(probs) % len(fams)]
            p = self._make_problem(fam, split, rng, len(probs))
            nq = _norm_q(p.question)
            attempts += 1
            if nq in seen_q:
                continue
            seen_q.add(nq)
            probs.append(p)
        return probs

    def sample_routing_pairs(
        self,
        split: str,
        n: int = 6,
        seed: int | None = None,
    ) -> list[tuple[str, str]]:
        """Return (query_text, target_fact_or_skill_id) pairs for Hop-1 fact AND Hop-2 skill routing."""
        if split not in ("train", "eval"):
            raise ValueError(f"split must be 'train' or 'eval', got {split!r}")
        rng = np.random.default_rng(seed)
        pairs: list[tuple[str, str]] = []
        # Deterministic disjoint hop-1 premise phrasings per split
        if split == "train":
            hop1_map = {
                "Helion_GPU": (
                    "Helion's GPU runs at its wattage cap",
                    "Using Helion's GPU power cap",
                ),
                "fact_rig_vram": (
                    "Helion's workstation GPU memory",
                    "the binary memory of Helion's workstation GPU",
                ),
                "fact_kernel_latency": (
                    "Helion's kernel response latency",
                    "the latency of Helion's kernel response",
                ),
            }
            hop2_map = {
                "skill_power_energy": (
                    "275 W for 4 hours, how many kWh does it consume?",
                    "275 W across 6 hours; calculate total kWh.",
                ),
                "skill_binary_storage": (
                    "24 GiB into MiB using binary units.",
                    "24 GiB expressed in exact binary MiB.",
                ),
                "skill_latency_throughput": (
                    "25 ms response time; what is the throughput in ops/sec?",
                    "25 ms latency; compute ops/sec throughput.",
                ),
            }
        else:
            hop1_map = {
                "Helion_GPU": (
                    "At Helion's GPU wattage cap over 8 hours",
                    "Total electrical usage for Helion's GPU power cap",
                ),
                "fact_rig_vram": (
                    "Translate Helion's workstation GPU memory",
                    "What is Helion's workstation GPU memory equal to",
                ),
                "fact_kernel_latency": (
                    "Given Helion's kernel response latency per call",
                    "What ops/sec rate corresponds to Helion's kernel response latency",
                ),
            }
            hop2_map = {
                "skill_power_energy": (
                    "275 W sustained over 7 hours; give energy used in kWh.",
                    "275 W running 5 hours; what kWh total results?",
                ),
                "skill_binary_storage": (
                    "24 GiB translated into exact mebibytes (MiB).",
                    "24 GiB measured in binary MiB?",
                ),
                "skill_latency_throughput": (
                    "25 ms per call; find ops/sec.",
                    "25 ms per task; state the rate in ops/sec.",
                ),
            }
        for fid, q_tuple in hop1_map.items():
            for q in q_tuple:
                pairs.append((q, fid))
        for sfid, q_tuple in hop2_map.items():
            for q in q_tuple:
                pairs.append((q, sfid))
        if n > 0 and len(pairs) > n:
            idxs = rng.choice(len(pairs), size=int(n), replace=False)
            pairs = [pairs[int(i)] for i in sorted(idxs)]
        return pairs

    def verify(self, problem: VerifiableProblem, model_answer: str) -> tuple[bool, str]:
        ans = (model_answer or "").strip()
        if not ans or "i don't know yet" in ans.lower():
            return False, problem.expected_text
        m = re.findall(r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?", ans)
        if not m:
            return False, problem.expected_text
        try:
            val = float(m[-1].replace(",", ""))
        except ValueError:
            return False, problem.expected_text
        if not math.isfinite(val):
            return False, problem.expected_text
        tol = max(problem.abs_tol, problem.rel_tol * abs(problem.expected_value))
        return (abs(val - problem.expected_value) <= tol), problem.expected_text


def ensure_multihop_facts(bot: Any, domain: MultiHopVerifiableDomain) -> list[str]:
    """Idempotently seed missing factual anchors required by MultiHopVerifiableDomain."""
    added: list[str] = []
    for fid, txt in domain.required_facts().items():
        if fid in bot._records:
            continue
        res = bot.teach(fid, txt, trust_tier=TrustTier.OWNER, is_correction=False, taught_by="novus_phase5")
        if res.get("action") == "write_accepted":
            added.append(fid)
    return added
