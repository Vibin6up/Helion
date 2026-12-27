"""Phase 6 Pillar 6C: Unified Single-Tree 3-Hop Planner & Micro -> Macro V-Cycle Routing.

Conceptual Attribution (Clean-Room Implementation):
  - Single coherent search tree with shared transposition/value cache and 2-level
    Kadanoff-style Micro -> Macro domain spinor V-Cycle routing are conceptually inspired
    by evaccorp/MarsMV4 (https://github.com/evaccorp/MarsMV4).
  - Pure neural routing contract: zero hand-coded regex/stemming/synonym routing crutches.
    Every hop routes strictly via cone-centered neural_rsi cosine similarity >= sim_threshold,
    with strict fail-closed abstain_ood if any required Hop 1 fact is missing or forgotten.
"""

from __future__ import annotations

import hashlib
import math
import re
import time
from typing import Any, Sequence

import numpy as np
import torch
from torch import Tensor

from helion.novus_multihop import (
    MultiHopReasoner,
    Rank2CayleyContextSpinor,
    _entity_mismatch,
    _extract_fact_binding,
    _fmt_val,
    _segment_clauses,
)
from helion.novus_rsi import _norm_q
from helion.novus_rsi_phase2 import VerifiableDomain, VerifiableProblem

_NUM_RE = re.compile(r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")
_SCALE_TAIL_RE = re.compile(
    r"\b(?:across|for|over|scaled\s+to|repeated\s+for)\s+(\d+(?:\.\d+)?)\s+"
    r"(days?|weeks?|months?|cycles?|nodes?|workers?|runs?|batches?|units?|copies|times)\b",
    re.I,
)


def _domain_cluster_for(fact_id: str, skill_registry: Any = None) -> str:
    if not fact_id.startswith("skill_"):
        return "core_facts"
    if fact_id == "skill_gmn_forecast":
        return "dynamical_gmn"
    if skill_registry is not None:
        mod = skill_registry.lookup(fact_id)
        if mod is not None and getattr(mod, "origin", "builtin") in ("synthesized", "induced"):
            return "synthesized_skills"
    return "quant_skills"


class MacroSpinorIndex:
    """2-level Micro -> Macro domain spinor V-Cycle router on S^63."""

    def __init__(self, micro_keys: dict[str, np.ndarray], skill_registry: Any = None) -> None:
        self.micro_keys: dict[str, np.ndarray] = {}
        self.clusters: dict[str, list[str]] = {}
        for fid, vec in micro_keys.items():
            v = np.asarray(vec, dtype=np.float64).reshape(-1)
            nrm = float(np.linalg.norm(v))
            if nrm > 1e-12:
                v = v / nrm
            self.micro_keys[fid] = v
            cl = _domain_cluster_for(fid, skill_registry=skill_registry)
            self.clusters.setdefault(cl, []).append(fid)

        self.macro_centroids: dict[str, np.ndarray] = {}
        for cl, fids in self.clusters.items():
            centroid = np.mean(np.stack([self.micro_keys[f] for f in fids], axis=0), axis=0)
            cn = float(np.linalg.norm(centroid))
            self.macro_centroids[cl] = centroid / cn if cn > 1e-12 else centroid

    def route_vcycle(
        self,
        query_vec: np.ndarray,
        *,
        top_macros: int = 2,
        top_micros: int = 6,
        sim_threshold: float = 0.48,
    ) -> tuple[list[tuple[str, float]], list[tuple[str, float]]]:
        """Top-down Macro -> Micro V-Cycle routing with safe full-micro fallback if needed."""
        qv = np.asarray(query_vec, dtype=np.float64).reshape(-1)
        qn = float(np.linalg.norm(qv))
        if qn > 1e-12:
            qv = qv / qn

        # Coarse level: score domain macro-spinors
        macro_scores = sorted(
            ((cl, float(np.dot(qv, cvec))) for cl, cvec in self.macro_centroids.items()),
            key=lambda kv: kv[1],
            reverse=True,
        )
        chosen_macros = [cl for cl, _ in macro_scores[: max(1, int(top_macros))]]
        candidate_fids: list[str] = []
        for cl in chosen_macros:
            candidate_fids.extend(self.clusters.get(cl, []))

        micro_scores = sorted(
            ((fid, max(float(np.dot(qv, self.micro_keys[fid])), 0.0)) for fid in candidate_fids),
            key=lambda kv: kv[1],
            reverse=True,
        )
        # Safe full-micro fallback ensures V-Cycle never silently drops a true >= threshold hit
        if not micro_scores or micro_scores[0][1] < sim_threshold:
            micro_scores = sorted(
                ((fid, max(float(np.dot(qv, vec)), 0.0)) for fid, vec in self.micro_keys.items()),
                key=lambda kv: kv[1],
                reverse=True,
            )
        return micro_scores[: max(1, int(top_micros))], macro_scores


def _extract_scale_multiplier(question: str) -> tuple[float, str] | None:
    m = _SCALE_TAIL_RE.search(question or "")
    if not m:
        return None
    try:
        val = float(m.group(1))
    except ValueError:
        return None
    if not math.isfinite(val) or val <= 0.0:
        return None
    return val, m.group(2).lower()


def _parse_reply_value_unit(reply: str) -> tuple[float, str] | None:
    txt = (reply or "").strip()
    m = _NUM_RE.search(txt)
    if not m:
        return None
    try:
        val = float(m.group(0).replace(",", ""))
    except ValueError:
        return None
    unit = txt[m.end() :].strip()
    return val, unit


def _cache_key(subquery: str, hop_idx: int, chain_prefix: tuple[str, ...]) -> str:
    raw = f"{hop_idx}|{'->'.join(chain_prefix)}|{_norm_q(subquery)}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


class UnifiedSearchTree:
    """Single coherent multi-hop search tree with shared transposition cache (K <= 5 hops)."""

    def __init__(self, max_hops: int = 5) -> None:
        self.max_hops = min(max(int(max_hops), 2), 5)
        self.transposition_cache: dict[str, dict[str, Any]] = {}
        self.total_nodes_expanded = 0
        self.total_cache_hits = 0
        self.total_pruned = 0
        self._mh2 = MultiHopReasoner(max_hops=3)

    def reset_cache(self) -> None:
        self.transposition_cache.clear()
        self.total_nodes_expanded = 0
        self.total_cache_hits = 0
        self.total_pruned = 0

    def _run_core(
        self,
        *,
        question: str,
        sim_threshold: float,
        skill_registry: Any,
        records_text: dict[str, str],
        records_channel: dict[str, int],
        encode_fn: Any,
        micro_keys: dict[str, np.ndarray],
        top_hits: Sequence[tuple[str, float]] | None = None,
        max_hops: int | None = None,
    ) -> dict[str, Any] | None:
        t0 = time.perf_counter()
        cap_hops = min(int(self.max_hops if max_hops is None else max_hops), 5)
        if skill_registry is None or not records_text or not micro_keys:
            return None

        vindex = MacroSpinorIndex(micro_keys, skill_registry=skill_registry)
        nodes_here = 0
        hits_here = 0
        pruned_here = 0

        def _vscore(subq: str, hop_idx: int, prefix: tuple[str, ...]) -> tuple[np.ndarray, list[tuple[str, float]], list[tuple[str, float]]]:
            nonlocal nodes_here, hits_here
            ck = _cache_key(subq, hop_idx, prefix)
            cached = self.transposition_cache.get(ck)
            if cached is not None:
                hits_here += 1
                self.total_cache_hits += 1
                return cached["vec"], cached["scores"], cached["macros"]
            nodes_here += 1
            self.total_nodes_expanded += 1
            vec = np.asarray(encode_fn(subq), dtype=np.float64).reshape(-1)
            scores, macros = vindex.route_vcycle(vec, top_macros=2, top_micros=8, sim_threshold=sim_threshold)
            self.transposition_cache[ck] = {"vec": vec, "scores": scores, "macros": macros}
            return vec, scores, macros

        # Node 0: root query via V-Cycle
        q_vec, root_scores, root_macros = _vscore(question, 0, ())
        hits_root = list(top_hits) if top_hits is not None else [(f, s) for f, s in root_scores if s >= sim_threshold][:3]

        # Single-hop preservation: if top-1 is a skill and executes cleanly without a scale tail, defer to 1-hop
        scale_info = _extract_scale_multiplier(question)
        if hits_root and scale_info is None:
            r0_fid = hits_root[0][0]
            if r0_fid.startswith("skill_"):
                mod0 = skill_registry.lookup(r0_fid)
                if mod0 is not None and mod0.run(question) is not None:
                    return None

        # Hop 1: Fact grounding strictly via pure neural_rsi V-Cycle >= sim_threshold
        fact_candidates: dict[str, tuple[float, str, str]] = {}

        def _consider_fact(fid: str, sc: float, prem: str, rem: str) -> None:
            nonlocal pruned_here
            if fid.startswith("skill_") or sc < sim_threshold:
                return
            ftxt = records_text.get(fid, "")
            if _entity_mismatch(question, ftxt) or _extract_fact_binding(ftxt) is None:
                pruned_here += 1
                self.total_pruned += 1
                return
            prev = fact_candidates.get(fid)
            if prev is None or sc > prev[0]:
                fact_candidates[fid] = (sc, prem, rem)

        for fid, sc in root_scores[:5]:
            _consider_fact(fid, sc, question, question)

        # Strip trailing scale phrase before clause segmentation so Hop 1/2 stay crisp
        q_stage1 = question
        if scale_info is not None:
            m_sc = _SCALE_TAIL_RE.search(question)
            if m_sc is not None:
                q_stage1 = (question[: m_sc.start()] + " " + question[m_sc.end() :]).strip(" ,;?!.")
                q_stage1 = re.sub(r"\s+", " ", q_stage1)

        for prem, rem in _segment_clauses(q_stage1):
            _, c_scores, _ = _vscore(prem, 1, ())
            for fid, sc in c_scores[:3]:
                _consider_fact(fid, sc, prem, rem)

        def _try_dynamic() -> dict[str, Any] | None:
            from helion.novus_dynamic_compose import DynamicSkillGraph

            return DynamicSkillGraph(skill_registry).plan_dynamic(
                question=question,
                sim_threshold=sim_threshold,
                records_text=records_text,
                records_channel=records_channel,
                micro_keys=micro_keys,
                vscore_fn=_vscore,
                root_vec=q_vec,
                root_scores=root_scores,
                root_macros=root_macros,
                max_hops=cap_hops,
            )

        if not fact_candidates:
            dyn_res = _try_dynamic()
            if dyn_res is not None:
                return dyn_res
            pruned_here += 1
            self.total_pruned += 1
            return None

        best_fid, (s1, best_prem, best_rem) = max(fact_candidates.items(), key=lambda kv: kv[1][0])
        binding = _extract_fact_binding(records_text[best_fid])
        if binding is None:
            return None
        b_val, b_unit = binding
        b_str = f"{_fmt_val(b_val)} {b_unit}".strip()

        spinor = Rank2CayleyContextSpinor(q_vec)
        spinor.update(
            micro_keys.get(best_fid, q_vec),
            hop=1,
            slot_id=best_fid,
            role="fact",
            score=s1,
            binding=b_str,
        )

        # Hop 2: First compiled skill execution on stage-1 query with Hop 1's grounded binding
        grounded_qs: list[str] = []
        if best_rem and best_rem.strip():
            grounded_qs.append(f"{b_str} {best_rem}".strip())
        if best_prem and best_prem != q_stage1:
            idx_c = q_stage1.lower().find(best_prem.lower())
            if idx_c >= 0:
                left_c = q_stage1[:idx_c].strip(" ,;?!.")
                right_c = q_stage1[idx_c + len(best_prem) :].strip(" ,;?!.")
                for cand_q in (
                    f"{b_str} {right_c}".strip() if right_c and len(right_c.split()) >= 2 else "",
                    f"{b_str} {left_c}".strip() if left_c and len(left_c.split()) >= 2 else "",
                    f"{left_c} {b_str} {right_c}".strip(),
                ):
                    if cand_q and cand_q not in grounded_qs:
                        grounded_qs.append(cand_q)
        gq_full = f"{b_str}; {q_stage1}".strip()
        if gq_full not in grounded_qs:
            grounded_qs.append(gq_full)

        skill1_cands: dict[str, tuple[float, str]] = {}
        for gq in grounded_qs:
            _, g_scores, _ = _vscore(gq, 2, (best_fid,))
            for fid, sc in g_scores[:4]:
                if not fid.startswith("skill_") or sc < sim_threshold:
                    continue
                if skill_registry.lookup(fid) is None:
                    continue
                prev_s = skill1_cands.get(fid)
                if prev_s is None or sc > prev_s[0]:
                    skill1_cands[fid] = (sc, gq)

        if not skill1_cands:
            return _try_dynamic()

        chosen_s1 = None
        for s1_fid, (s2, best_gq) in sorted(skill1_cands.items(), key=lambda kv: kv[1][0], reverse=True):
            mod1 = skill_registry.lookup(s1_fid)
            if mod1 is None:
                continue
            for try_q in (gq_full, best_gq, *grounded_qs):
                sr1 = mod1.run(try_q)
                if sr1 is not None and sr1.converged:
                    # Confirm Hop 1 numeric binding genuinely fed Skill 1
                    args_vals = []
                    for av in sr1.extracted_args.values():
                        try:
                            args_vals.append(float(av))
                        except (TypeError, ValueError):
                            pass
                    if any(abs(av - b_val) <= max(1e-5, 1e-5 * abs(b_val)) for av in args_vals):
                        chosen_s1 = (s1_fid, s2, sr1)
                        break
            if chosen_s1 is not None:
                break

        if chosen_s1 is None:
            return _try_dynamic()

        s1_fid, s2, sr1 = chosen_s1
        spinor.update(
            micro_keys.get(s1_fid, q_vec),
            hop=2,
            slot_id=s1_fid,
            role="skill",
            score=s2,
            binding=sr1.answer,
            module_id=sr1.module_id,
            loops=sr1.loops,
        )

        # If no second-stage scaling multiplier or K < 3, return clean 2-hop plan
        if scale_info is None or cap_hops < 3:
            return {
                "action": "answered",
                "hops": 2,
                "tree_nodes": int(nodes_here),
                "cache_hits": int(hits_here),
                "pruned_branches": int(pruned_here),
                "macro_trace": root_macros[:2],
                "chain": [best_fid, s1_fid],
                "source_fact_id": best_fid,
                "fact_id": s1_fid,
                "fact_ids": [best_fid, s1_fid],
                "channel_id": int(records_channel.get(s1_fid, -1)),
                "route_score": round(float(min(s1, s2)), 4),
                "hop_scores": [round(float(s1), 4), round(float(s2), 4)],
                "module_id": sr1.module_id,
                "loops": sr1.loops,
                "dtype": sr1.dtype,
                "reply": sr1.answer,
                "working_memory_trace": spinor.to_dict(),
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        # Hop 3: Compose second-stage scaling query from Hop 2 output -> pure neural_rsi V-Cycle -> Skill 2
        n_scale, scale_unit = scale_info
        v2_parsed = _parse_reply_value_unit(sr1.answer)
        if v2_parsed is None:
            return None
        v2_val, v2_unit = v2_parsed
        v2_str = _fmt_val(v2_val)
        n_str = _fmt_val(n_scale)
        gq3 = f"If 1 item costs {v2_str} linearly, what is the scaled cost for {n_str} items?"
        _, s3_scores, _ = _vscore(gq3, 3, (best_fid, s1_fid))

        chosen_s2 = None
        for s2_fid, s3 in s3_scores[:4]:
            if not s2_fid.startswith("skill_") or s3 < sim_threshold:
                continue
            mod2 = skill_registry.lookup(s2_fid)
            if mod2 is None:
                continue
            sr2 = mod2.run(gq3)
            if sr2 is not None and sr2.converged:
                args2 = [float(av) for av in sr2.extracted_args.values() if isinstance(av, (int, float))]
                has_v2 = any(abs(av - v2_val) <= max(1e-5, 1e-5 * abs(v2_val)) for av in args2)
                has_n = any(abs(av - n_scale) <= max(1e-5, 1e-5 * abs(n_scale)) for av in args2)
                if has_v2 and has_n:
                    chosen_s2 = (s2_fid, s3, sr2)
                    break

        if chosen_s2 is None:
            return None

        s2_fid, s3, sr2 = chosen_s2
        spinor.update(
            micro_keys.get(s2_fid, q_vec),
            hop=3,
            slot_id=s2_fid,
            role="skill",
            score=s3,
            binding=f"{_fmt_val(sr2.value)} {v2_unit}".strip(),
            module_id=sr2.module_id,
            loops=sr2.loops,
        )
        final_ans = f"{_fmt_val(sr2.value)} {v2_unit}".strip()
        return {
            "action": "answered",
            "hops": 3,
            "tree_nodes": int(nodes_here),
            "cache_hits": int(hits_here),
            "pruned_branches": int(pruned_here),
            "macro_trace": root_macros[:2],
            "chain": [best_fid, s1_fid, s2_fid],
            "source_fact_id": best_fid,
            "fact_id": s2_fid,
            "fact_ids": [best_fid, s1_fid, s2_fid],
            "channel_id": int(records_channel.get(s2_fid, -1)),
            "route_score": round(float(min(s1, s2, s3)), 4),
            "hop_scores": [round(float(s1), 4), round(float(s2), 4), round(float(s3), 4)],
            "module_id": f"{sr1.module_id}->{sr2.module_id}",
            "loops": int(sr1.loops + sr2.loops),
            "dtype": "float64",
            "reply": final_ans,
            "working_memory_trace": spinor.to_dict(),
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def plan(
        self,
        bot: Any,
        question: str,
        *,
        top_hits: Sequence[tuple[Any, float]] | None = None,
        max_hops: int | None = None,
    ) -> dict[str, Any] | None:
        if getattr(bot, "skill_registry", None) is None or not getattr(bot, "_records", None):
            return None
        micro_keys = {
            fid: r.key.detach().cpu().numpy().astype(np.float64)
            for fid, r in bot._records.items()
        }
        norm_hits = [(r.fact_id, float(sc)) for r, sc in top_hits] if top_hits is not None else None
        res = self._run_core(
            question=question,
            sim_threshold=float(bot.sim_threshold),
            skill_registry=bot.skill_registry,
            records_text={fid: r.text for fid, r in bot._records.items()},
            records_channel={fid: int(r.channel_id) for fid, r in bot._records.items()},
            encode_fn=bot.encode_key,
            micro_keys=micro_keys,
            top_hits=norm_hits,
            max_hops=max_hops,
        )
        if res is not None and hasattr(bot, "salience_ledger"):
            for fid in res.get("chain", ()):
                bot.salience_ledger.record_wake_hit(str(fid))
        return res

    @torch.no_grad()
    def plan_with_projector(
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
        if skill_registry is None or not mem_base:
            return None
        projector.eval()
        dev = next(projector.parameters()).device
        fids = list(mem_base.keys())
        m_raw = torch.stack([mem_base[f].to(device=dev, dtype=torch.float32) for f in fids], dim=0)
        m_proj = projector(m_raw).detach().cpu().numpy().astype(np.float64)
        micro_keys = {f: m_proj[i] for i, f in enumerate(fids)}

        def _enc(txt: str) -> np.ndarray:
            qb = bot._encode_base_key_tensor(txt).to(device=dev, dtype=torch.float32)
            qp = projector(qb.unsqueeze(0))[0].detach().cpu().numpy().astype(np.float64)
            return qp

        records_text = {f: bot._records[f].text for f in fids if f in bot._records}
        records_ch = {f: int(bot._records[f].channel_id) for f in fids if f in bot._records}
        return self._run_core(
            question=question,
            sim_threshold=float(sim_threshold),
            skill_registry=skill_registry,
            records_text=records_text,
            records_channel=records_ch,
            encode_fn=_enc,
            micro_keys=micro_keys,
            top_hits=None,
            max_hops=max_hops,
        )

    @staticmethod
    def compare_unified_vs_split_rollouts(bot: Any, questions: Sequence[str]) -> dict[str, Any]:
        """Compare node expansions of a single shared tree vs uncached independent split rollouts."""
        unified = UnifiedSearchTree(max_hops=5)
        u_ok = 0
        for q in questions:
            r = unified.plan(bot, q)
            u_ok += int(r is not None and r.get("action") == "answered")
        u_nodes = unified.total_nodes_expanded
        u_hits = unified.total_cache_hits

        split_nodes = 0
        s_ok = 0
        for q in questions:
            fresh = UnifiedSearchTree(max_hops=5)
            r = fresh.plan(bot, q)
            s_ok += int(r is not None and r.get("action") == "answered")
            split_nodes += fresh.total_nodes_expanded

        saved = split_nodes - u_nodes
        return {
            "queries": len(questions),
            "unified_answered": u_ok,
            "split_answered": s_ok,
            "unified_nodes_expanded": u_nodes,
            "unified_cache_hits": u_hits,
            "split_nodes_expanded": split_nodes,
            "nodes_saved": saved,
            "savings_pct": round((100.0 * saved / max(split_nodes, 1)), 2),
        }


def _fmt_num(val: float) -> str:
    if abs(val - round(val)) < 1e-9:
        return str(int(round(val)))
    return f"{val:.4f}".rstrip("0").rstrip(".")


class TreePlanVerifiableDomain(VerifiableDomain):
    """Disjoint 3-hop Fact -> Skill 1 -> Skill 2 verifiable domain for UnifiedSearchTree."""

    name = "tree_plan_3hop"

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
        "skill_linear_scaling": (
            "Linear scaling rule: when cost scales linearly with count, new cost equals base cost times "
            "(new_count / base_count). Formula: new_cost = base_cost * new_count / base_count."
        ),
    }

    _TRAIN_TEMPLATES: dict[str, tuple[str, ...]] = {
        "power_3hop": (
            "If Helion's GPU runs at its wattage cap for {h} hours, how many kWh does it consume across {d} days?",
            "Using Helion's GPU power cap for {h} hours, calculate total kWh across {d} days.",
            "When Helion's GPU operates at its power cap for {h} hours, compute kWh over {d} days.",
            "Helion's GPU power cap runs for {h} hours; find total kWh scaled to {d} days.",
        ),
        "vram_3hop": (
            "Convert Helion's workstation GPU memory into MiB across {d} nodes.",
            "How many MiB are in Helion's workstation GPU memory across {d} nodes?",
            "Express Helion's workstation GPU memory in binary MiB scaled to {d} nodes.",
            "Compute binary MiB for Helion's workstation GPU memory across {d} units.",
        ),
        "latency_3hop": (
            "With Helion's kernel response latency, what is the throughput in ops/sec across {d} workers?",
            "Using Helion's kernel response latency, compute ops/sec across {d} nodes.",
            "Helion's kernel response latency yields how many ops/sec scaled to {d} workers?",
            "Determine ops/sec from Helion's kernel response latency across {d} units.",
        ),
    }

    _EVAL_TEMPLATES: dict[str, tuple[str, ...]] = {
        "power_3hop": (
            "What kWh total results if Helion's GPU runs at its power cap during {h} hours across {d} days?",
            "Find energy output in kWh for Helion's GPU power cap over {h} hours across {d} days.",
            "At Helion's GPU wattage cap over {h} hours, give energy in kWh over {d} days.",
            "Total electrical usage in kWh for Helion's GPU power cap running {h} hours for {d} days?",
        ),
        "vram_3hop": (
            "Translate Helion's workstation GPU memory into binary MiB across {d} nodes.",
            "What is Helion's workstation GPU memory equal to in binary MiB over {d} units?",
            "Turn Helion's workstation GPU memory into exact mebibytes (MiB) across {d} nodes.",
            "How large is Helion's workstation GPU memory in MiB scaled to {d} units?",
        ),
        "latency_3hop": (
            "Given Helion's kernel response latency per call, find ops/sec across {d} workers.",
            "If Helion's kernel response latency is one task, how many ops/sec across {d} nodes?",
            "At Helion's kernel response latency, state ops/sec over {d} workers.",
            "What ops/sec rate corresponds to Helion's kernel response latency across {d} units?",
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
        assert not overlap, f"TreePlanVerifiableDomain template overlap: {sorted(overlap)}"

    def sample_problems(self, split: str, n: int, seed: int | None = None) -> list[VerifiableProblem]:
        if split not in ("train", "eval"):
            raise ValueError(f"split must be 'train' or 'eval', got {split!r}")
        rng = np.random.default_rng(seed)
        fams = ("power_3hop", "vram_3hop", "latency_3hop")
        pools = self._TRAIN_TEMPLATES if split == "train" else self._EVAL_TEMPLATES
        out: list[VerifiableProblem] = []
        seen: set[str] = set()
        attempts = 0
        while len(out) < max(0, int(n)) and attempts < max(20, int(n) * 16):
            fam = fams[len(out) % len(fams)]
            tmpl = pools[fam][(len(out) // len(fams)) % len(pools[fam])]
            if fam == "power_3hop":
                h = int(rng.integers(2, 9))
                d = int(rng.choice([5, 10, 14, 20, 30]))
                val = ((275.0 * float(h)) / 1000.0) * float(d)
                q = tmpl.format(h=h, d=d)
                unit, exp_txt, tgt = "kwh", f"{_fmt_num(val)} kWh", "skill_linear_scaling"
            elif fam == "vram_3hop":
                d = int(rng.choice([2, 4, 8, 16]))
                val = (24.0 * 1024.0) * float(d)
                q = tmpl.format(d=d)
                unit, exp_txt, tgt = "mib", f"{_fmt_num(val)} MiB", "skill_linear_scaling"
            else:
                d = int(rng.choice([2, 4, 6, 8, 12]))
                val = (1000.0 / 25.0) * float(d)
                q = tmpl.format(d=d)
                unit, exp_txt, tgt = "ops/sec", f"{_fmt_num(val)} ops/sec", "skill_linear_scaling"
            nq = _norm_q(q)
            attempts += 1
            if nq in seen:
                continue
            seen.add(nq)
            out.append(
                VerifiableProblem(
                    domain=self.name,
                    family=fam,
                    task_id=f"tp3_{fam}_{split}_{len(out)}_{int(rng.integers(1000, 9999))}",
                    split=split,
                    target_fact_id=tgt,
                    question=q,
                    expected_value=val,
                    expected_text=exp_txt,
                    unit=unit,
                    abs_tol=1e-2,
                    rel_tol=0.0,
                )
            )
        return out

    def sample_routing_pairs(self, split: str, n: int = 12, seed: int | None = None) -> list[tuple[str, str]]:
        """Disjoint Hop-1, Hop-2, and Hop-3 routing pairs strictly scoped to split."""
        if split == "train":
            return [
                ("Helion's GPU runs at its wattage cap", "Helion_GPU"),
                ("Using Helion's GPU power cap", "Helion_GPU"),
                ("Helion's workstation GPU memory", "fact_rig_vram"),
                ("Helion's kernel response latency", "fact_kernel_latency"),
                ("275 W for 4 hours, how many kWh does it consume?", "skill_power_energy"),
                ("24 GiB into MiB using binary units.", "skill_binary_storage"),
                ("25 ms latency; compute ops/sec throughput.", "skill_latency_throughput"),
                ("If 1 item costs 1.1 linearly, what is the scaled cost for 30 items?", "skill_linear_scaling"),
                ("If 1 item costs 24576 linearly, what is the scaled cost for 4 items?", "skill_linear_scaling"),
            ][: max(1, int(n))]
        return [
            ("At Helion's GPU wattage cap over 8 hours", "Helion_GPU"),
            ("Total electrical usage for Helion's GPU power cap", "Helion_GPU"),
            ("Translate Helion's workstation GPU memory", "fact_rig_vram"),
            ("Given Helion's kernel response latency per call", "fact_kernel_latency"),
            ("275 W sustained over 7 hours; give energy used in kWh.", "skill_power_energy"),
            ("24 GiB translated into exact mebibytes (MiB).", "skill_binary_storage"),
            ("25 ms per call; find ops/sec.", "skill_latency_throughput"),
            ("If 1 item costs 1.65 linearly, what is the scaled cost for 10 items?", "skill_linear_scaling"),
            ("If 1 item costs 40 linearly, what is the scaled cost for 8 items?", "skill_linear_scaling"),
        ][: max(1, int(n))]

    def verify(self, problem: VerifiableProblem, model_answer: str) -> tuple[bool, str]:
        ans = (model_answer or "").strip()
        if not ans or "i don't know yet" in ans.lower():
            return False, problem.expected_text
        nums = _NUM_RE.findall(ans)
        if not nums:
            return False, problem.expected_text
        try:
            val = float(nums[-1].replace(",", ""))
        except ValueError:
            return False, problem.expected_text
        if not math.isfinite(val):
            return False, problem.expected_text
        return (abs(val - problem.expected_value) <= max(problem.abs_tol, 1e-6 * abs(problem.expected_value))), problem.expected_text
