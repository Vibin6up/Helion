"""Phase 10 Pillar 10A: Autonomous Gap-to-Induction & Epistemic Anchor Gate.

100% clean-room original Python/NumPy implementation.
Connects coherent PENDING_INDUCTION gap clusters directly to SkillInductionEngine
without introducing self-hallucination:
  - UnitSignatureExtractor: extracts sanitized canonical SI unit signatures from
    coherent clusters (cluster_size >= 3, coh >= 0.80) and rejects inconsistent clusters.
  - DimensionalHypothesisSynthesizer: exact SI base-exponent integer solver in
    (M, L, T, I, Theta) space with exponents in [-2..2] plus optional bounded (<= 600 char)
    untrusted Path B proposal hook.
  - AnchorEvidenceGate: hard anti-hallucination gate requiring >= 2 independent
    ground-truth numerical anchors (TEACHER_ANCHORED or COMPOSITIONALLY_ANCHORED,
    rtol <= 1e-9). UNANCHORED proposals are quarantined as AWAITING_ANCHOR in 0o600
    logs/novus_induction_queue.json with 0.0 weight drift.
  - AutoInductionEngine: orchestrates all 6 verification gates before certification.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import os
import re
import stat
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from helion.io_utils import atomic_write_bytes
from helion.novus_cross_anchor import CompositionalAnchorProver
from helion.novus_hardened_sandbox import run_dual_mode_replay
from helion.novus_skill_induction import (
    DimensionalVerifier,
    InducedSkillSpec,
    MetamorphicOracle,
    SIUnit,
    SkillInductionEngine,
    formula_to_compute_source,
)

DEFAULT_INDUCTION_QUEUE_PATH = Path("logs/novus_induction_queue.json")
MAX_PROPOSAL_HOOK_CHARS = 600

# Longest/compound SI unit matchers used strictly for sanitized unit signature extraction
_UNIT_SCAN_SPECS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("J/(kg*K)", re.compile(r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?\s*j/\(?kg[*·/\s]*k\)?", re.I)),
    ("kg/m^3", re.compile(r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?\s*kg/m\^?3\b", re.I)),
    ("m/s^2", re.compile(r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?\s*(?:m/s\^?2|meters?\s*(?:/|per)\s*s(?:ec(?:ond)?)?\s*(?:\^?2|squared))\b", re.I)),
    ("m/s", re.compile(r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?\s*(?:m/s|meters?\s*(?:/|per)\s*s(?:ec(?:ond)?)?)\b(?!\s*\^?\s*2)", re.I)),
    ("N*s", re.compile(r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?\s*n\s*[*·\s]\s*s\b", re.I)),
    ("J/K", re.compile(r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?\s*j/k\b", re.I)),
    ("kWh", re.compile(r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?\s*(?:kwh|kilowatt[- ]hours?)\b", re.I)),
    ("kW", re.compile(r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?\s*(?:kw|kilowatts?)\b", re.I)),
    ("m^3", re.compile(r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?\s*(?:m\^?3|m³|cubic\s+meters?)\b", re.I)),
    ("m^2", re.compile(r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?\s*(?:m\^?2|m²|square\s+meters?)\b", re.I)),
    ("kg", re.compile(r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?\s*(?:kg|kilograms?)\b(?!\s*[*/·])", re.I)),
    ("ohm", re.compile(r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?\s*(?:ohms?|Ω)\b", re.I)),
    ("Pa", re.compile(r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?\s*(?:pa|pascals?)\b", re.I)),
    ("Hz", re.compile(r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?\s*(?:hz|hertz)\b", re.I)),
    ("J", re.compile(r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?\s*(?:j|joules?)\b(?!/)", re.I)),
    ("W", re.compile(r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?\s*(?:w|watts?)\b", re.I)),
    ("V", re.compile(r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?\s*(?:v|volts?)\b", re.I)),
    ("A", re.compile(r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?\s*(?:A|amps?|amperes?)\b")),
    ("C", re.compile(r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?\s*(?:C|coulombs?)\b")),
    ("N", re.compile(r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?\s*(?:n|newtons?)\b", re.I)),
    ("K", re.compile(r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?\s*(?:K|kelvin)\b")),
    ("F", re.compile(r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:e[-+]?\d+)?\s*(?:f|farads?)\b", re.I)),
    ("h", re.compile(r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?\s*(?:hours?|hrs?|hr|h)\b", re.I)),
    ("s", re.compile(r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?\s*(?:seconds?|secs?|sec|s)\b", re.I)),
    ("m", re.compile(r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?\s*(?:m|meters?)\b(?!\s*(?:/|\^|²|³|per\b))", re.I)),
)

_OUTPUT_UNIT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("J/(kg*K)", re.compile(r"\b(?:in|as)\s+j/\(?kg[*·/\s]*k\)?", re.I)),
    ("kg/m^3", re.compile(r"\b(?:in|as)\s+kg/m\^?3\b", re.I)),
    ("m/s^2", re.compile(r"\b(?:in|as)\s+m/s\^?2\b", re.I)),
    ("m/s", re.compile(r"\b(?:in|as)\s+(?:m/s|meters?\s+per\s+second)\b", re.I)),
    ("N*s", re.compile(r"\b(?:in|as)\s+(?:n\s*[*·]\s*s|newton[- ]seconds?)\b", re.I)),
    ("J/K", re.compile(r"\b(?:in|as)\s+j/k\b", re.I)),
    ("kWh", re.compile(r"\b(?:in|as|how\s+many)\s+(?:kwh|kilowatt[- ]hours?)\b", re.I)),
    ("kW", re.compile(r"\b(?:in|as|how\s+many)\s+(?:kw|kilowatts?)\b", re.I)),
    ("m^3", re.compile(r"\b(?:in|as)\s+(?:m\^?3|m³|cubic\s+meters?)\b", re.I)),
    ("m^2", re.compile(r"\b(?:in|as)\s+(?:m\^?2|m²|square\s+meters?)\b", re.I)),
    ("Pa", re.compile(r"\b(?:in|as|how\s+many)\s+(?:pa|pascals?)\b", re.I)),
    ("Hz", re.compile(r"\b(?:in|as|how\s+many)\s+(?:hz|hertz)\b", re.I)),
    ("J", re.compile(r"\b(?:in|as|how\s+many)\s+(?:joules?|j)\b(?![/(])", re.I)),
    ("W", re.compile(r"\b(?:in|as|how\s+many)\s+(?:watts?|w)\b", re.I)),
    ("V", re.compile(r"\b(?:in|as|how\s+many)\s+(?:volts?|v)\b", re.I)),
    ("A", re.compile(r"\b(?:in|as|how\s+many)\s+(?:amps?|amperes?)\b", re.I)),
    ("C", re.compile(r"\b(?:in|as|how\s+many)\s+(?:coulombs?)\b", re.I)),
    ("N", re.compile(r"\b(?:in|as|how\s+many)\s+(?:newtons?|n)\b(?!\s*[*·]\s*s)", re.I)),
    ("kg", re.compile(r"\b(?:in|as|how\s+many)\s+(?:kilograms?|kg)\b", re.I)),
    ("ohm", re.compile(r"\b(?:in|as|how\s+many)\s+ohms?\b", re.I)),
    ("K", re.compile(r"\b(?:in|as)\s+(?:kelvin|K)\b")),
    ("s", re.compile(r"\b(?:in|as|how\s+many)\s+(?:seconds?|s)\b", re.I)),
    ("h", re.compile(r"\b(?:in|as|how\s+many)\s+(?:hours?|h)\b", re.I)),
    ("m", re.compile(r"\b(?:in|as|how\s+many)\s+(?:meters?|m)\b(?![/^²³])", re.I)),
)

_DEFAULT_VAR_BY_UNIT: dict[str, str] = {
    "kg": "m",
    "m/s^2": "g",
    "m/s": "v",
    "m": "h",
    "s": "t",
    "h": "t",
    "V": "v",
    "ohm": "r",
    "A": "i",
    "C": "q",
    "N": "f",
    "m^2": "a",
    "m^3": "vol",
    "Pa": "p",
    "K": "dt",
    "W": "p",
    "kW": "p",
    "J": "e",
    "F": "c",
    "J/(kg*K)": "c",
}

_ANCHOR_BATCH_CODE = r'''
import json, math, sys

payload = json.loads(sys.stdin.read())
src = payload["source"]
cases = payload["cases"]
ns = {}
exec(compile(src, "<anchor_gate_eval>", "exec"), ns, ns)
fn = ns.get("compute")
if not callable(fn):
    raise RuntimeError("Missing callable compute(operands)")
out = []
for ops in cases:
    val = float(fn(dict(ops)))
    if not math.isfinite(val):
        raise ValueError(f"non_finite:{val!r}")
    out.append(val)
sys.stdout.write(json.dumps({"ok": True, "values": out}))
'''


@dataclass(frozen=True)
class UnitSignature:
    """Canonical SI input/output signature extracted from a coherent gap cluster."""

    input_units: tuple[str, ...]
    output_unit: str
    input_dims: tuple[tuple[int, int, int, int, int], ...]
    output_dim: tuple[int, int, int, int, int]

    def signature_key(self) -> str:
        return f"({','.join(sorted(self.input_units))})->{self.output_unit}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "input_units": list(self.input_units),
            "output_unit": self.output_unit,
            "signature_key": self.signature_key(),
        }


class UnitSignatureExtractor:
    """Extracts sanitized canonical SI unit signatures (never stores raw private words)."""

    def extract_from_query(self, query_text: str) -> dict[str, Any] | None:
        text = str(query_text or "")
        out_unit = ""
        for u_lbl, pat in _OUTPUT_UNIT_PATTERNS:
            if pat.search(text):
                out_unit = u_lbl
                break
        if not out_unit:
            return None

        used: list[tuple[int, int]] = []
        found: list[str] = []
        for u_lbl, pat in _UNIT_SCAN_SPECS:
            for m in pat.finditer(text):
                sp = m.span()
                if any(not (sp[1] <= u0 or sp[0] >= u1) for u0, u1 in used):
                    continue
                used.append(sp)
                found.append(u_lbl)
        if not found:
            return None
        return {"input_units": found, "output_unit": out_unit}

    def extract_from_cluster(
        self,
        items: Sequence[str | Mapping[str, Any] | Any],
        *,
        min_cluster_size: int = 3,
        min_coherence: float = 0.80,
        cluster_coherence: float | None = None,
    ) -> tuple[UnitSignature | None, str]:
        if len(items) < int(min_cluster_size):
            return None, f"cluster_too_small:{len(items)}<{min_cluster_size}"
        if cluster_coherence is not None and float(cluster_coherence) < float(min_coherence):
            return None, f"cluster_coherence_low:{cluster_coherence:.3f}<{min_coherence:.2f}"

        sigs: list[tuple[tuple[str, ...], str]] = []
        for it in items:
            raw_sig: dict[str, Any] | None = None
            if isinstance(it, str):
                raw_sig = self.extract_from_query(it)
            elif isinstance(it, Mapping):
                if isinstance(it.get("unit_signature"), Mapping):
                    raw_sig = dict(it["unit_signature"])
                elif "input_units" in it and "output_unit" in it:
                    raw_sig = dict(it)
            else:
                us = getattr(it, "unit_signature", None)
                if isinstance(us, Mapping):
                    raw_sig = dict(us)
            if raw_sig and raw_sig.get("input_units") and raw_sig.get("output_unit"):
                in_t = tuple(sorted(str(u) for u in raw_sig["input_units"]))
                out_u = str(raw_sig["output_unit"])
                sigs.append((in_t, out_u))

        if len(sigs) < int(min_cluster_size):
            return None, "INCONSISTENT_UNIT_CLUSTER"

        counts = Counter(sigs)
        (top_in, top_out), top_n = counts.most_common(1)[0]
        if (top_n / max(len(items), 1)) < 0.80 or top_n < int(min_cluster_size):
            return None, "INCONSISTENT_UNIT_CLUSTER"

        try:
            in_dims = tuple(SIUnit.parse(u).dims for u in top_in)
            out_dim = SIUnit.parse(top_out).dims
        except ValueError as exc:
            return None, f"unit_parse_error:{exc}"

        return UnitSignature(input_units=top_in, output_unit=top_out, input_dims=in_dims, output_dim=out_dim), "ok"


@dataclass(frozen=True)
class CandidateHypothesis:
    spec_id: str
    formula: str
    input_units: dict[str, str]
    output_unit: str
    description: str = ""
    display_label: str = ""
    exponents: tuple[int, ...] = ()
    from_hook: bool = False


class DimensionalHypothesisSynthesizer:
    """Exact SI base-exponent integer solver in (M, L, T, I, Theta) with bounded optional hook."""

    def _assign_var_names(self, input_units: Sequence[str]) -> dict[str, str]:
        used: dict[str, int] = {}
        out: dict[str, str] = {}
        for u in input_units:
            base = _DEFAULT_VAR_BY_UNIT.get(u, "x")
            if base not in used:
                used[base] = 1
                out[base] = u
            else:
                used[base] += 1
                out[f"{base}{used[base]}"] = u
        return out

    @staticmethod
    def _format_monomial(var_names: Sequence[str], exponents: Sequence[int], scale: float) -> str:
        # Canonical ordering for clean readability (e.g. m * g * h)
        pref = {"m": 0, "g": 1, "h": 2, "v": 3, "r": 4, "t": 5}
        ordered = sorted(zip(var_names, exponents), key=lambda pair: (pref.get(pair[0], 99), pair[0]))
        num_terms: list[str] = []
        den_terms: list[str] = []
        for vn, e in ordered:
            if e > 0:
                num_terms.append(vn if e == 1 else f"{vn} ** {e}")
            elif e < 0:
                ae = -e
                den_terms.append(vn if ae == 1 else f"{vn} ** {ae}")
        expr = " * ".join(num_terms) if num_terms else "1.0"
        if den_terms:
            den_str = " * ".join(den_terms)
            if len(den_terms) > 1:
                den_str = f"({den_str})"
            expr = f"({expr}) / {den_str}" if len(num_terms) > 1 else f"{expr} / {den_str}"
        if abs(scale - 1.0) > 1e-9:
            inv = 1.0 / scale
            if abs(inv - round(inv)) <= 1e-6 and round(inv) >= 2:
                expr = f"({expr}) / {float(round(inv))}"
            else:
                expr = f"{scale:.12g} * ({expr})"
        return expr

    @staticmethod
    def _default_spec_id(unit_sig: UnitSignature) -> str:
        u_set = set(unit_sig.input_units)
        if u_set == {"kg", "m/s^2", "m"} and unit_sig.output_unit == "J":
            return "skill_gravitational_pe"
        if u_set == {"V", "ohm", "h"} and unit_sig.output_unit == "kWh":
            return "skill_ohmic_energy"
        if u_set == {"kg", "m/s"} and unit_sig.output_unit in ("N*s", "kg*m/s"):
            return "skill_momentum"
        if u_set == {"kg", "m/s^2"} and unit_sig.output_unit == "N":
            return "skill_newton_force"
        digest = hashlib.sha256(unit_sig.signature_key().encode("utf-8")).hexdigest()[:8]
        return f"skill_ind_{digest}"

    @staticmethod
    def _default_display_label(spec_id: str) -> str:
        if spec_id == "skill_gravitational_pe":
            return "gravitational potential energy"
        return spec_id.replace("skill_", "").replace("_", " ")

    def synthesize(
        self,
        unit_sig: UnitSignature,
        *,
        proposal_hook: Callable[[dict[str, Any]], str] | None = None,
        max_candidates: int = 4,
    ) -> list[CandidateHypothesis]:
        """Enumerate exact dimensionally valid monomials for `unit_sig` (exponents in [-2..2])."""
        candidates: list[CandidateHypothesis] = []
        in_map = self._assign_var_names(unit_sig.input_units)
        v_names = list(in_map.keys())
        in_si = [SIUnit.parse(in_map[vn]) for vn in v_names]
        out_si = SIUnit.parse(unit_sig.output_unit)
        def_sid = self._default_spec_id(unit_sig)
        def_lbl = self._default_display_label(def_sid)

        # Optional bounded untrusted Path B proposal hook (<= 600 chars)
        if proposal_hook is not None:
            try:
                raw = str(proposal_hook(unit_sig.to_dict()))[:MAX_PROPOSAL_HOOK_CHARS]
                data = json.loads(raw)
                if isinstance(data, Mapping) and data.get("formula"):
                    hk_in = dict(data.get("input_units") or in_map)
                    hk_sid = str(data.get("spec_id") or def_sid)
                    hk_lbl = str(data.get("display_label") or self._default_display_label(hk_sid))
                    candidates.append(
                        CandidateHypothesis(
                            spec_id=hk_sid,
                            formula=str(data["formula"]).strip(),
                            input_units=hk_in,
                            output_unit=str(data.get("output_unit") or unit_sig.output_unit),
                            description=str(data.get("description") or ""),
                            display_label=hk_lbl,
                            from_hook=True,
                        )
                    )
            except Exception:
                pass

        # Exact SI base-exponent solver: exponents in {-2, -1, 0, 1, 2}, preferring all inputs used
        dim_matches: list[tuple[int, int, tuple[int, ...], float]] = []
        n = len(v_names)
        if 1 <= n <= 4:
            for exps in itertools.product((-2, -1, 0, 1, 2), repeat=n):
                if any(e == 0 for e in exps):
                    continue
                acc = [0, 0, 0, 0, 0]
                scale = 1.0
                for e, u_si in zip(exps, in_si):
                    for d_i in range(5):
                        acc[d_i] += e * u_si.dims[d_i]
                    scale *= u_si.scale ** e
                if tuple(acc) == out_si.dims:
                    l1 = sum(abs(e) for e in exps)
                    neg_cnt = sum(1 for e in exps if e < 0)
                    eff_scale = scale / max(out_si.scale, 1e-30)
                    dim_matches.append((l1, neg_cnt, exps, eff_scale))
            dim_matches.sort(key=lambda t: (t[0], t[1], t[2]))

        for _, _, exps, eff_scale in dim_matches[: max(1, int(max_candidates))]:
            form = self._format_monomial(v_names, exps, eff_scale)
            candidates.append(
                CandidateHypothesis(
                    spec_id=def_sid,
                    formula=form,
                    input_units=dict(in_map),
                    output_unit=unit_sig.output_unit,
                    description=f"Auto-induced {def_lbl} ({unit_sig.output_unit}) from SI signature {unit_sig.signature_key()}.",
                    display_label=def_lbl,
                    exponents=exps,
                )
            )
        return candidates[: max(1, int(max_candidates))]


@dataclass(frozen=True)
class AnchorGateResult:
    passed: bool
    classification: str  # "TEACHER_ANCHORED" | "COMPOSITIONALLY_ANCHORED" | "UNANCHORED" | "ANCHOR_MISMATCH"
    anchor_count: int
    max_rel_err: float
    reasons: tuple[str, ...]


class AnchorEvidenceGate:
    """Hard anti-hallucination gate requiring >= 2 independent ground-truth anchors."""

    MIN_ANCHORS: int = 2

    def __init__(self, *, min_anchors: int = 2, rtol: float = 1e-9) -> None:
        self.min_anchors = max(2, int(min_anchors))
        self.rtol = float(rtol)

    def verify(
        self,
        source_code: str,
        anchors: Sequence[Mapping[str, Any]],
        *,
        anchor_source: str = "TEACHER_ANCHORED",
    ) -> AnchorGateResult:
        # Deduplicate distinct operand tuples
        distinct: list[Mapping[str, Any]] = []
        seen: set[tuple[tuple[str, float], ...]] = set()
        for a in anchors:
            ops = {str(k): float(v) for k, v in dict(a["operands"]).items()}
            key = tuple(sorted(ops.items()))
            if key in seen:
                continue
            seen.add(key)
            distinct.append({"operands": ops, "expected": float(a["expected"])})

        if anchor_source not in ("TEACHER_ANCHORED", "COMPOSITIONALLY_ANCHORED") or len(distinct) < self.min_anchors:
            return AnchorGateResult(
                passed=False,
                classification="UNANCHORED",
                anchor_count=len(distinct),
                max_rel_err=float("inf"),
                reasons=(f"insufficient_independent_anchors:{len(distinct)}<{self.min_anchors}",),
            )

        payload = json.dumps({"source": source_code, "cases": [d["operands"] for d in distinct]})
        replay = run_dual_mode_replay(_ANCHOR_BATCH_CODE, payload=payload, timeout=5.0, check_assert_ast=False)
        if not replay.passed:
            return AnchorGateResult(
                passed=False,
                classification="ANCHOR_MISMATCH",
                anchor_count=len(distinct),
                max_rel_err=float("inf"),
                reasons=tuple(replay.reasons) or ("anchor_sandbox_failed",),
            )

        vals = json.loads(replay.stdout).get("values", [])
        if len(vals) != len(distinct):
            return AnchorGateResult(
                passed=False,
                classification="ANCHOR_MISMATCH",
                anchor_count=len(distinct),
                max_rel_err=float("inf"),
                reasons=("anchor_eval_length_mismatch",),
            )

        max_rel = 0.0
        reasons: list[str] = []
        for idx, (got_raw, anc) in enumerate(zip(vals, distinct)):
            got = float(got_raw)
            exp = float(anc["expected"])
            rel = abs(got - exp) / max(abs(exp), 1e-12)
            max_rel = max(max_rel, rel)
            if rel > self.rtol:
                reasons.append(f"anchor_{idx}_mismatch:got={got:.6g},exp={exp:.6g},rel={rel:.3e}")

        if reasons:
            return AnchorGateResult(
                passed=False,
                classification="ANCHOR_MISMATCH",
                anchor_count=len(distinct),
                max_rel_err=float(max_rel),
                reasons=tuple(reasons),
            )
        return AnchorGateResult(
            passed=True,
            classification=anchor_source,
            anchor_count=len(distinct),
            max_rel_err=float(max_rel),
            reasons=(),
        )


class InductionQueueStore:
    """Atomic 0o600 queue store for AWAITING_ANCHOR / READY_FOR_SLEEP induction proposals."""

    def __init__(self, path: str | Path = DEFAULT_INDUCTION_QUEUE_PATH) -> None:
        self.path = Path(path)

    def load(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            items = data.get("proposals", [])
            return [dict(x) for x in items if isinstance(x, Mapping)]
        except (OSError, json.JSONDecodeError):
            return []

    def save(self, proposals: Sequence[Mapping[str, Any]]) -> str:
        payload = {"proposals": [dict(x) for x in proposals]}
        raw = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
        atomic_write_bytes(self.path, raw, mode=0o600)
        return oct(stat.S_IMODE(os.stat(self.path).st_mode))

    def upsert_proposal(
        self,
        *,
        proposal_id: str,
        spec_id: str,
        formula: str,
        input_units: Mapping[str, str],
        output_unit: str,
        signature_key: str,
        display_label: str = "",
        description: str = "",
        task_signatures: Sequence[str] = (),
        status: str = "AWAITING_ANCHOR",
    ) -> dict[str, Any]:
        items = self.load()
        now = datetime.now(timezone.utc).isoformat()
        for idx, it in enumerate(items):
            if it.get("proposal_id") == proposal_id:
                merged = dict(it)
                merged["updated_utc"] = now
                merged["task_signatures"] = sorted(set(merged.get("task_signatures", [])) | set(task_signatures))
                if merged.get("status") not in ("READY_FOR_SLEEP", "PROMOTED"):
                    merged["status"] = status
                items[idx] = merged
                self.save(items)
                return merged

        entry: dict[str, Any] = {
            "proposal_id": str(proposal_id),
            "spec_id": str(spec_id),
            "formula": str(formula),
            "input_units": {str(k): str(v) for k, v in input_units.items()},
            "output_unit": str(output_unit),
            "signature_key": str(signature_key),
            "display_label": str(display_label),
            "description": str(description),
            "anchors": [],
            "anchor_source": "UNANCHORED",
            "status": str(status),
            "task_signatures": sorted(set(str(s) for s in task_signatures)),
            "created_utc": now,
            "updated_utc": now,
        }
        items.append(entry)
        self.save(items)
        return entry

    def add_teacher_anchor(
        self,
        proposal_id: str,
        operands: Mapping[str, float],
        expected: float,
        *,
        added_by: str = "",
        min_anchors: int = 2,
    ) -> dict[str, Any]:
        items = self.load()
        for idx, it in enumerate(items):
            if it.get("proposal_id") != proposal_id:
                continue
            in_keys = set(dict(it.get("input_units", {})).keys())
            got_keys = set(str(k) for k in operands.keys())
            if got_keys != in_keys:
                raise ValueError(f"Expected operand keys {sorted(in_keys)}, got {sorted(got_keys)}")
            fval = float(expected)
            if not math.isfinite(fval):
                raise ValueError("Expected anchor value must be finite")
            norm_ops = {str(k): float(operands[k]) for k in sorted(in_keys)}
            anchors = list(it.get("anchors", []))
            if not any(a.get("operands") == norm_ops for a in anchors):
                anchors.append(
                    {
                        "operands": norm_ops,
                        "expected": fval,
                        "added_by": str(added_by),
                        "ts": datetime.now(timezone.utc).isoformat(),
                    }
                )
            it["anchors"] = anchors
            it["anchor_source"] = "TEACHER_ANCHORED"
            it["status"] = "READY_FOR_SLEEP" if len(anchors) >= int(min_anchors) else "AWAITING_ANCHOR"
            it["updated_utc"] = datetime.now(timezone.utc).isoformat()
            items[idx] = it
            self.save(items)
            return dict(it)
        raise KeyError(f"Proposal not found: {proposal_id!r}")

    def list_pending(self) -> list[dict[str, Any]]:
        return [it for it in self.load() if it.get("status") in ("AWAITING_ANCHOR", "READY_FOR_SLEEP")]

    def get_ready_proposals(self) -> list[dict[str, Any]]:
        return [it for it in self.load() if it.get("status") == "READY_FOR_SLEEP"]

    def mark_status(self, proposal_id: str, status: str) -> bool:
        items = self.load()
        changed = False
        for it in items:
            if it.get("proposal_id") == proposal_id:
                it["status"] = str(status)
                it["updated_utc"] = datetime.now(timezone.utc).isoformat()
                changed = True
                break
        if changed:
            self.save(items)
        return changed


def parse_anchor_command(arg: str) -> tuple[str, dict[str, float], float]:
    """Parse `!anchor <proposal_id> | <k1=v1, k2=v2 => expected>`."""
    parts = [p.strip() for p in str(arg).split("|")]
    if len(parts) != 2:
        raise ValueError("Usage: `!anchor <proposal_id> | <k1=v1, k2=v2 => expected>`")
    pid, anc_raw = parts
    if not pid or "=>" not in anc_raw:
        raise ValueError("Usage: `!anchor <proposal_id> | <k1=v1, k2=v2 => expected>`")
    ops_raw, exp_raw = [x.strip() for x in anc_raw.split("=>", 1)]
    ops: dict[str, float] = {}
    for pair in ops_raw.split(","):
        if "=" not in pair:
            raise ValueError(f"Expected key=value in anchor, got {pair!r}")
        k, v = [x.strip() for x in pair.split("=", 1)]
        ops[k] = float(v)
    return pid, ops, float(exp_raw)


class AutoInductionEngine:
    """Orchestrates the 6-gate zero-trust autonomous induction gauntlet."""

    def __init__(
        self,
        *,
        extractor: UnitSignatureExtractor | None = None,
        synthesizer: DimensionalHypothesisSynthesizer | None = None,
        anchor_gate: AnchorEvidenceGate | None = None,
        induction_engine: SkillInductionEngine | None = None,
        queue_store: InductionQueueStore | None = None,
    ) -> None:
        self.extractor = extractor or UnitSignatureExtractor()
        self.synthesizer = synthesizer or DimensionalHypothesisSynthesizer()
        self.anchor_gate = anchor_gate or AnchorEvidenceGate()
        self.induction_engine = induction_engine or SkillInductionEngine()
        self.queue_store = queue_store or InductionQueueStore()

    def _certify_candidate(
        self,
        hyp: CandidateHypothesis,
        anchors: Sequence[Mapping[str, Any]],
        anchor_source: str,
        *,
        existing_anchors: Mapping[str, Any] | None = None,
        candidate_anchor: Any | None = None,
        seed: int = 42,
    ) -> dict[str, Any]:
        src = formula_to_compute_source(hyp.formula, list(hyp.input_units.keys()))

        # Gate 1: DimensionalVerifier
        dim_res = DimensionalVerifier().verify_expression(src, hyp.input_units, hyp.output_unit)
        if not dim_res.passed:
            return {"decision": "REJECTED", "stage": "dimensional", "fail_reasons": list(dim_res.reasons), "module": None}

        # Gate 2: AnchorEvidenceGate (>= 2 independent anchors, rtol <= 1e-9)
        ag_res = self.anchor_gate.verify(src, anchors, anchor_source=anchor_source)
        if not ag_res.passed:
            return {
                "decision": "REJECTED",
                "stage": "anchor_gate",
                "classification": ag_res.classification,
                "fail_reasons": list(ag_res.reasons),
                "module": None,
            }

        # Gates 3–6 via SkillInductionEngine (Metamorphic + 2x-4x OOD + Mutation 10/10 + Dual-O + Auditor 5x-10x/cone)
        spec_preview = InducedSkillSpec.create(
            spec_id=hyp.spec_id,
            formula=hyp.formula,
            input_units=hyp.input_units,
            output_unit=hyp.output_unit,
            reference_anchors=anchors,
            description=hyp.description or None,
            display_label=hyp.display_label or None,
        )
        res = self.induction_engine.induce(
            spec_id=spec_preview.spec_id,
            formula=spec_preview.formula,
            input_units=spec_preview.input_units,
            output_unit=spec_preview.output_unit,
            reference_anchors=anchors,
            description=spec_preview.description,
            candidate_source=src,
            existing_anchors=existing_anchors,
            candidate_anchor=candidate_anchor,
            seed=seed,
        )
        if res.get("decision") == "CERTIFIED" and res.get("module") is not None:
            # Attach display_label onto the certified module's spec for natural prose templates
            cert_dict = res.get("audit_certificate")
            from helion.novus_skill_induction import InducedSkillModule

            mod = InducedSkillModule(spec=spec_preview, source_code=src, audit_certificate=cert_dict)
            res["module"] = mod
            res["anchor_source"] = anchor_source
            res["anchor_count"] = ag_res.anchor_count
            res["anchor_max_rel_err"] = ag_res.max_rel_err
        return res

    def run_on_cluster(
        self,
        cluster_items: Sequence[str | Mapping[str, Any] | Any],
        *,
        cluster_coherence: float | None = None,
        skill_registry: Any | None = None,
        teacher_anchors: Sequence[Mapping[str, Any]] | None = None,
        task_signatures: Sequence[str] = (),
        proposal_hook: Callable[[dict[str, Any]], str] | None = None,
        existing_anchors: Mapping[str, Any] | None = None,
        candidate_anchor: Any | None = None,
        seed: int = 42,
        min_cluster_size: int = 3,
        min_coherence: float = 0.80,
    ) -> dict[str, Any]:
        """Run cluster unit extraction -> hypothesis synthesis -> epistemic anchor gating -> 6-gate audit."""
        unit_sig, reason = self.extractor.extract_from_cluster(
            cluster_items,
            min_cluster_size=min_cluster_size,
            min_coherence=min_coherence,
            cluster_coherence=cluster_coherence,
        )
        if unit_sig is None:
            return {"decision": "REJECTED", "stage": "unit_signature", "fail_reasons": [reason], "weight_drift": 0.0}

        hyps = self.synthesizer.synthesize(unit_sig, proposal_hook=proposal_hook)
        if not hyps:
            return {
                "decision": "REJECTED",
                "stage": "dimensional_synthesis",
                "fail_reasons": [f"no_valid_monomial:{unit_sig.signature_key()}"],
                "weight_drift": 0.0,
            }

        prover = CompositionalAnchorProver(skill_registry) if skill_registry is not None else None
        last_reject: dict[str, Any] | None = None

        for hyp in hyps:
            anchors: list[Mapping[str, Any]] = []
            anchor_source = "UNANCHORED"
            if teacher_anchors and len(teacher_anchors) >= self.anchor_gate.min_anchors:
                anchors = list(teacher_anchors)
                anchor_source = "TEACHER_ANCHORED"
            elif prover is not None:
                comp = prover.derive_anchors(
                    hyp.spec_id,
                    hyp.input_units,
                    hyp.output_unit,
                    candidate_source=formula_to_compute_source(hyp.formula, list(hyp.input_units.keys())),
                    n_probes=3,
                    seed=seed,
                )
                if comp.passed and len(comp.anchors) >= self.anchor_gate.min_anchors:
                    anchors = list(comp.anchors)
                    anchor_source = "COMPOSITIONALLY_ANCHORED"

            if anchor_source == "UNANCHORED":
                continue

            res = self._certify_candidate(
                hyp,
                anchors,
                anchor_source,
                existing_anchors=existing_anchors,
                candidate_anchor=candidate_anchor,
                seed=seed,
            )
            if res.get("decision") == "CERTIFIED":
                return res
            last_reject = res

        # If teacher anchors were supplied but every hypothesis mismatched -> hard REJECT (do not quarantine!)
        if teacher_anchors and len(teacher_anchors) >= self.anchor_gate.min_anchors and last_reject is not None:
            return last_reject

        # No independent anchors exist -> fail-closed quarantine (AWAITING_ANCHOR, 0.0 weight drift)
        lead = hyps[0]
        pid = lead.spec_id
        entry = self.queue_store.upsert_proposal(
            proposal_id=pid,
            spec_id=lead.spec_id,
            formula=lead.formula,
            input_units=lead.input_units,
            output_unit=lead.output_unit,
            signature_key=unit_sig.signature_key(),
            display_label=lead.display_label,
            description=lead.description,
            task_signatures=task_signatures,
            status="AWAITING_ANCHOR",
        )
        return {
            "decision": "AWAITING_ANCHOR",
            "stage": "anchor_gate",
            "classification": "UNANCHORED",
            "proposal_id": entry["proposal_id"],
            "spec_id": entry["spec_id"],
            "formula": entry["formula"],
            "signature_key": entry["signature_key"],
            "anchor_count": len(entry.get("anchors", [])),
            "weight_drift": 0.0,
            "module": None,
        }

    def run_on_queued_proposal(
        self,
        proposal: Mapping[str, Any],
        *,
        existing_anchors: Mapping[str, Any] | None = None,
        candidate_anchor: Any | None = None,
        seed: int = 42,
    ) -> dict[str, Any]:
        """Certify a READY_FOR_SLEEP teacher-anchored queued proposal through all 6 gates."""
        hyp = CandidateHypothesis(
            spec_id=str(proposal["spec_id"]),
            formula=str(proposal["formula"]),
            input_units={str(k): str(v) for k, v in dict(proposal["input_units"]).items()},
            output_unit=str(proposal["output_unit"]),
            description=str(proposal.get("description", "")),
            display_label=str(proposal.get("display_label", "")),
        )
        anchors = list(proposal.get("anchors", []))
        anchor_source = str(proposal.get("anchor_source", "TEACHER_ANCHORED"))
        return self._certify_candidate(
            hyp,
            anchors,
            anchor_source,
            existing_anchors=existing_anchors,
            candidate_anchor=candidate_anchor,
            seed=seed,
        )
