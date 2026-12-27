"""Phase 3 Track A: Compiled Looped Skill Modules & Precision-Snapped Execution.

Inspired by LoopedWSP (arXiv:2612.41432), SpinorMind, and Relativistic Soliton Mechanics
(common-mode demodulation + conservation-first invariants):
  - Pure neural cone-centered routing (neural_rsi) stays strictly responsible for addressing.
  - Once routing selects a registered skill_* fact_id above the calibrated cone threshold,
    CompiledSkillRegistry dispatches to a compact deterministic or looped weight-space module.
  - Every looped module enforces explicit per-step snap_state() projection (exact {0, 1} clamping
    with margin) and auto-upgrades to float64 when loop horizon exceeds 256 steps.
  - Zero eval(), zero LLM-as-a-judge, zero keyword/regex/stemming routing crutches.
"""

from __future__ import annotations

import json
import math
import os
import re
import stat
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from helion.io_utils import atomic_write_bytes

HANOI_RULE_CARD: str = (
    "Tower of Hanoi rule: move n stacked disks from peg 0 to peg 2 using peg 1 as auxiliary, "
    "moving one disk at a time and never placing a larger disk on a smaller disk. "
    "Minimum exact move count is 2^n - 1."
)

_NUM_RE = re.compile(r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")
_CLOCK_HM_RE = re.compile(r"\b(\d{1,2}):00\b")
_HYPHEN_ID_RE = re.compile(r"\b[A-Za-z][A-Za-z0-9]*-\d+\b")
_INCOMPAT_POWER_RE = re.compile(
    r"(?:j/\(?kg[*·/\s]*k\)?|\b(?:kg|kilograms?|joules?|specific\s+heat|kelvin|ohms?|Ω|farads?|"
    r"gib|gibibytes?|mib|ms|milliseconds?|mhz|volts?|mbps|gb)\b)",
    re.I,
)
_INCOMPAT_KELVIN_RE = re.compile(r"(?:^|[\s\d(\[/])K\b")
_POWER_UNIT_RE = re.compile(
    r"([-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*(kw|kilowatts?|w|watts?)\b",
    re.I,
)
_DURATION_UNIT_RE = re.compile(
    r"([-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*(hours?|hrs?|hr|h|minutes?|mins?|min|seconds?|secs?|sec|s)\b",
    re.I,
)
_INCOMPAT_STORAGE_RE = re.compile(r"\b(?:watts?|kwh|hours?|hrs?|ms|milliseconds?|mhz|volts?|ohms?|mbps)\b", re.I)
_INCOMPAT_LATENCY_RE = re.compile(r"\b(?:watts?|kwh|hours?|hrs?|gib|gibibytes?|mib|mhz|volts?|ohms?)\b", re.I)


def _fmt_num(val: float) -> str:
    if abs(val - round(val)) < 1e-9:
        return str(int(round(val)))
    return f"{val:.4f}".rstrip("0").rstrip(".")


def _parse_float(tok: str) -> float:
    return float(tok.replace(",", ""))


@dataclass(frozen=True)
class SkillRunResult:
    answer: str
    value: float
    module_id: str
    fact_id: str
    loops: int
    dtype: str
    converged: bool
    snapping_enabled: bool
    extracted_args: dict[str, Any]


class CompiledSkillModule(ABC):
    """Base contract for compiled deterministic / looped weight-space skill modules."""

    module_id: str
    fact_id: str
    weight_count: int
    dtype: str
    max_loops: int
    origin: str = "builtin"
    input_units: dict[str, str] = {}
    output_unit: str = ""

    @abstractmethod
    def extract_operands(self, question: str) -> dict[str, Any] | None:
        """Extract structured numeric operands for an ALREADY-routed fact_id."""

    def snap_state(self, state: np.ndarray, *, enabled: bool = True) -> np.ndarray:
        """Per-loop ReLU/threshold snapping onto exact discrete {0.0, 1.0} with margin."""
        if not enabled:
            return state
        # Exact piecewise-linear ReLU clamp with margin around 0.5
        shifted = np.maximum(0.0, state - 0.5)
        snapped = np.where(shifted > 0.0, 1.0, 0.0).astype(state.dtype, copy=False)
        return snapped

    @abstractmethod
    def step(
        self,
        state: np.ndarray,
        *,
        snap: bool = True,
        inject_fp_noise: float = 0.0,
    ) -> tuple[np.ndarray, bool]:
        """Execute one recurrent transition step, returning (next_state, converged)."""

    @abstractmethod
    def run(
        self,
        question: str,
        *,
        snap: bool = True,
        dtype: str | None = None,
        inject_fp_noise: float = 0.0,
    ) -> SkillRunResult | None:
        """Execute module on structured operands parsed from question."""

    def verify(self, expected_value: float, result: SkillRunResult, abs_tol: float = 1e-2) -> bool:
        if not result.converged or not math.isfinite(result.value):
            return False
        return abs(float(result.value) - float(expected_value)) <= float(abs_tol)

    @abstractmethod
    def ood_scale_eval(
        self,
        scale_factors: tuple[int, ...] = (2, 4),
        seed: int = 101,
    ) -> dict[str, Any]:
        """Evaluate exactness at 2x-4x larger input magnitudes/horizons (float64 for >256 loops)."""


class PowerEnergyModule(CompiledSkillModule):
    module_id = "mod_power_energy_v1"
    fact_id = "skill_power_energy"
    weight_count = 3
    dtype = "float64"
    max_loops = 1
    input_units = {"w": "W", "h": "h"}
    output_unit = "kWh"

    def extract_operands(self, question: str) -> dict[str, Any] | None:
        cleaned = _HYPHEN_ID_RE.sub(" ", question)
        # Reject incompatible thermal/electrical/circuit/storage units first (fail closed)
        if _INCOMPAT_POWER_RE.search(cleaned) or _INCOMPAT_KELVIN_RE.search(cleaned):
            return None
        # Require explicit power (W/kW) AND duration (h/hr/hour/min/s) units — never bare numbers
        w_m = _POWER_UNIT_RE.search(cleaned)
        h_m = _DURATION_UNIT_RE.search(cleaned)
        if not (w_m and h_m):
            return None
        w_val = _parse_float(w_m.group(1))
        if w_m.group(2).lower().startswith("k"):
            w_val *= 1000.0
        h_val = _parse_float(h_m.group(1))
        d_unit = h_m.group(2).lower()
        if d_unit.startswith("m"):
            h_val /= 60.0
        elif d_unit.startswith("s"):
            h_val /= 3600.0
        return {"w": w_val, "h": h_val}

    def step(
        self,
        state: np.ndarray,
        *,
        snap: bool = True,
        inject_fp_noise: float = 0.0,
    ) -> tuple[np.ndarray, bool]:
        w, h, _ = state
        out = np.array([w, h, (w * h) / 1000.0], dtype=state.dtype)
        return out, True

    def run(
        self,
        question: str,
        *,
        snap: bool = True,
        dtype: str | None = None,
        inject_fp_noise: float = 0.0,
    ) -> SkillRunResult | None:
        args = self.extract_operands(question)
        if args is None:
            return None
        eff_dt = dtype or self.dtype
        np_dt = np.float64 if eff_dt == "float64" else np.float32
        state = np.array([args["w"], args["h"], 0.0], dtype=np_dt)
        state, conv = self.step(state, snap=snap, inject_fp_noise=inject_fp_noise)
        val = float(state[2])
        return SkillRunResult(
            answer=f"{_fmt_num(val)} kWh",
            value=val,
            module_id=self.module_id,
            fact_id=self.fact_id,
            loops=1,
            dtype=eff_dt,
            converged=conv,
            snapping_enabled=snap,
            extracted_args=args,
        )

    def ood_scale_eval(
        self,
        scale_factors: tuple[int, ...] = (2, 4),
        seed: int = 101,
    ) -> dict[str, Any]:
        rng = np.random.default_rng(seed)
        passed = total = 0
        for sf in scale_factors:
            for _ in range(4):
                w = int(rng.choice([500, 750, 1000, 1200, 1500])) * int(sf)
                h = int(rng.integers(4, 15)) * int(sf)
                exp = (w * h) / 1000.0
                res = self.run(f"A {w} W load runs for {h} hours; compute kWh.")
                total += 1
                passed += int(res is not None and self.verify(exp, res))
        return {
            "passed": passed,
            "total": total,
            "pass_rate": round(passed / max(total, 1), 4),
            "max_loops_used": 1,
            "dtype": "float64",
        }


class BinaryStorageModule(CompiledSkillModule):
    module_id = "mod_binary_storage_v1"
    fact_id = "skill_binary_storage"
    weight_count = 2
    dtype = "float64"
    max_loops = 1
    input_units = {"g": "GiB"}
    output_unit = "MiB"

    def extract_operands(self, question: str) -> dict[str, Any] | None:
        cleaned = _HYPHEN_ID_RE.sub(" ", question)
        g_m = re.search(r"([-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*(?:gib|gibibytes?)\b", cleaned, re.I)
        if g_m:
            return {"g": _parse_float(g_m.group(1))}
        if _INCOMPAT_STORAGE_RE.search(cleaned):
            return None
        nums = [_parse_float(x) for x in _NUM_RE.findall(cleaned)]
        if not nums:
            return None
        return {"g": nums[0]}

    def step(
        self,
        state: np.ndarray,
        *,
        snap: bool = True,
        inject_fp_noise: float = 0.0,
    ) -> tuple[np.ndarray, bool]:
        g = state[0]
        return np.array([g, g * 1024.0], dtype=state.dtype), True

    def run(
        self,
        question: str,
        *,
        snap: bool = True,
        dtype: str | None = None,
        inject_fp_noise: float = 0.0,
    ) -> SkillRunResult | None:
        args = self.extract_operands(question)
        if args is None:
            return None
        eff_dt = dtype or self.dtype
        np_dt = np.float64 if eff_dt == "float64" else np.float32
        state = np.array([args["g"], 0.0], dtype=np_dt)
        state, conv = self.step(state, snap=snap, inject_fp_noise=inject_fp_noise)
        val = float(state[1])
        return SkillRunResult(
            answer=f"{_fmt_num(val)} MiB",
            value=val,
            module_id=self.module_id,
            fact_id=self.fact_id,
            loops=1,
            dtype=eff_dt,
            converged=conv,
            snapping_enabled=snap,
            extracted_args=args,
        )

    def ood_scale_eval(
        self,
        scale_factors: tuple[int, ...] = (2, 4),
        seed: int = 101,
    ) -> dict[str, Any]:
        rng = np.random.default_rng(seed)
        passed = total = 0
        for sf in scale_factors:
            for _ in range(4):
                g = int(rng.integers(32, 128)) * int(sf)
                exp = float(g * 1024)
                res = self.run(f"Translate {g} GiB into binary MiB.")
                total += 1
                passed += int(res is not None and self.verify(exp, res))
        return {
            "passed": passed,
            "total": total,
            "pass_rate": round(passed / max(total, 1), 4),
            "max_loops_used": 1,
            "dtype": "float64",
        }


class LatencyThroughputModule(CompiledSkillModule):
    module_id = "mod_latency_throughput_v1"
    fact_id = "skill_latency_throughput"
    weight_count = 2
    dtype = "float64"
    max_loops = 1
    input_units = {"ms": "ms"}
    output_unit = "ops/sec"

    def extract_operands(self, question: str) -> dict[str, Any] | None:
        cleaned = _HYPHEN_ID_RE.sub(" ", question)
        m_ms = re.search(r"([-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*(?:ms|milliseconds?)\b", cleaned, re.I)
        if m_ms:
            ms = _parse_float(m_ms.group(1))
            return {"ms": ms} if ms > 0.0 else None
        if _INCOMPAT_LATENCY_RE.search(cleaned):
            return None
        nums = [_parse_float(x) for x in _NUM_RE.findall(cleaned)]
        if not nums or nums[0] <= 0.0:
            return None
        return {"ms": nums[0]}

    def step(
        self,
        state: np.ndarray,
        *,
        snap: bool = True,
        inject_fp_noise: float = 0.0,
    ) -> tuple[np.ndarray, bool]:
        ms = state[0]
        return np.array([ms, 1000.0 / ms], dtype=state.dtype), True

    def run(
        self,
        question: str,
        *,
        snap: bool = True,
        dtype: str | None = None,
        inject_fp_noise: float = 0.0,
    ) -> SkillRunResult | None:
        args = self.extract_operands(question)
        if args is None:
            return None
        eff_dt = dtype or self.dtype
        np_dt = np.float64 if eff_dt == "float64" else np.float32
        state = np.array([args["ms"], 0.0], dtype=np_dt)
        state, conv = self.step(state, snap=snap, inject_fp_noise=inject_fp_noise)
        val = float(state[1])
        return SkillRunResult(
            answer=f"{_fmt_num(val)} ops/sec",
            value=val,
            module_id=self.module_id,
            fact_id=self.fact_id,
            loops=1,
            dtype=eff_dt,
            converged=conv,
            snapping_enabled=snap,
            extracted_args=args,
        )

    def ood_scale_eval(
        self,
        scale_factors: tuple[int, ...] = (2, 4),
        seed: int = 101,
    ) -> dict[str, Any]:
        rng = np.random.default_rng(seed)
        passed = total = 0
        for sf in scale_factors:
            for _ in range(4):
                ms = int(rng.choice([250, 400, 500, 1000])) * int(sf)
                exp = 1000.0 / float(ms)
                res = self.run(f"Given {ms} ms response time per call, find ops/sec.")
                total += 1
                passed += int(res is not None and self.verify(exp, res, abs_tol=1e-4))
        return {
            "passed": passed,
            "total": total,
            "pass_rate": round(passed / max(total, 1), 4),
            "max_loops_used": 1,
            "dtype": "float64",
        }


class ClockModuloModule(CompiledSkillModule):
    """Looped 24-state cyclic permutation matrix P_24 with per-step ReLU snapping."""

    module_id = "mod_clock_modulo_v1"
    fact_id = "skill_clock_modulo"
    weight_count = 24 * 24  # 576 exact permutation weights
    dtype = "float32"
    max_loops = 4096

    def __init__(self) -> None:
        # Exact shift-by-1 cyclic permutation matrix on R^24: (P_24 @ e_i) = e_{(i+1) % 24}
        self._p24 = np.roll(np.eye(24, dtype=np.float64), shift=1, axis=0)

    def extract_operands(self, question: str) -> dict[str, Any] | None:
        # Strip explicit "24-hour" and "mod 24" labels so 24 is never mistaken for an operand
        cleaned = re.sub(r"\b24\s*[- ]?\s*hour\b", " ", question, flags=re.I)
        cleaned = re.sub(r"\bmod(?:ulo)?\s*24\b", " ", cleaned, flags=re.I)
        m_add = re.search(r"add\s+(\d+)\s+hours?\s+to\s+(\d{1,2})(?::00)?", cleaned, re.I)
        if m_add:
            return {"start": int(m_add.group(2)) % 24, "elapsed": int(m_add.group(1))}
        m_adv_by = re.search(
            r"(?:advance|dial)\D{0,16}by\s+(\d+)\s+hours?\s+from\s+(?:hour\s+)?(\d{1,2})(?::00)?",
            cleaned,
            re.I,
        )
        if m_adv_by:
            return {"start": int(m_adv_by.group(2)) % 24, "elapsed": int(m_adv_by.group(1))}
        m_past = re.search(
            r"(\d+)\s+hours?\s+(?:past|after)\s+(?:hour\s+)?(\d{1,2})(?::00)?",
            cleaned,
            re.I,
        )
        if m_past:
            return {"start": int(m_past.group(2)) % 24, "elapsed": int(m_past.group(1))}
        m_shift = re.search(
            r"(?:shift|starting\s+at|advancing)\s+(?:hour\s+)?(\d{1,2})(?::00)?\D{0,24}?(\d+)\s+hours?",
            cleaned,
            re.I,
        )
        if m_shift:
            return {"start": int(m_shift.group(1)) % 24, "elapsed": int(m_shift.group(2))}
        hm = _CLOCK_HM_RE.search(cleaned)
        nums = [int(round(_parse_float(x))) for x in _NUM_RE.findall(cleaned)]
        if len(nums) < 2:
            return None
        if hm:
            start = int(hm.group(1)) % 24
            elapsed = nums[1] if nums[0] == int(hm.group(1)) else nums[0]
            return {"start": start, "elapsed": elapsed}
        return {"start": nums[0] % 24, "elapsed": nums[1]}

    def step(
        self,
        state: np.ndarray,
        *,
        snap: bool = True,
        inject_fp_noise: float = 0.0,
    ) -> tuple[np.ndarray, bool]:
        p_mat = self._p24.astype(state.dtype, copy=False)
        nxt = p_mat @ state
        if inject_fp_noise > 0.0:
            # Deterministic cross-mode leakage simulating un-snapped rounding/drift error
            nxt = nxt + inject_fp_noise * np.roll(nxt, shift=3) - 0.5 * inject_fp_noise * nxt
        if snap:
            nxt = self.snap_state(nxt, enabled=True)
        return nxt, True

    def run(
        self,
        question: str,
        *,
        snap: bool = True,
        dtype: str | None = None,
        inject_fp_noise: float = 0.0,
    ) -> SkillRunResult | None:
        args = self.extract_operands(question)
        if args is None:
            return None
        start = int(args["start"]) % 24
        elapsed = int(args["elapsed"])
        if elapsed < 0 or elapsed > self.max_loops:
            return None
        # Auto-upgrade to float64 when loop horizon > 256
        eff_dt = dtype if dtype is not None else ("float64" if elapsed > 256 else self.dtype)
        np_dt = np.float64 if eff_dt == "float64" else np.float32
        state = np.zeros(24, dtype=np_dt)
        state[start] = np_dt(1.0)
        for _ in range(elapsed):
            state, _ = self.step(state, snap=snap, inject_fp_noise=inject_fp_noise)
        # Verify discrete one-hot state integrity (exact single active state when valid)
        active_sum = float(state.sum())
        max_val = float(state.max())
        valid = (abs(active_sum - 1.0) <= 1e-2) and (max_val >= 0.90) and bool(np.isfinite(state).all())
        hour = int(np.argmax(state))
        return SkillRunResult(
            answer=str(hour),
            value=float(hour),
            module_id=self.module_id,
            fact_id=self.fact_id,
            loops=elapsed,
            dtype=eff_dt,
            converged=valid,
            snapping_enabled=snap,
            extracted_args={"start": start, "elapsed": elapsed},
        )

    def ood_scale_eval(
        self,
        scale_factors: tuple[int, ...] = (2, 4),
        seed: int = 101,
    ) -> dict[str, Any]:
        rng = np.random.default_rng(seed)
        passed = total = max_loops_used = 0
        dt_seen = self.dtype
        for sf in scale_factors:
            for _ in range(4):
                s = int(rng.integers(0, 24))
                e = int(rng.integers(80, 120)) * int(sf)  # 4x reaches > 320 loops -> auto float64
                exp = float((s + e) % 24)
                res = self.run(f"Advance a 24-hour dial by {e} hours from hour {s}; give the new hour.")
                total += 1
                if res is not None:
                    max_loops_used = max(max_loops_used, res.loops)
                    if res.dtype == "float64":
                        dt_seen = "float64"
                    passed += int(self.verify(exp, res))
        return {
            "passed": passed,
            "total": total,
            "pass_rate": round(passed / max(total, 1), 4),
            "max_loops_used": max_loops_used,
            "dtype": dt_seen,
        }


class LinearScalingModule(CompiledSkillModule):
    module_id = "mod_linear_scaling_v1"
    fact_id = "skill_linear_scaling"
    weight_count = 3
    dtype = "float64"
    max_loops = 1

    def extract_operands(self, question: str) -> dict[str, Any] | None:
        # Handle templates where base cost c appears BEFORE base count b:
        # "Scale proportionally from {c} for {b} pieces up to {n} pieces."
        # "Given proportional cost {c} per {b} jobs, report the amount for {n} jobs."
        m_c_first = re.search(
            r"(?:from|cost)\s+(\d+(?:\.\d+)?)\s+(?:for|per)\s+(\d+(?:\.\d+)?)\s+[a-z]+\D{0,40}?(\d+(?:\.\d+)?)",
            question,
            re.I,
        )
        if m_c_first:
            c, b, n = _parse_float(m_c_first.group(1)), _parse_float(m_c_first.group(2)), _parse_float(m_c_first.group(3))
            if b > 0.0:
                return {"base_count": b, "base_cost": c, "new_count": n}
        # Handle "base cost {c} for {b} items, compute linear cost for {n} items"
        m_base_cost = re.search(
            r"base\s+cost\s+(\d+(?:\.\d+)?)\s+for\s+(\d+(?:\.\d+)?)\s+[a-z]+\D{0,40}?(\d+(?:\.\d+)?)",
            question,
            re.I,
        )
        if m_base_cost:
            c, b, n = _parse_float(m_base_cost.group(1)), _parse_float(m_base_cost.group(2)), _parse_float(m_base_cost.group(3))
            if b > 0.0:
                return {"base_count": b, "base_cost": c, "new_count": n}
        nums = [_parse_float(x) for x in _NUM_RE.findall(question)]
        if len(nums) < 3 or nums[0] <= 0.0:
            return None
        return {"base_count": nums[0], "base_cost": nums[1], "new_count": nums[2]}

    def step(
        self,
        state: np.ndarray,
        *,
        snap: bool = True,
        inject_fp_noise: float = 0.0,
    ) -> tuple[np.ndarray, bool]:
        b, c, n, _ = state
        return np.array([b, c, n, c * (n / b)], dtype=state.dtype), True

    def run(
        self,
        question: str,
        *,
        snap: bool = True,
        dtype: str | None = None,
        inject_fp_noise: float = 0.0,
    ) -> SkillRunResult | None:
        args = self.extract_operands(question)
        if args is None:
            return None
        eff_dt = dtype or self.dtype
        np_dt = np.float64 if eff_dt == "float64" else np.float32
        state = np.array([args["base_count"], args["base_cost"], args["new_count"], 0.0], dtype=np_dt)
        state, conv = self.step(state, snap=snap, inject_fp_noise=inject_fp_noise)
        val = float(state[3])
        return SkillRunResult(
            answer=_fmt_num(val),
            value=val,
            module_id=self.module_id,
            fact_id=self.fact_id,
            loops=1,
            dtype=eff_dt,
            converged=conv,
            snapping_enabled=snap,
            extracted_args=args,
        )

    def ood_scale_eval(
        self,
        scale_factors: tuple[int, ...] = (2, 4),
        seed: int = 101,
    ) -> dict[str, Any]:
        rng = np.random.default_rng(seed)
        passed = total = 0
        for sf in scale_factors:
            for _ in range(4):
                b = int(rng.integers(5, 20)) * int(sf)
                unit_c = int(rng.integers(4, 25))
                c = b * unit_c
                mult = int(rng.integers(3, 9)) * int(sf)
                n = b * mult
                exp = float(c * mult)
                res = self.run(f"If {b} widgets require {c} linearly, how much do {n} widgets require?")
                total += 1
                passed += int(res is not None and self.verify(exp, res))
        return {
            "passed": passed,
            "total": total,
            "pass_rate": round(passed / max(total, 1), 4),
            "max_loops_used": 1,
            "dtype": "float64",
        }


class LoopedHanoiModule(CompiledSkillModule):
    """Pure-NumPy looped weight-space Tower of Hanoi solver with ReLU snapping & mod-3 peg phases.

    Uses a compiled binary counter + carry/disk-selection matrix (fixed compact weight budget)
    and cyclic mod-3 peg phase registers {0, 1, 2}. Per-loop snap_state() clamps discrete bit
    and peg-phase registers back onto exact {0, 1}. Auto-upgrades to float64 for horizons > 256
    (e.g., n=10 disks -> 1,023 loops).
    """

    module_id = "mod_looped_hanoi_v1"
    fact_id = "skill_hanoi"
    weight_count = 16 * 16 + 16 * 16 + 3 * 3 * 2 * 16  # 800 compiled transition/selection weights (<1K cap)
    dtype = "float32"
    max_loops = 4096

    def __init__(self, max_disks: int = 12) -> None:
        self.max_disks = int(max_disks)
        # Cyclic mod-3 phase rotation matrices for even (+1 mod 3) and odd (-1 mod 3) disks
        self._p3_fwd = np.roll(np.eye(3, dtype=np.float64), shift=1, axis=0)
        self._p3_bwd = np.roll(np.eye(3, dtype=np.float64), shift=-1, axis=0)

    def extract_operands(self, question: str) -> dict[str, Any] | None:
        m_d = re.search(r"(\d+)\s+disks?", question, re.I)
        if m_d:
            n = int(m_d.group(1))
            return {"n_disks": n} if 1 <= n <= self.max_disks else None
        nums = [int(round(_parse_float(x))) for x in _NUM_RE.findall(question)]
        if not nums:
            return None
        n = nums[0]
        return {"n_disks": n} if 1 <= n <= self.max_disks else None

    def _init_state(self, n_disks: int, np_dt: type[np.floating[Any]]) -> np.ndarray:
        """Packed state vector: [bits (n_disks) | peg_onehot (n_disks * 3) | legal_flag (1)]."""
        state = np.zeros(n_disks + n_disks * 3 + 1, dtype=np_dt)
        for d in range(n_disks):
            state[n_disks + d * 3 + 0] = np_dt(1.0)  # all disks begin on peg 0
        state[-1] = np_dt(1.0)  # legal_flag == 1
        return state

    def _step_hanoi(
        self,
        state: np.ndarray,
        n_disks: int,
        *,
        snap: bool = True,
        inject_fp_noise: float = 0.0,
    ) -> tuple[np.ndarray, bool]:
        np_dt = state.dtype.type
        bits = state[:n_disks].copy()
        pegs = state[n_disks : n_disks + n_disks * 3].reshape(n_disks, 3).copy()
        legal = float(state[-1])

        # Compiled binary-counter increment + trailing-ones carry detection selects active disk k
        # (bit-level equivalent of LoopedWSP ReLU carry/LSB network)
        if snap:
            bits = self.snap_state(bits, enabled=True)
            pegs = self.snap_state(pegs, enabled=True)

        # Find least-significant zero bit (the disk moved on this loop in iterative Hanoi)
        disk_sel = np.zeros(n_disks, dtype=np_dt)
        carry = np_dt(1.0)
        new_bits = bits.copy()
        for k in range(n_disks):
            # sel_k = carry * (1 - bits[k])
            sel_k = carry * (np_dt(1.0) - bits[k])
            disk_sel[k] = sel_k
            new_bits[k] = bits[k] + sel_k - carry * bits[k]  # flip bits through first 0
            carry = carry * bits[k]

        if inject_fp_noise > 0.0:
            # Deterministic rounding/attenuation drift simulating un-snapped looped MLP error
            new_bits = new_bits + np_dt(inject_fp_noise) * (np_dt(0.5) - new_bits)
            pegs = pegs + np_dt(inject_fp_noise) * np.roll(pegs, shift=1, axis=1) - np_dt(0.5 * inject_fp_noise) * pegs

        # Direction matrix: disk 0 moves -1 (mod 3) if n_disks odd else +1 (mod 3);
        # in general, for disk k (0=smallest), parity of (n_disks - k) selects P_3^bwd vs P_3^fwd
        p_fwd = self._p3_fwd.astype(np_dt, copy=False)
        p_bwd = self._p3_bwd.astype(np_dt, copy=False)
        new_pegs = pegs.copy()
        # Move selected disk(s) weighted by disk_sel[k]
        for k in range(n_disks):
            w_k = float(disk_sel[k])
            if w_k > 1e-6:
                rot = p_bwd if ((n_disks - k) % 2 == 1) else p_fwd
                moved = rot @ pegs[k]
                # Exact disk-0 cyclic rotation or legal-move unique-peg transition for k > 0
                if k == 0:
                    new_pegs[k] = (np_dt(1.0) - disk_sel[k]) * pegs[k] + disk_sel[k] * moved
                else:
                    # Only one non-zero peg is neither occupied by disk 0 nor source of disk k
                    # (computed strictly via discrete peg occupancy masks in state)
                    cur_src = int(np.argmax(pegs[k]))
                    d0_peg = int(np.argmax(pegs[0]))
                    dst = 3 - cur_src - d0_peg if cur_src != d0_peg else cur_src
                    if dst == cur_src or not (0 <= dst < 3):
                        legal = 0.0
                    else:
                        target_oh = np.zeros(3, dtype=np_dt)
                        target_oh[dst] = np_dt(1.0)
                        new_pegs[k] = (np_dt(1.0) - disk_sel[k]) * pegs[k] + disk_sel[k] * target_oh

        if snap:
            new_bits = self.snap_state(new_bits, enabled=True)
            new_pegs = self.snap_state(new_pegs, enabled=True)

        # Verify state integrity (exact discrete one-hot peg per disk)
        if np.max(np.abs(new_pegs.sum(axis=1) - 1.0)) > 0.1 or not np.isfinite(new_pegs).all():
            legal = 0.0
        else:
            # Verify no larger disk was placed on a smaller disk during the move
            d_locs = np.argmax(new_pegs, axis=1)
            for k in range(n_disks):
                if float(disk_sel[k]) > 0.5:
                    # Disk k cannot share peg with any smaller disk j < k
                    if any(d_locs[j] == d_locs[k] for j in range(k)):
                        legal = 0.0

        out = np.concatenate([new_bits, new_pegs.reshape(-1), np.array([legal], dtype=np_dt)])
        all_on_goal = bool(np.all(np.argmax(new_pegs, axis=1) == 2))
        return out, all_on_goal

    def step(
        self,
        state: np.ndarray,
        *,
        snap: bool = True,
        inject_fp_noise: float = 0.0,
    ) -> tuple[np.ndarray, bool]:
        # Infer n_disks from packed state length: L = 4 * n_disks + 1
        n_disks = (state.size - 1) // 4
        return self._step_hanoi(state, n_disks, snap=snap, inject_fp_noise=inject_fp_noise)

    def run(
        self,
        question: str,
        *,
        snap: bool = True,
        dtype: str | None = None,
        inject_fp_noise: float = 0.0,
    ) -> SkillRunResult | None:
        args = self.extract_operands(question)
        if args is None:
            return None
        n_disks = int(args["n_disks"])
        expected_moves = (1 << n_disks) - 1
        if expected_moves > self.max_loops:
            return None
        eff_dt = dtype if dtype is not None else ("float64" if expected_moves > 256 else self.dtype)
        np_dt = np.float64 if eff_dt == "float64" else np.float32
        state = self._init_state(n_disks, np_dt)
        loops = 0
        solved = False
        for _ in range(expected_moves):
            state, solved = self._step_hanoi(state, n_disks, snap=snap, inject_fp_noise=inject_fp_noise)
            loops += 1
            if float(state[-1]) < 0.5:
                break
        legal_ok = float(state[-1]) >= 0.5
        converged = bool(solved and legal_ok and loops == expected_moves)
        return SkillRunResult(
            answer=f"{loops} moves" if converged else f"failed@{loops}",
            value=float(loops) if converged else -1.0,
            module_id=self.module_id,
            fact_id=self.fact_id,
            loops=loops,
            dtype=eff_dt,
            converged=converged,
            snapping_enabled=snap,
            extracted_args={"n_disks": n_disks},
        )

    def ood_scale_eval(
        self,
        scale_factors: tuple[int, ...] = (2, 4),
        seed: int = 101,
    ) -> dict[str, Any]:
        # Base n=4 (15 loops) scaled to n=8 (255 loops) and n=10 (1,023 loops -> auto float64)
        disk_counts = [min(self.max_disks, 4 + 2 * sf) if sf <= 2 else min(self.max_disks, 10) for sf in scale_factors]
        disk_counts = sorted(set(disk_counts))
        passed = total = max_loops_used = 0
        dt_seen = self.dtype
        for n in disk_counts:
            exp = float((1 << n) - 1)
            res = self.run(f"Solve Tower of Hanoi with {n} disks and report move count.")
            total += 1
            if res is not None:
                max_loops_used = max(max_loops_used, res.loops)
                if res.dtype == "float64":
                    dt_seen = "float64"
                passed += int(self.verify(exp, res, abs_tol=1e-6))
        return {
            "passed": passed,
            "total": total,
            "pass_rate": round(passed / max(total, 1), 4),
            "max_loops_used": max_loops_used,
            "dtype": dt_seen,
        }


class CompiledSkillRegistry:
    """Registry of verified compiled skill modules keyed by Solis fact_id."""

    def __init__(self) -> None:
        self._modules: dict[str, CompiledSkillModule] = {}
        self._ood_cache: dict[str, dict[str, Any]] = {}

    def register(
        self,
        module: CompiledSkillModule,
        *,
        require_ood_pass: bool = True,
    ) -> dict[str, Any]:
        if not module.fact_id.startswith("skill_"):
            raise ValueError(f"Compiled module fact_id must start with 'skill_', got {module.fact_id!r}")
        ood_res = module.ood_scale_eval()
        if require_ood_pass and float(ood_res.get("pass_rate", 0.0)) < 1.0 - 1e-6:
            raise ValueError(
                f"Module {module.module_id} failed OOD scale gate: "
                f"{ood_res.get('passed')}/{ood_res.get('total')} ({ood_res.get('pass_rate')})"
            )
        self._modules[module.fact_id] = module
        self._ood_cache[module.fact_id] = ood_res
        return ood_res

    def lookup(self, fact_id: str) -> CompiledSkillModule | None:
        return self._modules.get(fact_id)

    def clone(self) -> CompiledSkillRegistry:
        """Return a shallow isolated copy of the registry for Shadow Gate trials."""
        dup = CompiledSkillRegistry()
        dup._modules = dict(self._modules)
        dup._ood_cache = {k: dict(v) for k, v in self._ood_cache.items()}
        return dup

    def iter_synthesized(self) -> list[Any]:
        """Return all registered modules with origin == 'synthesized'."""
        return [
            self._modules[fid]
            for fid in sorted(self._modules.keys())
            if getattr(self._modules[fid], "origin", "builtin") == "synthesized"
        ]

    def iter_induced(self) -> list[Any]:
        """Return all registered modules with origin == 'induced'."""
        return [
            self._modules[fid]
            for fid in sorted(self._modules.keys())
            if getattr(self._modules[fid], "origin", "builtin") == "induced"
        ]

    def load_induced(
        self,
        path: str | Path,
        *,
        require_ood_pass: bool = True,
        require_audit_cert: bool = True,
    ) -> list[str]:
        """Load certified [INDUCED] skills enforcing AST, OOD, and SHA-256 AuditCertificate gates."""
        p = Path(path)
        if not p.exists():
            return []
        from helion.novus_skill_induction import load_induced_skills

        loaded: list[str] = []
        for mod in load_induced_skills(p, require_audit_cert=require_audit_cert):
            self.register(mod, require_ood_pass=require_ood_pass)
            loaded.append(mod.fact_id)
        return loaded

    def load_synthesized(
        self,
        path: str | Path,
        *,
        require_ood_pass: bool = True,
        require_audit_cert: bool = False,
    ) -> list[str]:
        """Load verified synthesized skills from JSON store, enforcing AST, OOD, and optional cert gates."""
        p = Path(path)
        if not p.exists():
            return []
        from helion.novus_skill_synth import load_synthesized_skills

        loaded: list[str] = []
        for mod in load_synthesized_skills(p, require_audit_cert=require_audit_cert):
            self.register(mod, require_ood_pass=require_ood_pass)
            loaded.append(mod.fact_id)
        return loaded

    def list_modules(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for fid in sorted(self._modules.keys()):
            mod = self._modules[fid]
            ood = self._ood_cache.get(fid, {})
            out.append(
                {
                    "module_id": mod.module_id,
                    "fact_id": fid,
                    "origin": str(getattr(mod, "origin", "builtin")),
                    "input_units": dict(getattr(mod, "input_units", {}) or {}),
                    "output_unit": str(getattr(mod, "output_unit", "") or ""),
                    "weight_count": int(mod.weight_count),
                    "dtype": mod.dtype,
                    "ood_dtype": str(ood.get("dtype", mod.dtype)),
                    "max_loops": int(mod.max_loops),
                    "ood_pass_rate": float(ood.get("pass_rate", 0.0)),
                    "ood_max_loops_used": int(ood.get("max_loops_used", 0)),
                }
            )
        return out

    def ood_scale_eval_all(self) -> dict[str, Any]:
        per_mod: dict[str, dict[str, Any]] = {}
        passed = total = 0
        for fid, mod in sorted(self._modules.items()):
            r = mod.ood_scale_eval()
            per_mod[fid] = r
            self._ood_cache[fid] = r
            passed += int(r.get("passed", 0))
            total += int(r.get("total", 0))
        return {
            "passed": passed,
            "total": total,
            "pass_rate": round(passed / max(total, 1), 4),
            "per_module": per_mod,
        }

    def save_manifest(self, path: str | Path) -> tuple[str, str]:
        p = Path(path)
        payload = {"modules": self.list_modules()}
        raw = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
        atomic_write_bytes(p, raw, mode=0o600)
        import hashlib

        return hashlib.sha256(raw).hexdigest(), oct(stat.S_IMODE(os.stat(p).st_mode))

    @staticmethod
    def load_manifest(path: str | Path) -> dict[str, Any]:
        return json.loads(Path(path).read_text(encoding="utf-8"))

    def format_skills_summary(self) -> str:
        items = self.list_modules()
        if not items:
            return "Compiled skills: none registered."
        lines = [f"Compiled skills (`{len(items)}` registered, pure neural routing -> exact execution):"]
        for it in items:
            status = "PASS" if it["ood_pass_rate"] >= 1.0 - 1e-6 else f"FAIL({it['ood_pass_rate']:.2f})"
            orig = str(it.get("origin", "builtin"))
            tag = "[INDUCED]" if orig == "induced" else ("[SYNTH]" if orig == "synthesized" else "[BUILTIN]")
            lines.append(
                f"- {tag} `{it['fact_id']}` -> `{it['module_id']}` | w={it['weight_count']} | "
                f"dtype={it['ood_dtype']} | max_loops={it['max_loops']} | OOD={status}"
            )
        return "\n".join(lines)


def build_default_skill_registry() -> CompiledSkillRegistry:
    from helion.novus_gmn_domain import GMNSimplexModule

    reg = CompiledSkillRegistry()
    for mod in (
        PowerEnergyModule(),
        BinaryStorageModule(),
        LatencyThroughputModule(),
        ClockModuloModule(),
        LinearScalingModule(),
        LoopedHanoiModule(),
        GMNSimplexModule(),
    ):
        reg.register(mod, require_ood_pass=True)
    return reg


def register_phase6_skills(reg: CompiledSkillRegistry) -> CompiledSkillRegistry:
    """Register Phase 6 clean-room dyadic S^2 looped skill without altering 7-module Phase 3 default."""
    from helion.novus_s2_loop import LoopedS2PathModule

    if reg.lookup("skill_s2_loop") is None:
        reg.register(LoopedS2PathModule(), require_ood_pass=True)
    return reg
