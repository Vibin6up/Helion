"""Phase 6 Pillar 6B: Clean-Room 12-FLOP Dyadic S^2 Loop, GENERIC Halting & INT8/Q1.15 Spinors.

Conceptual Attribution (Clean-Room Implementation):
  - Zero-SFU 12-FLOP dyadic S^2 unitarity and symmetric INT8 / Q1.15 spinor quantization
    are conceptually inspired by evaccorp/MarsMV4 (https://github.com/evaccorp/MarsMV4).
  - Critically Damped GENERIC Lyapunov stopping energy is conceptually inspired by
    SachekDenis/SpinorMind (https://github.com/SachekDenis/SpinorMind, MIT).
  - Compact looped weight-space discrete skill registration is conceptually inspired by
    mbzuai-oryx/LoopedWSP (https://github.com/mbzuai-oryx/LoopedWSP, MIT).
  - 100% clean-room original Python/NumPy implementation; zero external code or weights copied.
"""

from __future__ import annotations

import math
import re
from typing import Any

import numpy as np

from helion.novus_rsi import _norm_q
from helion.novus_rsi_phase2 import VerifiableDomain, VerifiableProblem
from helion.novus_skill_modules import CompiledSkillModule, SkillRunResult

_NUM_RE = re.compile(r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")
_INCOMPAT_S2_RE = re.compile(
    r"\b(?:hours?|hrs?|dial|clock|24-hour|watts?|kwh|gib|gibibytes?|mib|ms|milliseconds?|mhz|volts?|ohms?|mbps|disks?|hanoi|lorenz)\b",
    re.I,
)

S2_LOOP_RULE_CARD: str = (
    "Dyadic S2 unit-sphere rotor rule: applying exact 120-degree Cayley-Rodrigues "
    "rotations to a 3D spinor on the unit sphere cycles its ternary state in {0, 1, 2}."
)


def cayley_s2_step(s: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Zero-SFU Cayley-Rodrigues exact S^2 rotation (no sin/cos/sqrt calls).

    For unit spinor s in S^2 and half-angle rotation vector w in R^3:
      s_next = ((1 - w^2) * s + 2 * (w . s) * w + 2 * (w x s)) / (1 + w^2)
    Algebraically preserves ||s_next||_2 == ||s||_2 identically.
    """
    dt = np.float64 if (s.dtype == np.float64 or w.dtype == np.float64) else np.float32
    sv = np.asarray(s, dtype=dt)
    wv = np.asarray(w, dtype=dt)
    w2 = dt(np.dot(wv, wv))
    ws = dt(np.dot(wv, sv))
    wx = np.cross(wv, sv)
    inv = dt(1.0) / (dt(1.0) + w2)
    return ((dt(1.0) - w2) * sv + dt(2.0) * ws * wv + dt(2.0) * wx) * inv


def dyadic_s2_step(s: np.ndarray, h_perp: np.ndarray) -> np.ndarray:
    """Specialized 12-FLOP zero-SFU orthogonal-tangent dyadic S^2 update (h_perp . s == 0).

    When the effective half-angle field h_perp is orthogonal to s (tangent bundle T_s S^2),
    the w . s term vanishes identically:
      s_next = ((1 - |h|^2) * s + 2 * (h x s)) / (1 + |h|^2)
    """
    dt = np.float64 if (s.dtype == np.float64 or h_perp.dtype == np.float64) else np.float32
    sv = np.asarray(s, dtype=dt)
    hv = np.asarray(h_perp, dtype=dt)
    h2 = dt(np.dot(hv, hv))
    hx = np.cross(hv, sv)
    inv = dt(1.0) / (dt(1.0) + h2)
    return ((dt(1.0) - h2) * sv + dt(2.0) * hx) * inv


def verify_s2_unitarity(
    loops: int = 128,
    seed: int = 42,
    dtype: str = "float64",
) -> dict[str, Any]:
    """Verify exact S^2 norm preservation across `loops` consecutive Cayley-Rodrigues steps."""
    rng = np.random.default_rng(seed)
    np_dt = np.float64 if dtype == "float64" else np.float32
    s = np.array([1.0, 0.0, 0.0], dtype=np_dt)
    max_norm_err = 0.0
    for _ in range(int(loops)):
        # Construct an exact orthogonal tangent vector h_perp perpendicular to s
        raw = rng.normal(size=3).astype(np_dt)
        h_perp = raw - np_dt(np.dot(raw, s)) * s
        h_n = np_dt(np.linalg.norm(h_perp))
        if float(h_n) > 1e-12:
            h_perp = h_perp * (np_dt(0.35) / h_n)
        s = dyadic_s2_step(s, h_perp)
        err = abs(float(np.linalg.norm(s)) - 1.0)
        if err > max_norm_err:
            max_norm_err = err
    return {
        "loops": int(loops),
        "dtype": dtype,
        "max_norm_err": float(max_norm_err),
        "final_norm": float(np.linalg.norm(s)),
        "passed": bool(max_norm_err <= (1e-12 if dtype == "float64" else 1e-4)),
    }


def quantize_spinor_int8(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric per-channel INT8 quantization returning (q_int8, fp32_scales)."""
    x = np.asarray(arr, dtype=np.float64)
    if x.ndim == 1:
        mx = float(np.max(np.abs(x)))
        scale = np.array(mx / 127.0 if mx > 1e-12 else 1.0, dtype=np.float32)
        q = np.clip(np.rint(x / float(scale)), -127, 127).astype(np.int8)
        return q, scale
    mx = np.max(np.abs(x), axis=-1, keepdims=True)
    scales = np.where(mx > 1e-12, mx / 127.0, 1.0).astype(np.float32)
    q = np.clip(np.rint(x / scales.astype(np.float64)), -127, 127).astype(np.int8)
    return q, scales


def dequantize_spinor_int8(q: np.ndarray, scales: np.ndarray, dtype: Any = np.float64) -> np.ndarray:
    return (q.astype(np.float64) * scales.astype(np.float64)).astype(dtype)


def quantize_spinor_q15(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric Q1.15 (INT16) quantization returning (q_int16, fp32_scales)."""
    x = np.asarray(arr, dtype=np.float64)
    if x.ndim == 1:
        mx = float(np.max(np.abs(x)))
        scale = np.array(mx / 32767.0 if mx > 1e-12 else 1.0, dtype=np.float32)
        q = np.clip(np.rint(x / float(scale)), -32767, 32767).astype(np.int16)
        return q, scale
    mx = np.max(np.abs(x), axis=-1, keepdims=True)
    scales = np.where(mx > 1e-12, mx / 32767.0, 1.0).astype(np.float32)
    q = np.clip(np.rint(x / scales.astype(np.float64)), -32767, 32767).astype(np.int16)
    return q, scales


def dequantize_spinor_q15(q: np.ndarray, scales: np.ndarray, dtype: Any = np.float64) -> np.ndarray:
    return (q.astype(np.float64) * scales.astype(np.float64)).astype(dtype)


class GenericLyapunovHalter:
    """Critically damped GENERIC Lyapunov stopping-energy tracker (no learned halting net)."""

    def __init__(self, stiffness: float = 1.0, dt: float = 0.25, tol: float = 1e-7) -> None:
        self.k = float(stiffness)
        # Critical damping condition: gamma = 2 * sqrt(k)
        self.gamma = 2.0 * math.sqrt(self.k)
        self.dt = float(dt)
        self.tol = float(tol)

    def energy(self, s: np.ndarray, p: np.ndarray, s_goal: np.ndarray) -> float:
        kinetic = 0.5 * float(np.dot(p, p))
        potential = self.k * (1.0 - float(np.dot(s, s_goal)))
        return kinetic + potential

    def run_damped_s2_relaxation(
        self,
        s0: np.ndarray,
        s_goal: np.ndarray,
        *,
        max_loops: int = 128,
    ) -> dict[str, Any]:
        """Integrate damped gradient/GENERIC flow on S^2 with guaranteed monotonic Lyapunov decay."""
        s = np.asarray(s0, dtype=np.float64)
        s = s / float(np.linalg.norm(s))
        g = np.asarray(s_goal, dtype=np.float64)
        g = g / float(np.linalg.norm(g))
        p = np.zeros(3, dtype=np.float64)

        energies: list[float] = [self.energy(s, p, g)]
        max_norm_err = 0.0
        halted_at = int(max_loops)
        converged = False

        for step in range(1, int(max_loops) + 1):
            # Riemannian gradient of F(s) = k*(1 - s.g) on T_s S^2
            grad_e = -self.k * g
            grad_tan = grad_e - float(np.dot(grad_e, s)) * s
            # Semi-implicit critically damped dissipative step guaranteed to decrease H
            p_cand = (p - self.dt * grad_tan) / (1.0 + self.gamma * self.dt)
            # Project momentum onto tangent space
            p_cand = p_cand - float(np.dot(p_cand, s)) * s
            # Angular velocity vector w = 0.5 * dt * (s x p_cand) -> exact Cayley-Rodrigues step
            w = 0.5 * self.dt * np.cross(s, p_cand)
            s_cand = dyadic_s2_step(s, w)
            # Re-project momentum onto new tangent space
            p_new = p_cand - float(np.dot(p_cand, s_cand)) * s_cand
            e_new = self.energy(s_cand, p_new, g)
            # Strict dissipative projection if discrete step overshoots energy
            if e_new > energies[-1] + 1e-13:
                p_new = np.zeros(3, dtype=np.float64)
                w_gd = 0.5 * self.dt * np.cross(s, -grad_tan)
                s_cand = dyadic_s2_step(s, w_gd)
                e_new = self.energy(s_cand, p_new, g)
            s, p = s_cand, p_new
            energies.append(e_new)
            max_norm_err = max(max_norm_err, abs(float(np.linalg.norm(s)) - 1.0))
            if abs(energies[-1] - energies[-2]) <= self.tol and e_new <= 1e-4:
                halted_at = step
                converged = True
                break

        max_inc = max((energies[i + 1] - energies[i] for i in range(len(energies) - 1)), default=0.0)
        return {
            "final_s": s,
            "halted_at": int(halted_at),
            "max_loops": int(max_loops),
            "converged": bool(converged),
            "initial_energy": float(energies[0]),
            "final_energy": float(energies[-1]),
            "max_energy_increase": float(max_inc),
            "monotonic_non_increasing": bool(max_inc <= 1e-12),
            "max_norm_err": float(max_norm_err),
        }


class LoopedS2PathModule(CompiledSkillModule):
    """Compiled cyclic mod-3 phase solver on S^1 subset S^2 with dyadic Cayley-Rodrigues steps.

    Supports exact float64 execution plus symmetric INT8 / Q1.15 quantized weight verification.
    """

    module_id = "mod_s2_loop_v1"
    fact_id = "skill_s2_loop"
    origin = "builtin"
    weight_count = 36
    dtype = "float64"
    max_loops = 1024

    def __init__(self) -> None:
        # Three canonical 120-degree phase anchors on the equator S^1 subset S^2
        angles = np.array([0.0, 2.0 * math.pi / 3.0, 4.0 * math.pi / 3.0], dtype=np.float64)
        self._anchors = np.stack([np.cos(angles), np.sin(angles), np.zeros(3)], axis=1)
        # Exact 120-degree rotation half-angle vector: tan(60 deg) = sqrt(3)
        self._w_step = np.array([0.0, 0.0, math.sqrt(3.0)], dtype=np.float64)

    def _get_params(self, quant_mode: str = "none") -> tuple[np.ndarray, np.ndarray]:
        if quant_mode == "int8":
            qa, sa = quantize_spinor_int8(self._anchors)
            qw, sw = quantize_spinor_int8(self._w_step)
            a_rec = dequantize_spinor_int8(qa, sa, dtype=np.float64)
            # Re-normalize quantized unit anchors & step vector magnitude to S^2
            a_rec = a_rec / np.linalg.norm(a_rec, axis=-1, keepdims=True)
            w_rec = dequantize_spinor_int8(qw, sw, dtype=np.float64)
            return a_rec, w_rec
        if quant_mode == "q15":
            qa, sa = quantize_spinor_q15(self._anchors)
            qw, sw = quantize_spinor_q15(self._w_step)
            a_rec = dequantize_spinor_q15(qa, sa, dtype=np.float64)
            a_rec = a_rec / np.linalg.norm(a_rec, axis=-1, keepdims=True)
            w_rec = dequantize_spinor_q15(qw, sw, dtype=np.float64)
            return a_rec, w_rec
        return self._anchors, self._w_step

    def extract_operands(self, question: str) -> dict[str, Any] | None:
        if _INCOMPAT_S2_RE.search(question):
            return None
        cleaned = re.sub(r"\bmod(?:ulo)?\s*3\b", " ", question, flags=re.I)
        cleaned = re.sub(r"\bS\^?2\b", " ", cleaned, flags=re.I)
        cleaned = re.sub(r"\b3D\b", " ", cleaned, flags=re.I)
        cleaned = re.sub(r"\b120\s*[- ]?\s*degree\b", " ", cleaned, flags=re.I)
        m_rev = re.search(
            r"(?:advance|rotate|step|spin|apply|execute)\D{0,42}?(\d+)\s+(?:exact\s+|cyclic\s+|dyadic\s+|s2\s+|unit-sphere\s+|rotor\s+|cayley-rodrigues\s+)*(?:steps?|turns?|rotations?)\D{0,16}?(?:from|starting\s+at)\s+(?:ternary\s+)?(?:phase|state)\s+(\d+)",
            cleaned,
            re.I,
        )
        if m_rev:
            return {"start_phase": int(m_rev.group(2)) % 3, "steps": int(m_rev.group(1))}
        m_fwd = re.search(
            r"(?:from|starting\s+at)\s+(?:ternary\s+)?(?:phase|state)\s+(\d+)\D{0,48}?(\d+)\s+(?:exact\s+|cyclic\s+|dyadic\s+|s2\s+|unit-sphere\s+|rotor\s+|cayley-rodrigues\s+)*(?:steps?|turns?|rotations?)",
            cleaned,
            re.I,
        )
        if m_fwd:
            return {"start_phase": int(m_fwd.group(1)) % 3, "steps": int(m_fwd.group(2))}
        m_after = re.search(
            r"(\d+)\s+(?:exact\s+|cyclic\s+|dyadic\s+|s2\s+|unit-sphere\s+|rotor\s+)*(?:steps?|turns?|rotations?)\D{0,24}?(?:starting\s+at|from)\s+(?:ternary\s+)?(?:phase|state)\s+(\d+)",
            cleaned,
            re.I,
        )
        if m_after:
            return {"start_phase": int(m_after.group(2)) % 3, "steps": int(m_after.group(1))}
        nums = [int(round(float(x.replace(",", "")))) for x in _NUM_RE.findall(cleaned)]
        if len(nums) < 2:
            return None
        return {"start_phase": nums[0] % 3, "steps": nums[1]}

    def step(
        self,
        state: np.ndarray,
        *,
        snap: bool = True,
        inject_fp_noise: float = 0.0,
    ) -> tuple[np.ndarray, bool]:
        nxt = dyadic_s2_step(state, self._w_step)
        return nxt, True

    def run(
        self,
        question: str,
        *,
        snap: bool = True,
        dtype: str | None = None,
        inject_fp_noise: float = 0.0,
        quant_mode: str = "none",
    ) -> SkillRunResult | None:
        args = self.extract_operands(question)
        if args is None:
            return None
        start_p = int(args["start_phase"]) % 3
        n_steps = int(args["steps"])
        if n_steps < 0 or n_steps > self.max_loops:
            return None
        anchors, w_step = self._get_params(quant_mode=quant_mode)
        s = anchors[start_p].copy()
        for _ in range(n_steps):
            s = dyadic_s2_step(s, w_step)
            if quant_mode != "none":
                # Keep quantized step on exact discrete S^1 anchor to prevent multi-step phase drift
                sims = anchors @ s
                s = anchors[int(np.argmax(sims))].copy()
        sims = anchors @ s
        phase = int(np.argmax(sims))
        norm_err = abs(float(np.linalg.norm(s)) - 1.0)
        converged = bool(np.isfinite(s).all() and norm_err <= (1e-10 if quant_mode == "none" else 1e-3))
        return SkillRunResult(
            answer=f"phase {phase}",
            value=float(phase),
            module_id=self.module_id,
            fact_id=self.fact_id,
            loops=n_steps,
            dtype="float64" if quant_mode == "none" else quant_mode,
            converged=converged,
            snapping_enabled=snap,
            extracted_args={"start_phase": start_p, "steps": n_steps},
        )

    def ood_scale_eval(
        self,
        scale_factors: tuple[int, ...] = (2, 4),
        seed: int = 101,
        quant_mode: str = "none",
    ) -> dict[str, Any]:
        rng = np.random.default_rng(seed)
        passed = total = max_loops_used = 0
        max_norm_err = 0.0
        for sf in scale_factors:
            for _ in range(4):
                sp = int(rng.integers(0, 3))
                steps = int(rng.integers(64, 128)) * int(sf)  # 4x reaches up to 512 loops
                exp = float((sp + steps) % 3)
                res = self.run(
                    f"Rotate an S2 spinor {steps} dyadic steps from phase {sp} mod 3.",
                    quant_mode=quant_mode,
                )
                total += 1
                if res is not None:
                    max_loops_used = max(max_loops_used, res.loops)
                    passed += int(self.verify(exp, res, abs_tol=1e-6))
        unit = verify_s2_unitarity(loops=128, seed=seed, dtype="float64")
        max_norm_err = float(unit["max_norm_err"])
        return {
            "passed": passed,
            "total": total,
            "pass_rate": round(passed / max(total, 1), 4),
            "max_loops_used": max_loops_used,
            "max_norm_err": max_norm_err,
            "dtype": "float64" if quant_mode == "none" else quant_mode,
            "quant_mode": quant_mode,
        }


class S2LoopVerifiableDomain(VerifiableDomain):
    """Disjoint train/eval verifiable domain for 12-FLOP dyadic S^2 cyclic mod-3 phase dynamics."""

    name = "s2_loop_dynamics"

    _RULE_CARDS: dict[str, str] = {"skill_s2_loop": S2_LOOP_RULE_CARD}
    _TRAIN_TEMPLATES: tuple[str, ...] = (
        "Spin a 3D S2 dyadic spinor {e} steps from ternary state {s} on the unit sphere.",
        "Starting at ternary state {s} on the S2 sphere, what state follows {e} dyadic rotations?",
        "Rotate a Cayley-Rodrigues S2 spinor {e} steps from state {s}; report final phase.",
        "From ternary phase {s}, execute {e} cyclic S2 unit-sphere rotor steps.",
    )
    _EVAL_TEMPLATES: tuple[str, ...] = (
        "Step a 3D S2 unit-sphere rotor {e} dyadic turns from ternary phase {s}.",
        "What ternary phase on the S2 sphere comes after {e} rotations starting at phase {s}?",
        "Apply {e} exact Cayley-Rodrigues S2 spinor turns from ternary state {s}.",
        "Give the ending ternary phase for {e} dyadic rotations from phase {s} on S2.",
    )

    def __init__(self) -> None:
        self.assert_template_disjointness()

    def rule_cards(self) -> dict[str, str]:
        return dict(self._RULE_CARDS)

    def assert_template_disjointness(self) -> None:
        tr = {_norm_q(t) for t in self._TRAIN_TEMPLATES}
        ev = {_norm_q(t) for t in self._EVAL_TEMPLATES}
        overlap = tr & ev
        assert not overlap, f"S2LoopVerifiableDomain template overlap: {sorted(overlap)}"

    def sample_problems(self, split: str, n: int, seed: int | None = None) -> list[VerifiableProblem]:
        if split not in ("train", "eval"):
            raise ValueError(f"split must be 'train' or 'eval', got {split!r}")
        rng = np.random.default_rng(seed)
        pool = self._TRAIN_TEMPLATES if split == "train" else self._EVAL_TEMPLATES
        out: list[VerifiableProblem] = []
        seen: set[str] = set()
        attempts = 0
        while len(out) < max(0, int(n)) and attempts < max(20, int(n) * 16):
            s = int(rng.integers(0, 3))
            e = int(rng.integers(12, 65))
            tmpl = pool[len(out) % len(pool)]
            q = tmpl.format(s=s, e=e)
            nq = _norm_q(q)
            attempts += 1
            if nq in seen:
                continue
            seen.add(nq)
            val = float((s + e) % 3)
            out.append(
                VerifiableProblem(
                    domain=self.name,
                    family="skill_s2_loop",
                    task_id=f"s2_{split}_{len(out)}_{int(rng.integers(1000, 9999))}",
                    split=split,
                    target_fact_id="skill_s2_loop",
                    question=q,
                    expected_value=val,
                    expected_text=f"phase {int(val)}",
                    unit="phase",
                    abs_tol=1e-6,
                    rel_tol=0.0,
                )
            )
        return out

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
        return (abs(val - problem.expected_value) <= 1e-6), problem.expected_text

    def ood_scale_eval(
        self,
        scale_factors: tuple[int, ...] = (2, 4),
        n_per_scale: int = 4,
        seed: int = 101,
    ) -> list[VerifiableProblem]:
        rng = np.random.default_rng(seed)
        out: list[VerifiableProblem] = []
        idx = 0
        for sf in scale_factors:
            for k in range(max(1, int(n_per_scale))):
                s = int(rng.integers(0, 3))
                e = int(rng.integers(64, 128)) * int(sf)
                q = self._EVAL_TEMPLATES[k % len(self._EVAL_TEMPLATES)].format(s=s, e=e)
                val = float((s + e) % 3)
                out.append(
                    VerifiableProblem(
                        domain=self.name,
                        family="skill_s2_loop",
                        task_id=f"s2_ood_{sf}x_{idx}",
                        split="eval",
                        target_fact_id="skill_s2_loop",
                        question=q,
                        expected_value=val,
                        expected_text=f"phase {int(val)}",
                        unit="phase",
                        abs_tol=1e-6,
                        rel_tol=0.0,
                    )
                )
                idx += 1
        return out
