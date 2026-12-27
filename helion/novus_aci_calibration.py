"""Phase 8 Pillar 8B: Online Adaptive Conformal Inference (ACI) Threshold Calibration.

100% clean-room original Python/NumPy implementation.
Conceptual attribution:
  The online conformal quantile update rule is based on Adaptive Conformal Inference
  (Gibbs & Candès, 2021, "Adaptive Conformal Inference Under Distribution Shift", NeurIPS 2021):
    I_t^{aud} ~ Bern(p_aud),
    alpha_{t+1} = clip(alpha_t + gamma * I_t^{aud} * (alpha* - miss_t), alpha_min, alpha_max)
  with finite-sample Hoeffding/martingale envelope:
    eps_T(delta) = (1 / gamma + sqrt(T * ln(2 / delta) / 2)) / (p_aud * T).

Strictly ZERO weight drift: adjusts only a bounded scalar threshold offset delta_tau_t
clamped to [-max_delta_tau, +max_delta_tau] and bounded below by min_safety_tau.
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from helion.io_utils import atomic_write_bytes

DEFAULT_ACI_STATE_PATH = Path("logs/novus_aci_state.json")


class AdaptiveConformalCalibrator:
    """Sparse spot-audited online ACI calibrator with hard OOD safety floor & 0o600 persistence."""

    def __init__(
        self,
        path: str | Path | None = None,
        *,
        alpha_target: float = 0.05,
        alpha_init: float | None = None,
        gamma: float = 0.02,
        p_aud: float = 0.125,
        alpha_min: float = 0.005,
        alpha_max: float = 0.25,
        max_delta_tau: float = 0.05,
        min_safety_tau: float = 0.44,
        seed: int = 42,
    ) -> None:
        self.path = Path(path) if path is not None else None
        self.alpha_target = float(alpha_target)
        self.alpha_t = float(alpha_target if alpha_init is None else alpha_init)
        self.gamma = float(gamma)
        self.p_aud = float(p_aud)
        self.alpha_min = float(alpha_min)
        self.alpha_max = float(alpha_max)
        self.max_delta_tau = float(max_delta_tau)
        self.min_safety_tau = float(min_safety_tau)
        self.total_steps: int = 0
        self.audited_steps: int = 0
        self.audited_misses: int = 0
        self.last_updated_utc: str = ""
        self._rng = np.random.default_rng(seed)
        if self.path is not None and self.path.exists():
            self.load()

    @property
    def delta_tau(self) -> float:
        """Hard-clamped scalar threshold offset derived from (alpha_target - alpha_t)."""
        raw = 0.5 * (self.alpha_target - self.alpha_t)
        return float(max(-self.max_delta_tau, min(self.max_delta_tau, raw)))

    def effective_threshold(self, base_tau: float) -> float:
        """Return safety-clamped effective cone threshold (never drops below min_safety_tau)."""
        return float(max(self.min_safety_tau, float(base_tau) + self.delta_tau))

    def empirical_miss_rate(self) -> float:
        if self.audited_steps <= 0:
            return 0.0
        return float(self.audited_misses) / float(self.audited_steps)

    def hoeffding_bound(self, delta: float = 0.05) -> float:
        """Finite-sample envelope: (1/gamma + sqrt(T * ln(2/delta) / 2)) / (p_aud * T)."""
        t = self.total_steps
        if t <= 0 or self.p_aud <= 0.0 or self.gamma <= 0.0:
            return 1.0
        num = (1.0 / self.gamma) + math.sqrt(float(t) * math.log(2.0 / float(delta)) / 2.0)
        return float(num / (self.p_aud * float(t)))

    def update(self, miss: bool, *, audited: bool | None = None, save_now: bool = True) -> dict[str, Any]:
        """Process one observation with sparse Bern(p_aud) spot-auditing and ACI alpha update."""
        self.total_steps += 1
        is_aud = bool(audited) if audited is not None else bool(self._rng.random() < self.p_aud)
        if is_aud:
            self.audited_steps += 1
            miss_f = 1.0 if miss else 0.0
            if miss:
                self.audited_misses += 1
            nxt = self.alpha_t + self.gamma * (self.alpha_target - miss_f)
            self.alpha_t = float(max(self.alpha_min, min(self.alpha_max, nxt)))
            self.last_updated_utc = datetime.now(timezone.utc).isoformat()
            if save_now:
                self.save()
        return {
            "audited": is_aud,
            "alpha_t": round(self.alpha_t, 6),
            "delta_tau": round(self.delta_tau, 6),
            "empirical_miss_rate": round(self.empirical_miss_rate(), 6),
            "weight_drift": 0.0,
        }

    def summary(self, *, base_tau: float = 0.48, delta: float = 0.05) -> dict[str, Any]:
        return {
            "alpha_t": round(self.alpha_t, 4),
            "alpha_target": round(self.alpha_target, 4),
            "gamma": self.gamma,
            "p_aud": self.p_aud,
            "total_steps": self.total_steps,
            "audited_steps": self.audited_steps,
            "audited_misses": self.audited_misses,
            "empirical_miss_rate": round(self.empirical_miss_rate(), 4),
            "hoeffding_bound": round(self.hoeffding_bound(delta=delta), 4),
            "delta_tau": round(self.delta_tau, 4),
            "effective_tau": round(self.effective_threshold(base_tau), 4),
            "min_safety_tau": self.min_safety_tau,
            "weight_drift": 0.0,
        }

    def format_cal_summary(self, *, base_tau: float = 0.48) -> str:
        s = self.summary(base_tau=base_tau)
        return (
            f"ACI cal: alpha_t=`{s['alpha_t']:.4f}` (target=`{s['alpha_target']:.2f}`) | "
            f"miss=`{s['empirical_miss_rate']:.3f}` | bound=`{s['hoeffding_bound']:.3f}` | "
            f"delta_tau=`{s['delta_tau']:+.4f}` (eff=`{s['effective_tau']:.4f}`, floor=`{s['min_safety_tau']:.2f}`) | "
            f"aud=`{s['audited_steps']}/{s['total_steps']}` | drift=`0.00e+00`"
        )

    def save(self) -> None:
        if self.path is None:
            return
        payload = {
            "alpha_target": self.alpha_target,
            "alpha_t": self.alpha_t,
            "gamma": self.gamma,
            "p_aud": self.p_aud,
            "alpha_min": self.alpha_min,
            "alpha_max": self.alpha_max,
            "max_delta_tau": self.max_delta_tau,
            "min_safety_tau": self.min_safety_tau,
            "total_steps": self.total_steps,
            "audited_steps": self.audited_steps,
            "audited_misses": self.audited_misses,
            "last_updated_utc": self.last_updated_utc,
        }
        raw = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
        atomic_write_bytes(self.path, raw, mode=0o600)

    def load(self) -> None:
        if self.path is None or not self.path.exists():
            return
        d = json.loads(self.path.read_text(encoding="utf-8"))
        self.alpha_target = float(d.get("alpha_target", self.alpha_target))
        self.alpha_t = float(d.get("alpha_t", self.alpha_t))
        self.gamma = float(d.get("gamma", self.gamma))
        self.p_aud = float(d.get("p_aud", self.p_aud))
        self.alpha_min = float(d.get("alpha_min", self.alpha_min))
        self.alpha_max = float(d.get("alpha_max", self.alpha_max))
        self.max_delta_tau = float(d.get("max_delta_tau", self.max_delta_tau))
        self.min_safety_tau = float(d.get("min_safety_tau", self.min_safety_tau))
        self.total_steps = int(d.get("total_steps", 0))
        self.audited_steps = int(d.get("audited_steps", 0))
        self.audited_misses = int(d.get("audited_misses", 0))
        self.last_updated_utc = str(d.get("last_updated_utc", ""))


def run_distribution_shift_benchmark(
    *,
    seed: int = 42,
    steps: int = 2000,
    alpha_target: float = 0.05,
    base_tau: float = 0.50,
) -> dict[str, Any]:
    """Synthetic distribution-shift proof verifying ACI convergence within Hoeffding envelope."""
    rng = np.random.default_rng(seed)
    cal = AdaptiveConformalCalibrator(
        alpha_target=alpha_target,
        gamma=0.05,
        p_aud=0.25,
        max_delta_tau=0.05,
        min_safety_tau=0.44,
        seed=seed,
    )
    ood_abs = 0
    ood_tot = 0
    for t in range(int(steps)):
        # Regime shift mid-stream: ID similarity distribution shifts gently downward
        id_mean = 0.62 if t < steps // 2 else 0.58
        id_score = float(rng.normal(id_mean, 0.05))
        eff_tau = cal.effective_threshold(base_tau)
        # Miss occurs when a true ID query falls below effective threshold
        miss = id_score < eff_tau
        cal.update(miss, save_now=False)
        # Check OOD distractor abstention floor continuously
        ood_score = float(rng.normal(0.32, 0.05))
        ood_tot += 1
        if ood_score < eff_tau:
            ood_abs += 1

    emp_miss = cal.empirical_miss_rate()
    bound = cal.hoeffding_bound(delta=0.05)
    abs_err = abs(emp_miss - alpha_target)
    min_abs = float(ood_abs) / max(ood_tot, 1)
    return {
        "steps": int(steps),
        "audited_steps": cal.audited_steps,
        "alpha_target": alpha_target,
        "alpha_final": round(cal.alpha_t, 4),
        "empirical_miss_rate": round(emp_miss, 4),
        "abs_error": round(abs_err, 4),
        "hoeffding_bound": round(bound, 4),
        "within_envelope": bool(abs_err <= bound),
        "min_abstain_rate": round(min_abs, 4),
        "effective_tau_final": round(cal.effective_threshold(base_tau), 4),
        "min_safety_tau": cal.min_safety_tau,
        "weight_drift": 0.0,
    }
