"""Phase 4 Pillar 1: Observable Generative Manifold Network (GMN) Domain & Compiled Skill.

Implements continuous dynamical-systems modeling directly in observation space (zero black-box
latents, 100% observable state provenance), adapted from Park et al. (bioRxiv v2, Dec 2026,
doi:10.64898/2026.05.12.724527):
  - Pure-NumPy float64 RK4 integrators for Lorenz '63 and coupled Rössler oscillators.
  - DelayEmbedder (Takens / Sauer univariate & Deyle-Sugihara multivariate delay embeddings).
  - discover_gmn_graph() pairwise Convergent Cross Mapping (CCM) causal interaction discovery.
  - GMNSimplexModule(CompiledSkillModule): Sugihara simplex projection supporting open-loop
    forecast mode and closed-loop generative mode (shift-and-append S_gamma) with attractor-bound
    snap_state() and 2x-4x horizon ood_scale_eval() in float64.
  - DynamicalManifoldDomain(VerifiableDomain): strictly disjoint train/eval phrasing templates
    with deterministic RK4 ground-truth oracle (zero eval(), zero LLM-as-a-judge).
"""

from __future__ import annotations

import math
import re
from typing import Any, Sequence

import numpy as np

from helion.novus_rsi import _norm_q
from helion.novus_rsi_phase2 import VerifiableDomain, VerifiableProblem
from helion.novus_skill_modules import CompiledSkillModule, SkillRunResult

GMN_RULE_CARD: str = (
    "Observable Generative Manifold Network (GMN) rule: forecast chaotic Lorenz-63 trajectories "
    "directly in observation space via Takens delay embedding and Sugihara simplex projection "
    "over nearest-neighbor manifold states (open-loop forecast or closed-loop generative rollout)."
)

_NUM_RE = re.compile(r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")
_STATE_TUPLE_RE = re.compile(
    r"\(\s*([-+]?\d+(?:\.\d+)?)\s*,\s*([-+]?\d+(?:\.\d+)?)\s*,\s*([-+]?\d+(?:\.\d+)?)\s*\)"
)


def lorenz63_rhs(
    state: np.ndarray,
    sigma: float = 10.0,
    rho: float = 28.0,
    beta: float = 8.0 / 3.0,
) -> np.ndarray:
    x, y, z = float(state[0]), float(state[1]), float(state[2])
    return np.array([sigma * (y - x), x * (rho - z) - y, x * y - beta * z], dtype=np.float64)


def integrate_lorenz63(
    x0: Sequence[float] | np.ndarray,
    steps: int,
    dt: float = 0.01,
    sigma: float = 10.0,
    rho: float = 28.0,
    beta: float = 8.0 / 3.0,
) -> np.ndarray:
    """Integrate Lorenz '63 via classic 4th-order Runge-Kutta strictly in float64."""
    n = max(0, int(steps))
    traj = np.empty((n + 1, 3), dtype=np.float64)
    traj[0] = np.asarray(x0, dtype=np.float64)
    for t in range(n):
        s = traj[t]
        k1 = lorenz63_rhs(s, sigma, rho, beta)
        k2 = lorenz63_rhs(s + 0.5 * dt * k1, sigma, rho, beta)
        k3 = lorenz63_rhs(s + 0.5 * dt * k2, sigma, rho, beta)
        k4 = lorenz63_rhs(s + dt * k3, sigma, rho, beta)
        traj[t + 1] = s + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    return traj


def integrate_coupled_rossler(
    x0: Sequence[float] | np.ndarray,
    steps: int,
    dt: float = 0.05,
    a: float = 0.2,
    b: float = 0.2,
    c: float = 5.7,
) -> np.ndarray:
    """Integrate Rössler oscillator via float64 RK4 (extensible observable testbed)."""

    def _rhs(s: np.ndarray) -> np.ndarray:
        x, y, z = float(s[0]), float(s[1]), float(s[2])
        return np.array([-y - z, x + a * y, b + z * (x - c)], dtype=np.float64)

    n = max(0, int(steps))
    traj = np.empty((n + 1, 3), dtype=np.float64)
    traj[0] = np.asarray(x0, dtype=np.float64)
    for t in range(n):
        s = traj[t]
        k1 = _rhs(s)
        k2 = _rhs(s + 0.5 * dt * k1)
        k3 = _rhs(s + 0.5 * dt * k2)
        k4 = _rhs(s + dt * k3)
        traj[t + 1] = s + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    return traj


class DelayEmbedder:
    """Generalized observable delay embedding (Takens / Sauer / Deyle-Sugihara, zero latents)."""

    @staticmethod
    def embed_univariate(series: np.ndarray, dim: int = 5, tau: int = 2) -> np.ndarray:
        arr = np.asarray(series, dtype=np.float64).reshape(-1)
        e = int(dim)
        step = int(tau)
        if e < 1 or step < 1:
            raise ValueError(f"dim and tau must be >= 1, got dim={dim}, tau={tau}")
        n_rows = arr.size - (e - 1) * step
        if n_rows <= 0:
            raise ValueError(f"Series length {arr.size} too short for dim={e}, tau={step}")
        cols = [arr[(e - 1 - k) * step : (e - 1 - k) * step + n_rows] for k in range(e)]
        return np.column_stack(cols)

    @staticmethod
    def embed_multivariate(
        obs: np.ndarray,
        cols: Sequence[int],
        dim: int = 3,
        tau: int = 2,
    ) -> np.ndarray:
        mat = np.asarray(obs, dtype=np.float64)
        if mat.ndim != 2:
            raise ValueError(f"Expected 2D observable array, got shape {mat.shape}")
        parts = [DelayEmbedder.embed_univariate(mat[:, int(c)], dim=dim, tau=tau) for c in cols]
        return np.column_stack(parts)


def _ccm_cross_map_skill(
    source: np.ndarray,
    target: np.ndarray,
    dim: int = 5,
    tau: int = 2,
    n_eval: int = 200,
) -> float:
    """Compute CCM skill reconstructing `source` from `target`'s delay-embedded shadow manifold.

    High skill(source -> target) indicates `source` causally drives `target`.
    """
    emb = DelayEmbedder.embed_univariate(target, dim=dim, tau=tau)
    y = np.asarray(source, dtype=np.float64)[(dim - 1) * tau :]
    lib_len = emb.shape[0]
    k_nn = dim + 1
    if lib_len <= k_nn + 2 * dim * tau:
        return 0.0
    idx = np.linspace(0, lib_len - 1, min(int(n_eval), lib_len), dtype=int)
    preds = np.empty(idx.size, dtype=np.float64)
    theiler = dim * tau
    for i, qi in enumerate(idx):
        d = np.linalg.norm(emb - emb[qi], axis=1)
        lo = max(0, int(qi) - theiler)
        hi = min(lib_len, int(qi) + theiler + 1)
        d[lo:hi] = np.inf
        nn = np.argpartition(d, k_nn)[:k_nn]
        dn = d[nn]
        scale = max(float(dn.min()), 1e-12)
        w = np.exp(-dn / scale)
        w_sum = float(w.sum())
        preds[i] = float((w / w_sum) @ y[nn]) if w_sum > 0.0 else float(np.mean(y[nn]))
    if float(np.std(y[idx])) < 1e-12 or float(np.std(preds)) < 1e-12:
        return 0.0
    corr = float(np.corrcoef(y[idx], preds)[0, 1])
    return float(max(0.0, corr)) if math.isfinite(corr) else 0.0


def discover_gmn_graph(
    observables: np.ndarray,
    *,
    dim: int = 5,
    tau: int = 2,
    top_k: int = 2,
    min_skill: float = 0.50,
    n_eval: int = 200,
) -> dict[str, Any]:
    """Discover directed causal interaction adjacency matrix A[src, tgt] via pairwise CCM."""
    obs = np.asarray(observables, dtype=np.float64)
    if obs.ndim != 2 or obs.shape[1] < 2:
        raise ValueError(f"Expected [T, M>=2] observables, got {obs.shape}")
    m = obs.shape[1]
    ccm = np.zeros((m, m), dtype=np.float64)
    for src in range(m):
        for tgt in range(m):
            if src != tgt:
                ccm[src, tgt] = _ccm_cross_map_skill(obs[:, src], obs[:, tgt], dim=dim, tau=tau, n_eval=n_eval)
    adj = np.zeros((m, m), dtype=np.int64)
    predecessors: dict[int, list[int]] = {}
    for tgt in range(m):
        ranked = sorted(
            [(float(ccm[src, tgt]), src) for src in range(m) if src != tgt and ccm[src, tgt] >= min_skill],
            reverse=True,
        )[: max(1, int(top_k))]
        preds = [src for _, src in ranked]
        for src in preds:
            adj[src, tgt] = 1
        predecessors[tgt] = preds
    return {
        "ccm_matrix": ccm,
        "adjacency": adj,
        "predecessors": predecessors,
    }


DEFAULT_LORENZ_LIB_LEN: int = 8000


def _build_lorenz_library(
    burn_in: int = 500,
    lib_len: int = DEFAULT_LORENZ_LIB_LEN,
    dt: float = 0.01,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate canonical float64 Lorenz '63 observation library + held-out OOD attractor segment."""
    full = integrate_lorenz63([1.0, 1.0, 1.0], burn_in + lib_len + 1200, dt=dt)
    lib = full[burn_in : burn_in + lib_len].copy()
    ood_seg = full[burn_in + lib_len + 200 :].copy()
    return lib, ood_seg


class GMNSimplexModule(CompiledSkillModule):
    """Observable GMN compiled skill using Sugihara simplex projection in float64.

    Supports BOTH:
      - Open-loop forecast mode: direct h-step simplex map over the observation library.
      - Closed-loop generative mode: iterative 1-step shift-and-append S_gamma rollout with
        per-step attractor-bound snap_state() guarding numerical stability.
    """

    module_id = "mod_gmn_simplex_v1"
    fact_id = "skill_gmn_forecast"
    dtype = "float64"
    max_loops = 2048

    def __init__(self, lib_len: int = DEFAULT_LORENZ_LIB_LEN, dt: float = 0.01, k_neighbors: int = 6) -> None:
        self.dt = float(dt)
        self.k_neighbors = int(k_neighbors)
        self._lib, self._ood_seg = _build_lorenz_library(burn_in=500, lib_len=lib_len, dt=self.dt)
        self.weight_count = int(self._lib.size)  # 24,000 traceable observable coordinates
        self._bound_lo = self._lib.min(axis=0) - 5.0
        self._bound_hi = self._lib.max(axis=0) + 5.0

    def snap_state(self, state: np.ndarray, *, enabled: bool = True) -> np.ndarray:
        """Per-loop attractor-bound & finiteness projection in observation space."""
        if not enabled:
            return state
        arr = np.asarray(state, dtype=np.float64)
        if not np.isfinite(arr).all():
            arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        return np.clip(arr, self._bound_lo, self._bound_hi)

    def _simplex_map(self, query_state: np.ndarray, horizon: int) -> np.ndarray:
        h = max(1, int(horizon))
        base = self._lib[:-h]
        fut = self._lib[h:]
        d = np.linalg.norm(base - query_state, axis=1)
        k = min(self.k_neighbors, base.shape[0] - 1)
        nn = np.argpartition(d, k)[:k]
        dn = d[nn]
        scale = max(float(dn.min()), 1e-12)
        w = np.exp(-dn / scale)
        w_sum = float(w.sum())
        return (w / w_sum) @ fut[nn] if w_sum > 0.0 else np.mean(fut[nn], axis=0)

    def forecast(self, state: Sequence[float] | np.ndarray, horizon: int) -> np.ndarray:
        """Open-loop direct h-step Sugihara simplex forecast in float64."""
        s0 = self.snap_state(np.asarray(state, dtype=np.float64), enabled=True)
        return self.snap_state(self._simplex_map(s0, horizon), enabled=True)

    def generate(
        self,
        state: Sequence[float] | np.ndarray,
        horizon: int,
        *,
        snap: bool = True,
        inject_fp_noise: float = 0.0,
    ) -> np.ndarray:
        """Closed-loop iterative 1-step generative rollout (shift-and-append S_gamma)."""
        s = np.asarray(state, dtype=np.float64).copy()
        for _ in range(max(1, int(horizon))):
            s, _ = self.step(s, snap=snap, inject_fp_noise=inject_fp_noise)
        return s

    def step(
        self,
        state: np.ndarray,
        *,
        snap: bool = True,
        inject_fp_noise: float = 0.0,
    ) -> tuple[np.ndarray, bool]:
        nxt = self._simplex_map(state, horizon=1)
        if inject_fp_noise > 0.0:
            nxt = nxt + inject_fp_noise * np.array([1.0, -1.0, 0.5], dtype=np.float64)
        if snap:
            nxt = self.snap_state(nxt, enabled=True)
        return nxt, bool(np.isfinite(nxt).all())

    def extract_operands(self, question: str) -> dict[str, Any] | None:
        m_st = _STATE_TUPLE_RE.search(question)
        if not m_st:
            return None
        x, y, z = float(m_st.group(1)), float(m_st.group(2)), float(m_st.group(3))
        # Match step horizon ("5 steps", "after 6 simplex steps", "forward 8 steps")
        m_h = re.search(r"(\d+)\s+(?:simplex\s+|rk4\s+|manifold\s+)?steps?", question, re.I)
        if not m_h:
            nums = [_NUM_RE.findall(question)]
            if len(nums[0]) < 4:
                return None
            h = int(round(float(nums[0][-1])))
        else:
            h = int(m_h.group(1))
        if h < 1 or h > self.max_loops:
            return None
        ql = question.lower()
        mode = "generative" if ("generative" in ql or "closed-loop" in ql or "rollout" in ql) else "forecast"
        coord = 0
        if re.search(r"\by\s+(?:observable|coordinate|state|value)\b", ql):
            coord = 1
        elif re.search(r"\bz\s+(?:observable|coordinate|state|value)\b", ql):
            coord = 2
        return {"x": x, "y": y, "z": z, "steps": h, "mode": mode, "coord": coord}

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
        s0 = np.array([args["x"], args["y"], args["z"]], dtype=np.float64)
        h = int(args["steps"])
        mode = str(args["mode"])
        coord = int(args["coord"])
        if mode == "generative":
            s_out = self.generate(s0, h, snap=snap, inject_fp_noise=inject_fp_noise)
            loops = h
        else:
            s_out = self.forecast(s0, h)
            loops = 1
        val = float(s_out[coord])
        converged = bool(np.isfinite(s_out).all())
        return SkillRunResult(
            answer=f"{val:.4f}",
            value=val,
            module_id=self.module_id,
            fact_id=self.fact_id,
            loops=loops,
            dtype="float64",
            converged=converged,
            snapping_enabled=snap,
            extracted_args=args,
        )

    def ood_scale_eval(
        self,
        scale_factors: tuple[int, ...] = (2, 4),
        seed: int = 101,
    ) -> dict[str, Any]:
        """Verify 2x-4x longer horizons (h=10, h=20) on unseen on-attractor initial states."""
        rng = np.random.default_rng(seed)
        passed = total = max_loops_used = 0
        for sf in scale_factors:
            h = 5 * int(sf)  # 2x -> 10 steps, 4x -> 20 steps
            for mode in ("forecast", "generative"):
                idx = int(rng.integers(0, self._ood_seg.shape[0] - h - 5))
                s0 = self._ood_seg[idx]
                gt_x = float(integrate_lorenz63(s0, h, dt=self.dt)[h, 0])
                q = (
                    f"Run closed-loop {mode} GMN rollout for {h} steps on Lorenz-63 "
                    f"from ({s0[0]:.2f}, {s0[1]:.2f}, {s0[2]:.2f}) and report x coordinate."
                    if mode == "generative"
                    else f"Forecast Lorenz-63 x coordinate after {h} steps from initial state "
                    f"({s0[0]:.2f}, {s0[1]:.2f}, {s0[2]:.2f}) using GMN simplex."
                )
                res = self.run(q)
                total += 1
                if res is not None:
                    max_loops_used = max(max_loops_used, res.loops)
                    passed += int(self.verify(gt_x, res, abs_tol=1.0))
        return {
            "passed": passed,
            "total": total,
            "pass_rate": round(passed / max(total, 1), 4),
            "max_loops_used": max_loops_used,
            "dtype": "float64",
        }


class DynamicalManifoldDomain(VerifiableDomain):
    """Verifiable continuous dynamical-systems domain grounded in float64 RK4 Lorenz '63."""

    name = "dynamical_manifold"
    _RULE_CARDS: dict[str, str] = {"skill_gmn_forecast": GMN_RULE_CARD}

    _TRAIN_TEMPLATES: tuple[str, ...] = (
        "Forecast Lorenz-63 x coordinate after {h} steps from initial state ({x:.2f}, {y:.2f}, {z:.2f}) using GMN simplex.",
        "Run closed-loop generative GMN rollout for {h} steps on Lorenz-63 from ({x:.2f}, {y:.2f}, {z:.2f}) and report x.",
        "Predict Lorenz-63 x state {h} steps ahead from ({x:.2f}, {y:.2f}, {z:.2f}) via Takens simplex manifold.",
        "Using observable manifold simplex, evolve Lorenz-63 from ({x:.2f}, {y:.2f}, {z:.2f}) for {h} steps to find x.",
    )
    _EVAL_TEMPLATES: tuple[str, ...] = (
        "Estimate the Lorenz-63 x observable {h} steps forward from state ({x:.2f}, {y:.2f}, {z:.2f}) with GMN.",
        "Project Lorenz-63 forward {h} steps in generative manifold mode starting at ({x:.2f}, {y:.2f}, {z:.2f}); give x.",
        "Compute the future Lorenz-63 x value after {h} simplex steps from ({x:.2f}, {y:.2f}, {z:.2f}).",
        "Advance observed Lorenz-63 attractor point ({x:.2f}, {y:.2f}, {z:.2f}) by {h} steps via GMN simplex; report x.",
    )

    def __init__(self, lib_len: int = DEFAULT_LORENZ_LIB_LEN, dt: float = 0.01) -> None:
        self.dt = float(dt)
        _, self._ood_seg = _build_lorenz_library(burn_in=500, lib_len=lib_len, dt=self.dt)
        self.assert_template_disjointness()

    def rule_cards(self) -> dict[str, str]:
        return dict(self._RULE_CARDS)

    def assert_template_disjointness(self) -> None:
        tr = {_norm_q(t) for t in self._TRAIN_TEMPLATES}
        ev = {_norm_q(t) for t in self._EVAL_TEMPLATES}
        overlap = tr & ev
        assert not overlap, f"DynamicalManifoldDomain template overlap: {sorted(overlap)}"

    def sample_problems(self, split: str, n: int, seed: int | None = None) -> list[VerifiableProblem]:
        if split not in ("train", "eval"):
            raise ValueError(f"split must be 'train' or 'eval', got {split!r}")
        rng = np.random.default_rng(seed)
        pool = self._TRAIN_TEMPLATES if split == "train" else self._EVAL_TEMPLATES
        probs: list[VerifiableProblem] = []
        for i in range(max(0, int(n))):
            tmpl = pool[i % len(pool)]
            h = int(rng.choice([3, 4, 5, 6, 8]))
            idx = int(rng.integers(0, self._ood_seg.shape[0] - h - 10))
            s0 = self._ood_seg[idx]
            gt_x = float(integrate_lorenz63(s0, h, dt=self.dt)[h, 0])
            q = tmpl.format(h=h, x=float(s0[0]), y=float(s0[1]), z=float(s0[2]))
            probs.append(
                VerifiableProblem(
                    domain=self.name,
                    family="skill_gmn_forecast",
                    task_id=f"gmn_{split}_{int(rng.integers(100000, 999999))}_{i}",
                    split=split,
                    target_fact_id="skill_gmn_forecast",
                    question=q,
                    expected_value=gt_x,
                    expected_text=f"{gt_x:.4f}",
                    unit="",
                    abs_tol=1.0,
                    rel_tol=0.0,
                )
            )
        return probs

    def ood_scale_eval(
        self,
        scale_factors: tuple[int, ...] = (2, 4),
        n_per_scale: int = 4,
        seed: int = 101,
    ) -> list[VerifiableProblem]:
        rng = np.random.default_rng(seed)
        probs: list[VerifiableProblem] = []
        idx_out = 0
        for sf in scale_factors:
            h = 5 * int(sf)
            for k in range(max(1, int(n_per_scale))):
                tmpl = self._EVAL_TEMPLATES[k % len(self._EVAL_TEMPLATES)]
                idx = int(rng.integers(0, self._ood_seg.shape[0] - h - 10))
                s0 = self._ood_seg[idx]
                gt_x = float(integrate_lorenz63(s0, h, dt=self.dt)[h, 0])
                q = tmpl.format(h=h, x=float(s0[0]), y=float(s0[1]), z=float(s0[2]))
                probs.append(
                    VerifiableProblem(
                        domain=self.name,
                        family="skill_gmn_forecast",
                        task_id=f"gmn_ood_{sf}x_{idx_out}",
                        split="eval",
                        target_fact_id="skill_gmn_forecast",
                        question=q,
                        expected_value=gt_x,
                        expected_text=f"{gt_x:.4f}",
                        unit="",
                        abs_tol=1.0,
                        rel_tol=0.0,
                    )
                )
                idx_out += 1
        return probs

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
        return (abs(val - problem.expected_value) <= problem.abs_tol), problem.expected_text
