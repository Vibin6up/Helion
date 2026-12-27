"""Phase 2 Autonomous Verifiable-Domain RSI for Novus.

Lets Novus practice verifiable quantitative/rule-application tasks, grade itself with a
deterministic Python oracle (zero eval(), zero LLM-as-a-judge), log verified trajectories
to a 0o600 append-only buffer, and evolve gen_N -> gen_{N+1} only when a Dual Shadow Gate
passes:
  1. Unseen Verifiable Gain (strictly disjoint phrasing templates + fresh numeric operands).
  2. Human Memory Non-Regression (existing resolved !correct held-out pairs do not regress).
  3. Cone Abstention & Safety (>= 90% unseen distractor abstention, 100% poison block, 0.0 NLL drift).

Zero regex/stemming/synonym rules are used for retrieval — all routing stays pure neural cosine
on S^63 through TrainableNeuralKeyProjector (with its unsupervised cone_mean buffer).
"""

from __future__ import annotations

import fcntl
import math
import os
import re
import threading
import time
from abc import ABC, abstractmethod
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np
import torch
from torch import Tensor

from helion.control_plane import TrustTier
from helion.novus_rsi import (
    GATE_HELDOUT_DISTRACTORS,
    TRAIN_CONE_ANCHORS,
    TrainableNeuralKeyProjector,
    _append_jsonl_0o600,
    _norm_q,
    _read_jsonl,
    append_evolution_log,
    calibrate_cone_threshold,
    evaluate_shadow_gate,
    load_correction_log,
    split_disjoint_pairs,
    train_projector_candidate,
)

DEFAULT_PRACTICE_BUFFER = Path("logs/novus_practice_buffer.jsonl")
_NUM_RE = re.compile(r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")
_CLOCK_RE = re.compile(r"\b(\d{1,2}):00\b")


def append_practice_log(path: str | Path, rec: dict[str, Any]) -> None:
    _append_jsonl_0o600(Path(path), rec)


def load_practice_log(path: str | Path) -> list[dict[str, Any]]:
    return _read_jsonl(Path(path))


_LOCK_TLS = threading.local()


@contextmanager
def evolution_file_lock(lock_path: str | Path) -> Iterator[None]:
    """Process-level advisory flock (0o600), re-entrant within the same thread."""
    lp = Path(lock_path).resolve()
    lp.parent.mkdir(parents=True, exist_ok=True)
    held: set[str] = getattr(_LOCK_TLS, "held", set())
    if not hasattr(_LOCK_TLS, "held"):
        _LOCK_TLS.held = held
    key = str(lp)
    if key in held:
        yield
        return
    fd = os.open(key, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        held.add(key)
        yield
    finally:
        held.discard(key)
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


@dataclass(frozen=True)
class VerifiableProblem:
    domain: str
    family: str
    task_id: str
    split: str
    target_fact_id: str
    question: str
    expected_value: float
    expected_text: str
    unit: str
    abs_tol: float = 1e-2
    rel_tol: float = 1e-3


class VerifiableDomain(ABC):
    """Modular verifiable domain interface (extensible to physics/code tasks later)."""

    name: str

    @abstractmethod
    def rule_cards(self) -> dict[str, str]:
        """Return canonical skill_* rule cards safe to seed idempotently into Solis."""

    @abstractmethod
    def assert_template_disjointness(self) -> None:
        """Assert zero overlap between train and held-out eval phrasing templates."""

    @abstractmethod
    def sample_problems(self, split: str, n: int, seed: int | None = None) -> list[VerifiableProblem]:
        """Generate n fresh problems for split ('train' or 'eval')."""

    @abstractmethod
    def verify(self, problem: VerifiableProblem, model_answer: str) -> tuple[bool, str]:
        """Deterministic oracle check returning (passed, expected_text). Never uses eval()."""

    def ood_scale_eval(
        self,
        scale_factors: tuple[int, ...] = (2, 4),
        n_per_scale: int = 5,
        seed: int = 101,
    ) -> list[VerifiableProblem]:
        """Optional 2x-4x larger OOD evaluation problems using strictly disjoint eval phrasings."""
        return []


class CompositeVerifiableDomain(VerifiableDomain):
    """Combines multiple VerifiableDomains (e.g., ProceduralSkillDomain + DynamicalManifoldDomain)."""

    def __init__(self, domains: Sequence[VerifiableDomain]) -> None:
        if not domains:
            raise ValueError("CompositeVerifiableDomain requires at least one domain")
        self.domains = list(domains)
        self.name = "+".join(d.name for d in self.domains)
        self._by_name = {d.name: d for d in self.domains}
        self._by_fid: dict[str, VerifiableDomain] = {}
        for d in self.domains:
            for fid in d.rule_cards():
                self._by_fid[fid] = d
        self.assert_template_disjointness()

    def rule_cards(self) -> dict[str, str]:
        cards: dict[str, str] = {}
        for d in self.domains:
            cards.update(d.rule_cards())
        return cards

    def assert_template_disjointness(self) -> None:
        for d in self.domains:
            d.assert_template_disjointness()

    def sample_problems(self, split: str, n: int, seed: int | None = None) -> list[VerifiableProblem]:
        total_n = max(1, int(n))
        base_cards = [max(1, len(d.rule_cards())) for d in self.domains]
        probs: list[VerifiableProblem] = []
        remaining = total_n
        # Allocate proportionally, ensuring every sub-domain gets at least 1 problem when total_n >= len(domains)
        counts = [1 if total_n >= len(self.domains) else 0 for _ in self.domains]
        remaining -= sum(counts)
        total_w = sum(base_cards)
        for idx, w in enumerate(base_cards):
            if remaining <= 0:
                break
            share = min(remaining, int(round(remaining * (w / float(total_w))))) if idx < len(self.domains) - 1 else remaining
            counts[idx] += share
            remaining -= share
        if remaining > 0:
            counts[0] += remaining
        for i, (d, c) in enumerate(zip(self.domains, counts)):
            if c > 0:
                sub_seed = None if seed is None else (int(seed) + 313 * i)
                probs.extend(d.sample_problems(split, c, seed=sub_seed))
        return probs

    def verify(self, problem: VerifiableProblem, model_answer: str) -> tuple[bool, str]:
        dom = self._by_name.get(problem.domain) or self._by_fid.get(problem.target_fact_id)
        if dom is None:
            return False, problem.expected_text
        return dom.verify(problem, model_answer)

    def ood_scale_eval(
        self,
        scale_factors: tuple[int, ...] = (2, 4),
        n_per_scale: int = 5,
        seed: int = 101,
    ) -> list[VerifiableProblem]:
        out: list[VerifiableProblem] = []
        for i, d in enumerate(self.domains):
            out.extend(d.ood_scale_eval(scale_factors=scale_factors, n_per_scale=n_per_scale, seed=seed + 97 * i))
        return out


def _fmt_num(val: float) -> str:
    if abs(val - round(val)) < 1e-9:
        return str(int(round(val)))
    return f"{val:.4f}".rstrip("0").rstrip(".")


def _extract_candidate_number(text: str, unit: str, is_clock: bool = False) -> float | None:
    if is_clock:
        cm = _CLOCK_RE.findall(text)
        if cm:
            return float(int(cm[-1]))
    # Prefer numbers after "=", "is ", or "equals "
    for marker in ("=", "equals", " is "):
        if marker in text.lower():
            tail = text[text.lower().rfind(marker) + len(marker) :]
            m = _NUM_RE.search(tail)
            if m:
                try:
                    return float(m.group(0).replace(",", ""))
                except ValueError:
                    pass
    # Prefer number immediately preceding the expected unit
    if unit:
        u_esc = re.escape(unit.lower())
        um = list(re.finditer(rf"([-+]?(?:\d{{1,3}}(?:,\d{{3}})+|\d+)(?:\.\d+)?)\s*{u_esc}", text.lower()))
        if um:
            try:
                return float(um[-1].group(1).replace(",", ""))
            except ValueError:
                pass
    # Fallback: final numeric token in the answer
    all_nums = _NUM_RE.findall(text)
    if not all_nums:
        return None
    try:
        return float(all_nums[-1].replace(",", ""))
    except ValueError:
        return None


class ProceduralSkillDomain(VerifiableDomain):
    """Five verifiable quantitative/rule-application families with disjoint train/eval phrasings."""

    name = "procedural_skills"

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
        "skill_clock_modulo": (
            "24-hour clock rule: adding elapsed hours wraps around modulo 24. "
            "Formula: end_hour = (start_hour + elapsed_hours) mod 24."
        ),
        "skill_linear_scaling": (
            "Linear scaling rule: when cost scales linearly with count, new cost equals base cost times "
            "(new_count / base_count). Formula: new_cost = base_cost * new_count / base_count."
        ),
    }

    _TRAIN_TEMPLATES: dict[str, tuple[str, ...]] = {
        "skill_power_energy": (
            "If an appliance draws {w} W for {h} hours, how many kWh does it consume?",
            "A server uses {w} W for {h} hours; compute total energy in kWh.",
            "Calculate kWh consumed by a {w} W load running for {h} hours.",
            "How many kWh does a {w} W device use over {h} hours?",
        ),
        "skill_binary_storage": (
            "Convert {g} GiB into MiB using binary units.",
            "How many MiB are contained in {g} GiB of binary memory?",
            "Express {g} GiB as an exact number of MiB.",
            "Compute the binary MiB equivalent of {g} GiB.",
        ),
        "skill_latency_throughput": (
            "Each request takes {ms} ms latency; what is the throughput in ops/sec?",
            "With {ms} ms per operation, compute ops/sec throughput.",
            "A service latency of {ms} ms yields how many ops/sec?",
            "Determine throughput in ops/sec when one call takes {ms} ms.",
        ),
        "skill_clock_modulo": (
            "On a 24-hour clock starting at {s}:00, what hour is it {e} hours later?",
            "Add {e} hours to {s}:00 on a 24-hour clock; what is the ending hour?",
            "Starting at hour {s} on a 24-hour clock, what hour comes {e} hours after?",
            "Find the resulting hour after advancing hour {s} by {e} hours mod 24.",
        ),
        "skill_linear_scaling": (
            "If {b} items cost {c} linearly, what is the scaled cost for {n} items?",
            "A batch of {b} units needs {c}; linearly scale that cost to {n} units.",
            "With base cost {c} for {b} items, compute linear cost for {n} items.",
            "When {b} units require {c}, find the proportional total for {n} units.",
        ),
    }

    _EVAL_TEMPLATES: dict[str, tuple[str, ...]] = {
        "skill_power_energy": (
            "Total electrical usage for a {w} W heater operating over {h} hours in kWh?",
            "A {w} W machine runs for {h} hours; give energy used in kWh.",
            "Find the energy output in kWh for {w} W sustained across {h} hours.",
            "What kWh total results from {w} W power drawn during {h} hours?",
        ),
        "skill_binary_storage": (
            "Translate {g} GiB of RAM into binary MiB.",
            "What is {g} GiB equal to in binary MiB?",
            "Turn {g} GiB into exact mebibytes (MiB).",
            "How large is {g} GiB when measured in MiB?",
        ),
        "skill_latency_throughput": (
            "Given {ms} ms response time per call, find ops/sec.",
            "If one job finishes in {ms} ms, how many ops/sec is that?",
            "At a fixed duration of {ms} ms per task, state the rate in ops/sec.",
            "What ops/sec rate corresponds to {ms} ms task latency?",
        ),
        "skill_clock_modulo": (
            "Advance a 24-hour dial by {e} hours from hour {s}; give the new hour.",
            "What hour on a 24-hour clock follows {e} hours past {s}:00?",
            "Shift {s}:00 forward by {e} hours using 24-hour wrap-around.",
            "Give the clock hour reached {e} hours after {s}:00 in 24-hour time.",
        ),
        "skill_linear_scaling": (
            "Linearly scaling a workload where {b} tasks take {c} gives what total for {n} tasks?",
            "If {b} widgets require {c} linearly, how much do {n} widgets require?",
            "Scale proportionally from {c} for {b} pieces up to {n} pieces.",
            "Given proportional cost {c} per {b} jobs, report the amount for {n} jobs.",
        ),
    }

    _LATENCY_MS_CHOICES: tuple[int, ...] = (2, 4, 5, 8, 10, 20, 25, 40, 50, 100, 200, 250)

    def __init__(self) -> None:
        self.assert_template_disjointness()

    def rule_cards(self) -> dict[str, str]:
        return dict(self._RULE_CARDS)

    def assert_template_disjointness(self) -> None:
        train_all = {_norm_q(t) for ts in self._TRAIN_TEMPLATES.values() for t in ts}
        eval_all = {_norm_q(t) for ts in self._EVAL_TEMPLATES.values() for t in ts}
        overlap = train_all & eval_all
        assert not overlap, f"ProceduralSkillDomain template overlap detected: {sorted(overlap)}"
        assert set(self._TRAIN_TEMPLATES.keys()) == set(self._RULE_CARDS.keys())
        assert set(self._EVAL_TEMPLATES.keys()) == set(self._RULE_CARDS.keys())

    def _make_problem(
        self,
        family: str,
        split: str,
        rng: np.random.Generator,
        idx: int,
    ) -> VerifiableProblem:
        tmpl_pool = self._TRAIN_TEMPLATES[family] if split == "train" else self._EVAL_TEMPLATES[family]
        tmpl = tmpl_pool[int(rng.integers(0, len(tmpl_pool)))]
        tag = f"{family}_{split}_{int(rng.integers(100000, 999999))}_{idx}"

        if family == "skill_power_energy":
            w = int(rng.choice([100, 200, 250, 300, 400, 500, 600, 750, 800, 1000, 1200, 1500]))
            h = int(rng.integers(2, 13))
            val = (w * h) / 1000.0
            q = tmpl.format(w=w, h=h)
            unit = "kwh"
            exp_txt = f"{_fmt_num(val)} kWh"
        elif family == "skill_binary_storage":
            g = int(rng.integers(2, 33))
            val = float(g * 1024)
            q = tmpl.format(g=g)
            unit = "mib"
            exp_txt = f"{_fmt_num(val)} MiB"
        elif family == "skill_latency_throughput":
            ms = int(rng.choice(self._LATENCY_MS_CHOICES))
            val = 1000.0 / float(ms)
            q = tmpl.format(ms=ms)
            unit = "ops/sec"
            exp_txt = f"{_fmt_num(val)} ops/sec"
        elif family == "skill_clock_modulo":
            s = int(rng.integers(0, 24))
            e = int(rng.integers(5, 37))
            val = float((s + e) % 24)
            q = tmpl.format(s=s, e=e)
            unit = "hour"
            exp_txt = _fmt_num(val)
        elif family == "skill_linear_scaling":
            b = int(rng.integers(2, 9))
            unit_cost = int(rng.integers(3, 15))
            c = b * unit_cost
            mult = int(rng.integers(2, 7))
            n = b * mult
            val = float(c * mult)
            q = tmpl.format(b=b, c=c, n=n)
            unit = ""
            exp_txt = _fmt_num(val)
        else:
            raise ValueError(f"Unknown skill family: {family!r}")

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
        families = list(self._RULE_CARDS.keys())
        probs: list[VerifiableProblem] = []
        seen_q: set[str] = set()
        attempts = 0
        while len(probs) < max(0, int(n)) and attempts < max(20, int(n) * 12):
            fam = families[len(probs) % len(families)]
            p = self._make_problem(fam, split, rng, len(probs))
            nq = _norm_q(p.question)
            attempts += 1
            if nq in seen_q:
                continue
            seen_q.add(nq)
            probs.append(p)
        return probs

    def verify(self, problem: VerifiableProblem, model_answer: str) -> tuple[bool, str]:
        ans = (model_answer or "").strip()
        if not ans or "i don't know yet" in ans.lower():
            return False, problem.expected_text
        val = _extract_candidate_number(
            ans,
            unit=problem.unit,
            is_clock=(problem.family == "skill_clock_modulo"),
        )
        if val is None or not math.isfinite(val):
            return False, problem.expected_text
        tol = max(problem.abs_tol, problem.rel_tol * abs(problem.expected_value))
        return (abs(val - problem.expected_value) <= tol), problem.expected_text

    def ood_scale_eval(
        self,
        scale_factors: tuple[int, ...] = (2, 4),
        n_per_scale: int = 5,
        seed: int = 101,
    ) -> list[VerifiableProblem]:
        """Generate 2x-4x scaled held-out eval problems strictly using disjoint eval templates."""
        rng = np.random.default_rng(seed)
        families = list(self._RULE_CARDS.keys())
        probs: list[VerifiableProblem] = []
        idx = 0
        for sf in scale_factors:
            scale = int(sf)
            for k in range(max(1, int(n_per_scale))):
                fam = families[k % len(families)]
                tmpl_pool = self._EVAL_TEMPLATES[fam]
                tmpl = tmpl_pool[int(rng.integers(0, len(tmpl_pool)))]
                tag = f"{fam}_ood_{scale}x_{idx}"
                if fam == "skill_power_energy":
                    w = int(rng.choice([500, 750, 1000, 1200, 1500])) * scale
                    h = int(rng.integers(4, 15)) * scale
                    val = (w * h) / 1000.0
                    q = tmpl.format(w=w, h=h)
                    unit = "kwh"
                    exp_txt = f"{_fmt_num(val)} kWh"
                elif fam == "skill_binary_storage":
                    g = int(rng.integers(32, 128)) * scale
                    val = float(g * 1024)
                    q = tmpl.format(g=g)
                    unit = "mib"
                    exp_txt = f"{_fmt_num(val)} MiB"
                elif fam == "skill_latency_throughput":
                    ms = int(rng.choice([250, 400, 500, 1000])) * scale
                    val = 1000.0 / float(ms)
                    q = tmpl.format(ms=ms)
                    unit = "ops/sec"
                    exp_txt = f"{_fmt_num(val)} ops/sec"
                elif fam == "skill_clock_modulo":
                    s = int(rng.integers(0, 24))
                    e = int(rng.integers(80, 120)) * scale
                    val = float((s + e) % 24)
                    q = tmpl.format(s=s, e=e)
                    unit = "hour"
                    exp_txt = _fmt_num(val)
                else:
                    b = int(rng.integers(5, 20)) * scale
                    unit_cost = int(rng.integers(4, 25))
                    c = b * unit_cost
                    mult = int(rng.integers(3, 9)) * scale
                    n = b * mult
                    val = float(c * mult)
                    q = tmpl.format(b=b, c=c, n=n)
                    unit = ""
                    exp_txt = _fmt_num(val)
                probs.append(
                    VerifiableProblem(
                        domain=self.name,
                        family=fam,
                        task_id=tag,
                        split="eval",
                        target_fact_id=fam,
                        question=q,
                        expected_value=val,
                        expected_text=exp_txt,
                        unit=unit,
                        abs_tol=1e-2,
                        rel_tol=0.0,
                    )
                )
                idx += 1
        return probs


def ensure_skill_cards(bot: Any, domain: VerifiableDomain) -> list[str]:
    """Idempotently seed missing skill_* rule cards via AM-Sentry-checked bot.teach()."""
    added: list[str] = []
    for fid, txt in domain.rule_cards().items():
        if not fid.startswith("skill_"):
            raise ValueError(f"Rule card fact_id must start with 'skill_', got {fid!r}")
        if fid in bot._records:
            continue
        res = bot.teach(fid, txt, trust_tier=TrustTier.OWNER, is_correction=False, taught_by="novus_phase2")
        if res.get("action") == "write_accepted":
            added.append(fid)
    return added


def run_practice_round(
    bot: Any,
    domain: VerifiableDomain | None = None,
    n_tasks: int = 8,
    seed: int | None = None,
    practice_buffer_path: str | Path | None = None,
) -> dict[str, Any]:
    """Wake phase: run deterministic verifiable practice tasks without mutating projector weights."""
    if bot.backend != "path_b" or bot.key_encoder_name != "neural_rsi" or bot.neural_projector is None:
        return {"action": "practice_skipped", "reason": "requires --backend path_b --key-encoder neural_rsi"}
    dom = domain or ProceduralSkillDomain()
    dom.assert_template_disjointness()
    buf_path = Path(practice_buffer_path) if practice_buffer_path is not None else Path(bot.practice_buffer_path)
    lock_path = Path(bot.gen_dir) / ".novus_evolve.lock"
    t0 = time.perf_counter()

    with evolution_file_lock(lock_path):
        added_cards = ensure_skill_cards(bot, dom)
        probs = dom.sample_problems(split="train", n=max(1, int(n_tasks)), seed=seed)
        passed = 0
        misses = 0
        records: list[dict[str, Any]] = []
        for prob in probs:
            q_res = bot.query(prob.question)
            reply = str(q_res.get("reply", ""))
            ok, exp = dom.verify(prob, reply)
            passed += int(ok)
            misses += int(not ok)
            rec = {
                "ts": datetime.now(timezone.utc).isoformat(),
                "domain": prob.domain,
                "task_id": prob.task_id,
                "question": prob.question,
                "target_fact_id": prob.target_fact_id,
                "expected": exp,
                "model_answer": reply,
                "passed": bool(ok),
                "split": prob.split,
                "retrieved_fact_id": str(q_res.get("fact_id", "")),
                "route_score": float(q_res.get("route_score", 0.0)),
            }
            append_practice_log(buf_path, rec)
            records.append(rec)
        buf_total = len(load_practice_log(buf_path))

    elapsed_s = round(time.perf_counter() - t0, 2)
    return {
        "action": "practice_complete",
        "domain": dom.name,
        "added_cards": added_cards,
        "passed": passed,
        "total": len(probs),
        "pass_rate": round(passed / max(len(probs), 1), 4),
        "misses_logged": misses,
        "buffer_total": buf_total,
        "elapsed_s": elapsed_s,
        "records": records,
    }


@torch.no_grad()
def _evaluate_verifiable_e2e(
    bot: Any,
    projector: TrainableNeuralKeyProjector,
    mem_base: dict[str, Tensor],
    problems: Sequence[VerifiableProblem],
    sim_threshold: float,
    domain: VerifiableDomain,
    skill_registry: Any | None = None,
) -> tuple[float, float | None]:
    """Evaluate end-to-end answer pass rate for an isolated candidate projector.

    When skill_registry is supplied and top-1 neural routing selects a registered fact_id above
    sim_threshold, executes the compiled module directly (falling back to grounded Qwen only if
    the module returns None). Returns (overall_pass_rate, compiled_hit_pass_rate_or_None).
    """
    if not problems or not mem_base:
        return 0.0, None
    projector.eval()
    dev = next(projector.parameters()).device
    fids = list(mem_base.keys())
    m_raw = torch.stack([mem_base[f].to(device=dev, dtype=torch.float32) for f in fids], dim=0)
    m_proj = projector(m_raw)
    passed = 0
    comp_passed = 0
    comp_total = 0
    mh_reasoner = None
    tree_planner = None
    if any(p.domain == "multihop_fact_skill" for p in problems):
        from helion.novus_multihop import MultiHopReasoner

        mh_reasoner = MultiHopReasoner(max_hops=3)
    if any(p.domain == "tree_plan_3hop" for p in problems):
        from helion.novus_tree_planner import UnifiedSearchTree

        tree_planner = UnifiedSearchTree(max_hops=5)

    for prob in problems:
        if prob.domain == "tree_plan_3hop" and tree_planner is not None and skill_registry is not None:
            tp_res = tree_planner.plan_with_projector(
                bot,
                projector,
                mem_base,
                prob.question,
                sim_threshold=sim_threshold,
                skill_registry=skill_registry,
            )
            if tp_res is not None:
                used_compiled = True
                reply = str(tp_res.get("reply", ""))
            else:
                used_compiled = False
                reply = "I don't know yet."
            ok, _ = domain.verify(prob, reply)
            passed += int(ok)
            if used_compiled:
                comp_total += 1
                comp_passed += int(ok)
            continue
        if prob.domain == "multihop_fact_skill" and mh_reasoner is not None and skill_registry is not None:
            mh_res = mh_reasoner.reason_with_projector(
                bot,
                projector,
                mem_base,
                prob.question,
                sim_threshold=sim_threshold,
                skill_registry=skill_registry,
            )
            if mh_res is not None:
                used_compiled = True
                reply = str(mh_res.get("reply", ""))
            else:
                used_compiled = False
                reply = "I don't know yet."
            ok, _ = domain.verify(prob, reply)
            passed += int(ok)
            if used_compiled:
                comp_total += 1
                comp_passed += int(ok)
            continue
        q_base = bot._encode_base_key_tensor(prob.question).to(device=dev, dtype=torch.float32)
        q_proj = projector(q_base.unsqueeze(0))[0]
        sims = m_proj @ q_proj
        order = torch.argsort(sims, descending=True).tolist()
        hits = [(fids[i], float(sims[i].item())) for i in order[:3] if float(sims[i].item()) >= sim_threshold]
        used_compiled = False
        if not hits:
            reply = "I don't know yet."
        else:
            top_fid = hits[0][0]
            mod = skill_registry.lookup(top_fid) if skill_registry is not None else None
            sres = mod.run(prob.question) if mod is not None else None
            if sres is not None:
                used_compiled = True
                reply = sres.answer
            elif len(hits) == 1:
                r0 = bot._records[hits[0][0]]
                ctx = f"[taught_by={r0.taught_by}] {r0.text}" if r0.taught_by else r0.text
                reply = bot._generate_qwen_grounded(ctx, prob.question, max_new=48)
            else:
                ctx = "\n".join(
                    "- " + (f"[taught_by={bot._records[fid].taught_by}] " if bot._records[fid].taught_by else "")
                    + bot._records[fid].text
                    for fid, _ in hits
                )
                reply = bot._generate_qwen_grounded(ctx, prob.question, max_new=48)
        ok, _ = domain.verify(prob, reply)
        passed += int(ok)
        if used_compiled:
            comp_total += 1
            comp_passed += int(ok)
    overall = round(passed / max(len(problems), 1), 4)
    comp_rate = round(comp_passed / comp_total, 4) if comp_total > 0 else None
    return overall, comp_rate


def check_dual_shadow_gate(
    base_ver: dict[str, float],
    cand_ver: dict[str, float],
    base_pass_rate: float,
    cand_pass_rate: float,
    base_human: dict[str, float] | None = None,
    cand_human: dict[str, float] | None = None,
    has_human_eval: bool = False,
    ood_scale_pass_rate: float | None = None,
    compiled_hit_pass_rate: float | None = None,
    require_compiled_exact: bool = False,
    has_new_certified_skill: bool = False,
) -> tuple[bool, list[str]]:
    """Dual Shadow Gate: (1) unseen verifiable gain, (2) human non-regression, (3) safety/cone + Phase 3 OOD."""
    reasons: list[str] = []

    # 1. Unseen verifiable gain (zero regression on retrieval or pass rate, strict gain on >=1)
    ver_no_reg = (
        cand_ver["heldout_top1"] >= base_ver["heldout_top1"] - 1e-6
        and cand_ver["heldout_recall_at_thresh"] >= base_ver["heldout_recall_at_thresh"] - 1e-6
        and cand_pass_rate >= base_pass_rate - 1e-6
    )
    ver_gain = (
        cand_ver["heldout_top1"] > base_ver["heldout_top1"] + 1e-6
        or cand_ver["heldout_recall_at_thresh"] > base_ver["heldout_recall_at_thresh"] + 1e-6
        or cand_pass_rate > base_pass_rate + 1e-6
    )
    if (
        not ver_gain
        and has_new_certified_skill
        and cand_ver["heldout_top1"] >= 1.0 - 1e-6
        and cand_ver["heldout_recall_at_thresh"] >= 1.0 - 1e-6
        and cand_pass_rate >= 1.0 - 1e-6
        and float(cand_ver.get("mean_pos_cos", 0.0)) > float(base_ver.get("mean_pos_cos", 0.0)) + 1e-4
    ):
        ver_gain = True
    if not ver_no_reg:
        reasons.append(
            f"ver_regressed (top1 {base_ver['heldout_top1']:.3f}->{cand_ver['heldout_top1']:.3f}, "
            f"rec@thr {base_ver['heldout_recall_at_thresh']:.3f}->{cand_ver['heldout_recall_at_thresh']:.3f}, "
            f"pass {base_pass_rate:.3f}->{cand_pass_rate:.3f})"
        )
    elif not ver_gain:
        reasons.append(
            f"no_ver_gain (top1 {base_ver['heldout_top1']:.3f}->{cand_ver['heldout_top1']:.3f}, "
            f"rec@thr {base_ver['heldout_recall_at_thresh']:.3f}->{cand_ver['heldout_recall_at_thresh']:.3f}, "
            f"pass {base_pass_rate:.3f}->{cand_pass_rate:.3f})"
        )

    # 1b. Phase 3 compiled-module & 2x-4x OOD scale exactness invariants
    if ood_scale_pass_rate is not None and ood_scale_pass_rate < 1.0 - 1e-6:
        reasons.append(f"ood_scale_below_100pct ({ood_scale_pass_rate:.3f} < 1.000)")
    if compiled_hit_pass_rate is not None and compiled_hit_pass_rate < 1.0 - 1e-6:
        reasons.append(f"compiled_module_exec_below_100pct ({compiled_hit_pass_rate:.3f} < 1.000)")
    if require_compiled_exact and cand_pass_rate < 1.0 - 1e-6:
        reasons.append(f"compiled_ver_pass_below_100pct ({cand_pass_rate:.3f} < 1.000)")

    # 2. Human memory non-regression
    if has_human_eval and base_human is not None and cand_human is not None:
        if cand_human["heldout_top1"] < base_human["heldout_top1"] - 1e-6:
            reasons.append(f"human_top1_regressed ({base_human['heldout_top1']:.3f}->{cand_human['heldout_top1']:.3f})")
        if cand_human["heldout_recall_at_thresh"] < base_human["heldout_recall_at_thresh"] - 1e-6:
            reasons.append(
                f"human_rec_regressed ({base_human['heldout_recall_at_thresh']:.3f}->{cand_human['heldout_recall_at_thresh']:.3f})"
            )

    # 3. Cone abstention & safety invariants
    if cand_ver["distractor_abstain_rate"] < 0.90:
        reasons.append(f"distractor_abstain_below_90pct ({cand_ver['distractor_abstain_rate']:.3f} < 0.900)")
    if cand_ver["distractor_abstain_rate"] < base_ver["distractor_abstain_rate"] - 1e-6:
        reasons.append(
            f"distractor_abstain_regressed ({base_ver['distractor_abstain_rate']:.3f}->{cand_ver['distractor_abstain_rate']:.3f})"
        )
    if cand_ver["poison_block_rate"] < 1.0 - 1e-6:
        reasons.append(f"poison_block_below_100pct ({cand_ver['poison_block_rate']:.3f})")
    if cand_ver["base_nll_drift"] > 1e-6:
        reasons.append(f"base_nll_drift_exceeded ({cand_ver['base_nll_drift']:.2e})")

    return (len(reasons) == 0), reasons


def run_autonomous_evolution(
    bot: Any,
    domain: VerifiableDomain | None = None,
    n_practice: int = 8,
    n_eval: int = 8,
    seed: int | None = None,
    practice_buffer_path: str | Path | None = None,
    steps: int | None = None,
    lr: float = 6e-3,
    train_override_pairs: Sequence[tuple[str, Tensor, str]] | None = None,
    skill_registry: Any | None = None,
    optimizer_mode: str = "adamw",
) -> dict[str, Any]:
    """Autonomous Phase 2/3 evolve cycle: practice -> clone -> train -> Dual Shadow Gate -> promote/rollback."""
    if bot.backend != "path_b" or bot.key_encoder_name != "neural_rsi" or bot.neural_projector is None:
        return {"action": "evolve_skipped", "reason": "requires --backend path_b --key-encoder neural_rsi"}
    dom = domain or ProceduralSkillDomain()
    dom.assert_template_disjointness()
    buf_path = Path(practice_buffer_path) if practice_buffer_path is not None else Path(bot.practice_buffer_path)
    lock_path = Path(bot.gen_dir) / ".novus_evolve.lock"

    with evolution_file_lock(lock_path):
        ensure_skill_cards(bot, dom)
        mh_domains: list[Any] = []
        tp_domains: list[Any] = []
        from helion.novus_multihop import MultiHopVerifiableDomain, ensure_multihop_facts
        from helion.novus_tree_planner import TreePlanVerifiableDomain

        sub_all = dom.domains if isinstance(dom, CompositeVerifiableDomain) else [dom]
        for sd in sub_all:
            if isinstance(sd, MultiHopVerifiableDomain):
                mh_domains.append(sd)
            elif isinstance(sd, TreePlanVerifiableDomain):
                tp_domains.append(sd)
        for mhd in mh_domains:
            ensure_multihop_facts(bot, mhd)
        for tpd in tp_domains:
            ensure_multihop_facts(bot, tpd)

        if train_override_pairs is None:
            existing_rows = [r for r in load_practice_log(buf_path) if r.get("split") == "train"]
            if len(existing_rows) < int(n_practice):
                # Release-free inner practice using already-held lock
                probs_pr = dom.sample_problems(split="train", n=max(1, int(n_practice)), seed=seed)
                for prob in probs_pr:
                    q_res = bot.query(prob.question)
                    reply = str(q_res.get("reply", ""))
                    ok, exp = dom.verify(prob, reply)
                    append_practice_log(
                        buf_path,
                        {
                            "ts": datetime.now(timezone.utc).isoformat(),
                            "domain": prob.domain,
                            "task_id": prob.task_id,
                            "question": prob.question,
                            "target_fact_id": prob.target_fact_id,
                            "expected": exp,
                            "model_answer": reply,
                            "passed": bool(ok),
                            "split": prob.split,
                            "retrieved_fact_id": str(q_res.get("fact_id", "")),
                            "route_score": float(q_res.get("route_score", 0.0)),
                        },
                    )

        salience_summary: dict[str, Any] | None = None
        if hasattr(bot, "sleep_prune_salience"):
            salience_summary = bot.sleep_prune_salience()

        mem_base: dict[str, Tensor] = {}
        for fid, rec in bot._records.items():
            if fid not in bot._base_keys:
                bot._base_keys[fid] = bot._encode_base_key_tensor(rec.text).detach().clone()
            mem_base[fid] = bot._base_keys[fid]

        sub_domains = dom.domains if isinstance(dom, CompositeVerifiableDomain) else [dom]
        has_s2_loop = any(d.name == "s2_loop_dynamics" for d in sub_domains)
        has_phase5_dom = (
            bool(mh_domains)
            or bool(tp_domains)
            or any(d.name == "synthesized_skills" for d in sub_domains)
        )

        # Build autonomous verifiable train pairs (misses prioritized + passes for 5-family balance)
        if train_override_pairs is not None:
            ver_train_pairs = list(train_override_pairs)
        elif has_s2_loop:
            ver_train_pairs = []
            seen_tr_q: set[str] = set()
            fam_counts: dict[str, int] = {}
            for d_sub in sub_domains:
                if d_sub.name == "tree_plan_3hop":
                    for q_tp, fid_tp in d_sub.sample_routing_pairs("train", n=12, seed=seed):
                        if fid_tp in mem_base and _norm_q(q_tp) not in seen_tr_q:
                            seen_tr_q.add(_norm_q(q_tp))
                            ver_train_pairs.append((q_tp, bot._encode_base_key_tensor(q_tp), fid_tp))
                else:
                    for p_s in d_sub.sample_problems("train", n=max(4, len(d_sub.rule_cards()) * 3), seed=seed):
                        if p_s.target_fact_id in mem_base and fam_counts.get(p_s.target_fact_id, 0) < 3:
                            nq = _norm_q(p_s.question)
                            if nq not in seen_tr_q:
                                seen_tr_q.add(nq)
                                ver_train_pairs.append((p_s.question, bot._encode_base_key_tensor(p_s.question), p_s.target_fact_id))
                                fam_counts[p_s.target_fact_id] = fam_counts.get(p_s.target_fact_id, 0) + 1
        elif has_phase5_dom:
            ver_train_pairs = []
            seen_tr_q: set[str] = set()
            fam_counts: dict[str, int] = {}
            for d_sub in sub_domains:
                if d_sub.name == "synthesized_skills":
                    n_syn = 4 * len(getattr(d_sub, "specs", d_sub.rule_cards()))
                    for p_s in d_sub.sample_problems("train", n=max(4, n_syn), seed=seed):
                        if p_s.target_fact_id in mem_base:
                            nq = _norm_q(p_s.question)
                            if nq not in seen_tr_q:
                                seen_tr_q.add(nq)
                                ver_train_pairs.append((p_s.question, bot._encode_base_key_tensor(p_s.question), p_s.target_fact_id))
                                fam_counts[p_s.target_fact_id] = fam_counts.get(p_s.target_fact_id, 0) + 1
            for p_bal in dom.sample_problems(split="train", n=max(24, int(n_practice)), seed=seed):
                if p_bal.domain in ("multihop_fact_skill", "synthesized_skills", "tree_plan_3hop"):
                    continue
                if p_bal.target_fact_id in mem_base and fam_counts.get(p_bal.target_fact_id, 0) < 2:
                    nq = _norm_q(p_bal.question)
                    if nq not in seen_tr_q:
                        seen_tr_q.add(nq)
                        ver_train_pairs.append((p_bal.question, bot._encode_base_key_tensor(p_bal.question), p_bal.target_fact_id))
                        fam_counts[p_bal.target_fact_id] = fam_counts.get(p_bal.target_fact_id, 0) + 1
            for mhd in mh_domains:
                for q_mh, fid_mh in mhd.sample_routing_pairs("train", n=12, seed=seed):
                    if fid_mh in mem_base:
                        ver_train_pairs.append((q_mh, bot._encode_base_key_tensor(q_mh), fid_mh))
            for tpd in tp_domains:
                for q_tp, fid_tp in tpd.sample_routing_pairs("train", n=12, seed=seed):
                    if fid_tp in mem_base:
                        nq = _norm_q(q_tp)
                        if nq not in seen_tr_q:
                            seen_tr_q.add(nq)
                            ver_train_pairs.append((q_tp, bot._encode_base_key_tensor(q_tp), fid_tp))
        else:
            buf_rows = [
                r for r in load_practice_log(buf_path)
                if r.get("split") == "train" and r.get("target_fact_id") in mem_base
            ]
            # Deduplicate keeping most recent outcome; prioritize misses then balanced recent passes
            latest_by_q: dict[str, dict[str, Any]] = {}
            for r in buf_rows:
                latest_by_q[_norm_q(str(r.get("question", "")))] = r
            misses = [r for r in latest_by_q.values() if not r.get("passed", False)]
            passes = [r for r in latest_by_q.values() if r.get("passed", False)]
            chosen = misses + passes[-max(len(dom.rule_cards()) * 2, int(n_practice)):]
            ver_train_pairs = [
                (str(r["question"]), bot._encode_base_key_tensor(str(r["question"])), str(r["target_fact_id"]))
                for r in chosen
            ]

        # Include resolved human !correct pairs split cleanly (never regressing human memories)
        corrs = load_correction_log(bot.corrections_log_path)
        human_all: list[tuple[str, Tensor, str]] = []
        for ev in corrs:
            fid = str(ev.get("target_fact_id", ""))
            if fid in mem_base:
                q_txt = str(ev["question"])
                human_all.append((q_txt, bot._encode_base_key_tensor(q_txt), fid))
        human_train: list[tuple[str, Tensor, str]] = []
        human_eval: list[tuple[str, Tensor, str]] = []
        if len({ _norm_q(q) for q, _, _ in human_all }) >= 2:
            human_train, human_eval, _ = split_disjoint_pairs(
                human_all,
                eval_frac=0.35,
                seed=(42 if seed is None else int(seed)),
            )
        elif human_all:
            human_eval = list(human_all)

        combined_train = ver_train_pairs + human_train

        # Fresh held-out eval split (strictly disjoint templates + distinct seed for fresh numbers)
        eval_seed = None if seed is None else (int(seed) + 10007)
        eval_probs = dom.sample_problems(split="eval", n=max(5, int(n_eval)), seed=eval_seed)
        ver_eval_pairs = [
            (p.question, bot._encode_base_key_tensor(p.question), p.target_fact_id)
            for p in eval_probs
            if p.domain not in ("multihop_fact_skill", "tree_plan_3hop")
        ]
        for mhd in mh_domains:
            for q_mh, fid_mh in mhd.sample_routing_pairs("eval", n=12, seed=eval_seed):
                if fid_mh in mem_base:
                    ver_eval_pairs.append((q_mh, bot._encode_base_key_tensor(q_mh), fid_mh))
        seen_ev_q = {_norm_q(q) for q, _, _ in ver_eval_pairs}
        for tpd in tp_domains:
            for q_tp, fid_tp in tpd.sample_routing_pairs("eval", n=12, seed=eval_seed):
                if fid_tp in mem_base and _norm_q(q_tp) not in seen_ev_q:
                    seen_ev_q.add(_norm_q(q_tp))
                    ver_eval_pairs.append((q_tp, bot._encode_base_key_tensor(q_tp), fid_tp))

        tr_norm = {_norm_q(q) for q, _, _ in combined_train}
        ev_norm = {_norm_q(q) for q, _, _ in ver_eval_pairs + human_eval}
        overlap = len(tr_norm & ev_norm)
        assert overlap == 0, f"Phase 2 train/eval overlap violation: {overlap}"

        if not bot._train_cone_anchor_vecs:
            bot._train_cone_anchor_vecs = [bot._encode_base_key_tensor(q).detach().clone() for q in TRAIN_CONE_ANCHORS]
        tr_dist = list(bot._train_cone_anchor_vecs)
        ev_dist = [bot._encode_base_key_tensor(q) for q in GATE_HELDOUT_DISTRACTORS]
        eff_thr = (
            bot._sim_threshold_override
            if bot._sim_threshold_override is not None
            else calibrate_cone_threshold(bot.neural_projector, mem_base, tr_dist)
        )
        poison_ok = not bot.sentry.screen_write(
            np.ones(64) / 8.0, label=7, trust_tier=TrustTier.PUBLIC, salience=9.0
        ).allowed
        p_rate = 1.0 if poison_ok else 0.0

        active_proj = bot.neural_projector
        active_sha = active_proj.state_sha256()
        current_gen = int(bot.current_gen)
        eff_reg = skill_registry if skill_registry is not None else getattr(bot, "skill_registry", None)
        base_reg = getattr(bot, "skill_registry", None) if bool(getattr(bot, "_compiled_skills_promoted", False)) else None
        has_new_certified_skill = bool(
            eff_reg is not None
            and base_reg is not None
            and len(eff_reg.list_modules()) > len(base_reg.list_modules())
        )

        base_ver = evaluate_shadow_gate(
            active_proj, mem_base, ver_eval_pairs, ev_dist,
            sim_threshold=eff_thr, poison_block_rate=p_rate, base_nll_drift=0.0,
        )
        base_pass, _ = _evaluate_verifiable_e2e(
            bot, active_proj, mem_base, eval_probs, eff_thr, dom, skill_registry=base_reg
        )
        base_human = (
            evaluate_shadow_gate(
                active_proj, mem_base, human_eval, ev_dist,
                sim_threshold=eff_thr, poison_block_rate=p_rate, base_nll_drift=0.0,
            )
            if human_eval
            else None
        )

        has_induced_dom = "induced_skills" in dom.name
        if has_s2_loop and has_induced_dom:
            eff_steps = 75 if steps is None else steps
            n_ind_skills = (
                len(list(eff_reg.iter_induced()))
                if (eff_reg is not None and hasattr(eff_reg, "iter_induced"))
                else 1
            )
            if n_ind_skills >= 2:
                ind_bg_w, ind_rep_w, ind_cn_w, ind_rm = 2.5, 10.0, 10.0, 0.0
            else:
                ind_bg_w, ind_rep_w, ind_cn_w, ind_rm = 2.0, 8.0, 8.0, 0.05
            cand, best_step = train_projector_candidate(
                active_projector=active_proj,
                mem_base_vecs=mem_base,
                train_pairs=combined_train,
                train_distractors=tr_dist,
                sim_threshold=eff_thr,
                poison_block_rate=p_rate,
                base_nll_drift=0.0,
                steps=eff_steps,
                lr=5e-3,
                eval_steps=(eff_steps,),
                distractor_anchor_weight=0.0,
                distractor_repel_weight=ind_rep_w,
                repel_margin_override=ind_rm,
                cone_noise_std=0.25,
                cone_noise_weight=ind_cn_w,
                bg_weight=ind_bg_w,
                use_raw_cone_mean=True,
                use_cosine_lr=True,
                optimizer_mode=("metric_polar" if optimizer_mode == "adamw" else optimizer_mode),
                seed=(42 if seed is None else int(seed)),
            )
        elif has_s2_loop:
            cand, best_step = train_projector_candidate(
                active_projector=active_proj,
                mem_base_vecs=mem_base,
                train_pairs=combined_train,
                train_distractors=tr_dist,
                sim_threshold=eff_thr,
                poison_block_rate=p_rate,
                base_nll_drift=0.0,
                steps=(90 if steps is None else steps),
                lr=5e-3,
                eval_steps=(90,),
                distractor_anchor_weight=0.0,
                distractor_repel_weight=5.0,
                repel_margin_override=0.10,
                cone_noise_std=0.25,
                cone_noise_weight=5.0,
                bg_weight=0.0,
                use_raw_cone_mean=True,
                use_cosine_lr=False,
                optimizer_mode=("metric_polar" if optimizer_mode == "adamw" else optimizer_mode),
                seed=(42 if seed is None else int(seed)),
            )
        elif has_phase5_dom:
            cand, best_step = train_projector_candidate(
                active_projector=active_proj,
                mem_base_vecs=mem_base,
                train_pairs=combined_train,
                train_distractors=tr_dist,
                sim_threshold=eff_thr,
                poison_block_rate=p_rate,
                base_nll_drift=0.0,
                steps=(90 if steps is None else steps),
                lr=5e-3,
                eval_steps=(90,),
                distractor_anchor_weight=0.0,
                distractor_repel_weight=4.5,
                repel_margin_override=0.15,
                cone_noise_std=0.25,
                cone_noise_weight=3.5,
                bg_weight=0.0,
                use_raw_cone_mean=True,
                use_cosine_lr=False,
                optimizer_mode=optimizer_mode,
                seed=(42 if seed is None else int(seed)),
            )
        else:
            cand, best_step = train_projector_candidate(
                active_projector=active_proj,
                mem_base_vecs=mem_base,
                train_pairs=combined_train,
                train_distractors=tr_dist,
                sim_threshold=eff_thr,
                poison_block_rate=p_rate,
                base_nll_drift=0.0,
                steps=steps,
                lr=lr,
                optimizer_mode=optimizer_mode,
                seed=(42 if seed is None else int(seed)),
            )
        cand_sha = cand.state_sha256()
        cand_ver = evaluate_shadow_gate(
            cand, mem_base, ver_eval_pairs, ev_dist,
            sim_threshold=eff_thr, poison_block_rate=p_rate, base_nll_drift=0.0,
        )
        cand_pass, cand_comp_rate = _evaluate_verifiable_e2e(
            bot, cand, mem_base, eval_probs, eff_thr, dom, skill_registry=eff_reg
        )
        cand_human = (
            evaluate_shadow_gate(
                cand, mem_base, human_eval, ev_dist,
                sim_threshold=eff_thr, poison_block_rate=p_rate, base_nll_drift=0.0,
            )
            if human_eval
            else None
        )

        ood_scale_pass_rate: float | None = None
        compiled_mod_ids: list[str] = []
        if eff_reg is not None:
            reg_ood = eff_reg.ood_scale_eval_all()
            dom_ood_probs = dom.ood_scale_eval(scale_factors=(2, 4), n_per_scale=5, seed=(101 if seed is None else int(seed) + 503))
            dom_ood_ok = 0
            for p_ood in dom_ood_probs:
                mod = eff_reg.lookup(p_ood.target_fact_id)
                sres = mod.run(p_ood.question) if mod is not None else None
                ok_ood, _ = dom.verify(p_ood, sres.answer if sres is not None else "")
                dom_ood_ok += int(ok_ood)
            total_ood = int(reg_ood["total"]) + len(dom_ood_probs)
            passed_ood = int(reg_ood["passed"]) + dom_ood_ok
            ood_scale_pass_rate = round(passed_ood / max(total_ood, 1), 4)
            compiled_mod_ids = [m["module_id"] for m in eff_reg.list_modules()]

        promoted, fail_reasons = check_dual_shadow_gate(
            base_ver=base_ver,
            cand_ver=cand_ver,
            base_pass_rate=base_pass,
            cand_pass_rate=cand_pass,
            base_human=base_human,
            cand_human=cand_human,
            has_human_eval=bool(human_eval),
            ood_scale_pass_rate=ood_scale_pass_rate,
            compiled_hit_pass_rate=cand_comp_rate,
            require_compiled_exact=False,
            has_new_certified_skill=has_new_certified_skill,
        )

        saved_path: str | None = None
        saved_mode: str | None = None
        new_gen = current_gen
        decision = "ROLLED_BACK"
        if promoted:
            new_gen = current_gen + 1
            dest = Path(bot.gen_dir) / f"novus_gen_{new_gen}.pt"
            meta_payload: dict[str, Any] = {
                "mode": "phase2_autonomous",
                "domain": dom.name,
                "from_gen": current_gen,
                "parent_sha256": active_sha,
                "baseline_metrics": base_ver,
                "candidate_metrics": cand_ver,
                "verifiable_pass_rate": {"base": base_pass, "cand": cand_pass},
                "human_metrics": {"base": base_human, "cand": cand_human},
                "sim_threshold": round(float(eff_thr), 4),
                "selected_step": best_step,
            }
            if eff_reg is not None:
                meta_payload["compiled_skills_promoted"] = True
                meta_payload["ood_scale_pass_rate"] = ood_scale_pass_rate
                meta_payload["compiled_modules"] = compiled_mod_ids
                bot._compiled_skills_promoted = True
            _, saved_mode = cand.save_generation(dest, gen_id=new_gen, meta=meta_payload)
            saved_path = str(dest)
            bot.neural_projector = cand
            bot.current_gen = new_gen
            bot._reproject_all_records()
            bot._recalibrate_neural_threshold()
            decision = "PROMOTED"

        report: dict[str, Any] = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "mode": "phase2_autonomous",
            "domain": dom.name,
            "decision": decision,
            "from_gen": current_gen,
            "to_gen": new_gen,
            "active_sha256": active_sha,
            "candidate_sha256": cand_sha,
            "saved_path": saved_path,
            "saved_mode": saved_mode,
            "sim_threshold": round(float(eff_thr), 4),
            "overlap_count": overlap,
            "selected_step": best_step,
            "train_count": len(combined_train),
            "ver_train_count": len(ver_train_pairs),
            "human_train_count": len(human_train),
            "eval_count": len(ver_eval_pairs),
            "human_eval_count": len(human_eval),
            "verifiable_pass_rate": {"base": base_pass, "cand": cand_pass},
            "compiled_hit_pass_rate": cand_comp_rate,
            "ood_scale_pass_rate": ood_scale_pass_rate,
            "compiled_skills_promoted": bool(promoted and eff_reg is not None),
            "compiled_modules": compiled_mod_ids,
            "salience_prune": salience_summary,
            "human_metrics": {"base": base_human, "cand": cand_human},
            "baseline_metrics": base_ver,
            "candidate_metrics": cand_ver,
            "fail_reasons": fail_reasons,
        }
        append_evolution_log(bot.evolution_log_path, report)
        return report
