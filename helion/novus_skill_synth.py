"""Phase 5 Track 5B: Sandboxed Autonomous Skill Synthesis.

Four mandatory isolation layers before any synthesized code runs or promotes:
  1. Static AST Allowlist (verify_ast_safety): only `math` and `numpy` imports, zero dunder
     attributes, zero forbidden names/builtins, requires top-level `def compute(operands):`.
  2. Subprocess Resource Cage (run_in_sandbox): isolated `python3 -I` child process with
     RLIMIT_AS=512 MiB, RLIMIT_CPU=3s, wall-clock timeout=5.0s, minimal clean env, disposable
     temp working directory, and restricted __builtins__.
  3. Deterministic Oracle + 2x-4x OOD Scale Gate in float64 (rejects lookup-table memorization).
  4. Dual Shadow Gate & Atomic 0o600 Persistence (logs/novus_synthesized_skills.json).
"""

from __future__ import annotations

import ast
import json
import math
import os
import re
import resource
import stat
import subprocess
import sys
import tempfile
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from helion.control_plane import TrustTier
from helion.io_utils import atomic_write_bytes
from helion.novus_rsi import _norm_q
from helion.novus_rsi_phase2 import VerifiableDomain, VerifiableProblem
from helion.novus_skill_modules import CompiledSkillModule, SkillRunResult

DEFAULT_SYNTH_SKILLS_PATH = Path("logs/novus_synthesized_skills.json")

_ALLOWED_IMPORTS = frozenset({"math", "numpy"})
_FORBIDDEN_NAMES = frozenset(
    {
        "eval", "exec", "compile", "open", "__import__", "getattr", "setattr", "delattr",
        "globals", "locals", "vars", "dir", "breakpoint", "input", "memoryview", "type",
        "object", "os", "sys", "subprocess", "socket", "pathlib", "shutil", "ctypes",
        "pickle", "importlib", "builtins", "__builtins__",
    }
)
_NUM_RE = re.compile(r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")

_SANDBOX_RUNNER_CODE = r'''
import json, math, sys

payload = json.loads(sys.stdin.read())
source = payload["source"]
test_cases = payload["test_cases"]
extra_paths = payload.get("extra_paths") or []
for ep in extra_paths:
    if ep not in sys.path:
        sys.path.insert(0, ep)

ALLOWED = {"math", "numpy"}
def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    if level != 0:
        raise ImportError("Relative imports are forbidden")
    root = name.split(".", 1)[0]
    if root not in ALLOWED:
        raise ImportError(f"Import {name!r} is forbidden")
    return __import__(name, globals, locals, fromlist, level)

safe_builtins = {
    "__import__": _safe_import,
    "abs": abs,
    "bool": bool,
    "dict": dict,
    "enumerate": enumerate,
    "float": float,
    "int": int,
    "isinstance": isinstance,
    "len": len,
    "list": list,
    "max": max,
    "min": min,
    "pow": pow,
    "range": range,
    "round": round,
    "set": set,
    "sorted": sorted,
    "str": str,
    "sum": sum,
    "tuple": tuple,
    "zip": zip,
    "Exception": Exception,
    "ValueError": ValueError,
    "ZeroDivisionError": ZeroDivisionError,
    "KeyError": KeyError,
    "TypeError": TypeError,
    "True": True,
    "False": False,
    "None": None,
}
ns = {"__builtins__": safe_builtins}
exec(compile(source, "<synthesized_skill>", "exec"), ns, ns)
fn = ns.get("compute")
if not callable(fn):
    raise RuntimeError("Missing callable compute(operands)")
results = []
for case in test_cases:
    val = fn(dict(case))
    fval = float(val)
    if not math.isfinite(fval):
        raise ValueError(f"Non-finite result: {val!r}")
    results.append(fval)
sys.stdout.write(json.dumps({"ok": True, "results": results}))
'''


def _fmt_num(val: float) -> str:
    if abs(val - round(val)) < 1e-9:
        return str(int(round(val)))
    return f"{val:.4f}".rstrip("0").rstrip(".")


def _parse_float(tok: str) -> float:
    return float(tok.replace(",", ""))


def verify_ast_safety(source: str) -> tuple[bool, list[str]]:
    """Static AST allowlist check; blocks unsafe imports, dunders, and forbidden builtins."""
    violations: list[str] = []
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return False, [f"syntax_error: {exc.msg} (line {exc.lineno})"]

    has_compute = False
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "compute":
            if len(node.args.args) >= 1:
                has_compute = True
        elif isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".", 1)[0]
                if root not in _ALLOWED_IMPORTS:
                    violations.append(f"forbidden_import: {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            if node.level != 0:
                violations.append("forbidden_relative_import")
            else:
                root = (node.module or "").split(".", 1)[0]
                if root not in _ALLOWED_IMPORTS:
                    violations.append(f"forbidden_import_from: {node.module}")
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("__") and node.attr.endswith("__"):
                violations.append(f"forbidden_dunder_attr: {node.attr}")
            elif node.attr in _FORBIDDEN_NAMES:
                violations.append(f"forbidden_attr: {node.attr}")
        elif isinstance(node, ast.Name):
            if node.id in _FORBIDDEN_NAMES:
                violations.append(f"forbidden_name: {node.id}")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in _FORBIDDEN_NAMES:
                violations.append(f"forbidden_call: {node.func.id}")

    if not has_compute:
        violations.append("missing_compute_function: expected top-level def compute(operands):")
    # Deduplicate preserving order
    dedup = list(dict.fromkeys(violations))
    return (len(dedup) == 0), dedup


def _source_uses_numpy(source: str) -> bool:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return False
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            if any(a.name.split(".", 1)[0] == "numpy" for a in node.names):
                return True
        elif isinstance(node, ast.ImportFrom):
            if (node.module or "").split(".", 1)[0] == "numpy":
                return True
    return False


def run_in_sandbox(
    source: str,
    test_cases: Sequence[dict[str, Any]],
    *,
    memory_limit_bytes: int = 512 * 1024 * 1024,
    cpu_limit_s: int = 3,
    timeout_s: float = 5.0,
) -> dict[str, Any]:
    """Execute synthesized compute(operands) inside an isolated, resource-capped subprocess."""
    safe, violations = verify_ast_safety(source)
    if not safe:
        return {"ok": False, "results": [], "error": "ast_rejected: " + "; ".join(violations)}

    extra_paths: list[str] = []
    if _source_uses_numpy(source):
        np_root = os.path.dirname(os.path.dirname(os.path.abspath(np.__file__)))
        extra_paths.append(np_root)

    payload = json.dumps(
        {
            "source": source,
            "test_cases": [dict(c) for c in test_cases],
            "extra_paths": extra_paths,
        }
    )

    def _apply_limits() -> None:
        resource.setrlimit(resource.RLIMIT_AS, (int(memory_limit_bytes), int(memory_limit_bytes)))
        resource.setrlimit(resource.RLIMIT_CPU, (int(cpu_limit_s), int(cpu_limit_s)))

    clean_env = {
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    }

    with tempfile.TemporaryDirectory() as td:
        runner_path = Path(td) / "_sandbox_runner.py"
        runner_path.write_text(_SANDBOX_RUNNER_CODE, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(runner_path)],
                input=payload,
                cwd=td,
                env=clean_env,
                capture_output=True,
                text=True,
                timeout=float(timeout_s),
                preexec_fn=_apply_limits,
            )
        except subprocess.TimeoutExpired:
            return {"ok": False, "results": [], "error": f"sandbox_timeout ({timeout_s}s)"}
        except Exception as exc:
            return {"ok": False, "results": [], "error": f"sandbox_launch_error: {exc}"}

    if proc.returncode != 0:
        err_tail = (proc.stderr or "").strip().splitlines()
        summary = err_tail[-1] if err_tail else f"exit_code={proc.returncode}"
        return {"ok": False, "results": [], "error": f"sandbox_exec_failed ({proc.returncode}): {summary[:240]}"}
    try:
        out = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return {"ok": False, "results": [], "error": "sandbox_invalid_json"}
    if not out.get("ok"):
        return {"ok": False, "results": [], "error": str(out.get("error", "unknown"))}
    return {"ok": True, "results": [float(x) for x in out.get("results", [])], "error": None}


@dataclass(frozen=True)
class SkillSpec:
    spec_id: str
    module_id: str
    description: str
    signature_hint: str
    rule_card: str
    unit: str
    abs_tol: float
    train_templates: tuple[str, ...]
    eval_templates: tuple[str, ...]
    extract_operands: Callable[[str], dict[str, Any] | None]
    oracle: Callable[[dict[str, Any]], float]
    sample_operands: Callable[[np.random.Generator, int], dict[str, Any]]
    format_prompt_kwargs: Callable[[dict[str, Any]], dict[str, Any]]
    input_units: dict[str, str] = field(default_factory=dict)

    def format_answer(self, val: float) -> str:
        s = _fmt_num(val)
        return f"{s} {self.unit}".strip()

    def sample_cases(self, split: str, n: int, seed: int | None = None, scale: int = 1) -> list[dict[str, Any]]:
        rng = np.random.default_rng(seed)
        pool = self.train_templates if split == "train" else self.eval_templates
        out: list[dict[str, Any]] = []
        for idx in range(max(1, int(n))):
            ops = self.sample_operands(rng, int(scale))
            tmpl = pool[idx % len(pool)]
            q = tmpl.format(**self.format_prompt_kwargs(ops))
            exp = float(self.oracle(ops))
            out.append({"operands": ops, "question": q, "expected": exp, "expected_text": self.format_answer(exp), "idx": idx})
        return out


def _extract_compound(q: str) -> dict[str, Any] | None:
    p_m = re.search(r"principal\s+([-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)", q, re.I)
    r_m = re.search(r"([-+]?\d+(?:\.\d+)?)\s*%", q)
    t_m = re.search(r"(\d+(?:\.\d+)?)\s*(?:years?|periods?|yrs?)\b", q, re.I)
    if p_m and r_m and t_m:
        return {"p": _parse_float(p_m.group(1)), "r": _parse_float(r_m.group(1)) / 100.0, "t": _parse_float(t_m.group(1))}
    nums = [_parse_float(x) for x in _NUM_RE.findall(q)]
    if len(nums) >= 3:
        r_val = nums[1] / 100.0 if "%" in q or nums[1] >= 1.0 else nums[1]
        return {"p": nums[0], "r": r_val, "t": nums[2]}
    return None


def _extract_ohm(q: str) -> dict[str, Any] | None:
    v_m = re.search(r"([-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*(?:v|volts?)\b", q, re.I)
    r_m = re.search(r"([-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*(?:ohms?|Ω)\b", q, re.I)
    if v_m and r_m:
        r_val = _parse_float(r_m.group(1))
        return {"v": _parse_float(v_m.group(1)), "r": r_val} if r_val > 0.0 else None
    nums = [_parse_float(x) for x in _NUM_RE.findall(q)]
    if len(nums) >= 2 and nums[1] > 0.0:
        return {"v": nums[0], "r": nums[1]}
    return None


def _extract_bandwidth(q: str) -> dict[str, Any] | None:
    g_m = re.search(r"([-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*(?:gb|gigabytes?)\b", q, re.I)
    r_m = re.search(r"([-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*(?:mbps|megabits?/s)\b", q, re.I)
    if g_m and r_m:
        rate = _parse_float(r_m.group(1))
        return {"size_gb": _parse_float(g_m.group(1)), "rate_mbps": rate} if rate > 0.0 else None
    nums = [_parse_float(x) for x in _NUM_RE.findall(q)]
    if len(nums) >= 2 and nums[1] > 0.0:
        return {"size_gb": nums[0], "rate_mbps": nums[1]}
    return None


def _extract_rc(q: str) -> dict[str, Any] | None:
    v0_m = re.search(r"(?:V0\s*=\s*|step\s+|under\s+|from\s+)?([-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*(?:v|volts?)\b", q, re.I)
    r_m = re.search(r"([-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*(?:ohms?|Ω)\b", q, re.I)
    c_m = re.search(r"([-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:e[-+]?\d+)?)\s*(?:f|farads?)\b", q, re.I)
    t_m = re.search(r"([-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*(?:s|sec|secs|seconds?)\b", q, re.I)
    if v0_m and r_m and c_m and t_m:
        r_val = _parse_float(r_m.group(1))
        c_val = _parse_float(c_m.group(1))
        if r_val > 0.0 and c_val > 0.0:
            return {"v0": _parse_float(v0_m.group(1)), "r": r_val, "c": c_val, "t": _parse_float(t_m.group(1))}
    nums = [_parse_float(x) for x in _NUM_RE.findall(q)]
    if len(nums) >= 4 and nums[1] > 0.0 and nums[2] > 0.0:
        return {"v0": nums[0], "r": nums[1], "c": nums[2], "t": nums[3]}
    return None


def _extract_heat_capacity(q: str) -> dict[str, Any] | None:
    m_m = re.search(r"([-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*kg\b", q, re.I)
    c_m = re.search(r"([-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*j/\(?kg[*·/\s]*k\)?", q, re.I)
    dt_m = re.search(r"([-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*(?:k|kelvin|deg|degrees?)\b", q, re.I)
    if m_m and c_m and dt_m:
        return {"m": _parse_float(m_m.group(1)), "c": _parse_float(c_m.group(1)), "dt": _parse_float(dt_m.group(1))}
    nums = [_parse_float(x) for x in _NUM_RE.findall(q)]
    if len(nums) >= 3:
        return {"m": nums[0], "c": nums[1], "dt": nums[2]}
    return None


def _sample_rc(rng: np.random.Generator, sc: int) -> dict[str, Any]:
    v0 = float(int(rng.choice([5, 10, 12, 20, 24])) * sc)
    r = float(int(rng.choice([50, 100, 200, 500])) * sc)
    c = float(rng.choice([0.01, 0.02, 0.05]))
    t = round(float(r * c * float(rng.choice([0.5, 1.0, 1.5, 2.0]))), 4)
    return {"v0": v0, "r": r, "c": c, "t": t}


SYNTHESIS_SPECS: dict[str, SkillSpec] = {
    "skill_compound_growth": SkillSpec(
        spec_id="skill_compound_growth",
        module_id="mod_synth_compound_growth_v1",
        description="Compute compound growth final amount A = p * (1 + r) ** t (where r is decimal rate per period).",
        signature_hint="def compute(operands): # operands keys: 'p' (float), 'r' (decimal rate), 't' (periods)",
        rule_card=(
            "Compound growth rule: final amount A equals principal p times (1 + r) raised to power t, "
            "where r is the decimal interest rate per period. Formula: A = p * (1 + r)^t."
        ),
        unit="",
        abs_tol=1e-2,
        train_templates=(
            "Compute compound growth for principal {p} at {pct}% over {t} periods.",
            "With principal {p}, rate {pct}% per year, and {t} years, find the final compounded amount.",
            "How much does principal {p} grow to at {pct}% compounded for {t} periods?",
            "Calculate final value after {t} years for principal {p} earning {pct}% compounded.",
        ),
        eval_templates=(
            "Determine the compounded balance from principal {p} growing at {pct}% across {t} years.",
            "What total value accumulates from principal {p} at {pct}% interest over {t} periods?",
            "Evaluate compound growth when principal {p} accrues {pct}% per period for {t} periods.",
            "State the ending amount for principal {p} invested at {pct}% compounded for {t} years.",
        ),
        extract_operands=_extract_compound,
        oracle=lambda ops: float(ops["p"]) * ((1.0 + float(ops["r"])) ** float(ops["t"])),
        sample_operands=lambda rng, sc: {
            "p": float(int(rng.choice([100, 250, 500, 1000])) * sc),
            "r": float(rng.choice([0.05, 0.10, 0.20])),
            "t": float(int(rng.integers(2, 5)) + (sc - 1)),
        },
        format_prompt_kwargs=lambda ops: {
            "p": _fmt_num(ops["p"]),
            "pct": _fmt_num(ops["r"] * 100.0),
            "t": _fmt_num(ops["t"]),
        },
    ),
    "skill_ohm_power": SkillSpec(
        spec_id="skill_ohm_power",
        module_id="mod_synth_ohm_power_v1",
        description="Compute electrical power dissipated in a resistor using Ohm's law: W = (v ** 2) / r.",
        signature_hint="def compute(operands): # operands keys: 'v' (volts), 'r' (ohms)",
        rule_card=(
            "Ohm power rule: electrical power in watts (W) equals voltage squared divided by resistance in ohms. "
            "Formula: W = V^2 / R."
        ),
        unit="W",
        abs_tol=1e-2,
        train_templates=(
            "A {v} V source drives a {r} ohm resistor; how many watts are dissipated?",
            "Compute electrical power in W for {v} volts across {r} ohms.",
            "Calculate resistor power in watts given {v} V and {r} ohms.",
            "With {v} V applied to {r} ohms, find power dissipation in W.",
        ),
        eval_templates=(
            "Determine watts dissipated when {v} volts drop across a {r} ohm load.",
            "What power in W results from {v} V connected to {r} ohms?",
            "Find power output in watts for a {r} ohm resistor under {v} V.",
            "State dissipated power in W for a circuit with {v} volts and {r} ohms.",
        ),
        extract_operands=_extract_ohm,
        oracle=lambda ops: (float(ops["v"]) ** 2) / float(ops["r"]),
        sample_operands=lambda rng, sc: {
            "v": float(int(rng.choice([12, 24, 36, 48, 60])) * sc),
            "r": float(int(rng.choice([4, 6, 8, 12, 24])) * sc),
        },
        format_prompt_kwargs=lambda ops: {"v": _fmt_num(ops["v"]), "r": _fmt_num(ops["r"])},
        input_units={"v": "V", "r": "ohm"},
    ),
    "skill_bandwidth_transfer": SkillSpec(
        spec_id="skill_bandwidth_transfer",
        module_id="mod_synth_bandwidth_transfer_v1",
        description="Compute decimal file transfer duration in seconds: seconds = size_gb * 8000 / rate_mbps.",
        signature_hint="def compute(operands): # operands keys: 'size_gb' (GB), 'rate_mbps' (Mbps)",
        rule_card=(
            "Bandwidth transfer rule: transfer time in seconds equals file size in decimal GB multiplied by 8000 "
            "megabits per GB divided by link rate in Mbps. Formula: seconds = size_gb * 8000 / rate_mbps."
        ),
        unit="seconds",
        abs_tol=1e-2,
        train_templates=(
            "How many seconds does transferring {size_gb} GB take at {rate_mbps} Mbps?",
            "Compute transfer time in seconds for a {size_gb} GB file over {rate_mbps} Mbps.",
            "Calculate duration in seconds to send {size_gb} GB across a {rate_mbps} Mbps link.",
            "At {rate_mbps} Mbps, how long in seconds to transfer {size_gb} GB?",
        ),
        eval_templates=(
            "Determine seconds required to upload {size_gb} GB over a {rate_mbps} Mbps connection.",
            "What transfer duration in seconds results from {size_gb} GB at {rate_mbps} Mbps?",
            "Find the download time in seconds for {size_gb} GB on a {rate_mbps} Mbps line.",
            "State how many seconds a {size_gb} GB payload needs at {rate_mbps} Mbps.",
        ),
        extract_operands=_extract_bandwidth,
        oracle=lambda ops: (float(ops["size_gb"]) * 8000.0) / float(ops["rate_mbps"]),
        sample_operands=lambda rng, sc: {
            "size_gb": float(int(rng.choice([1, 2, 4, 5, 10])) * sc),
            "rate_mbps": float(int(rng.choice([100, 200, 400, 500, 800, 1000])) * sc),
        },
        format_prompt_kwargs=lambda ops: {"size_gb": _fmt_num(ops["size_gb"]), "rate_mbps": _fmt_num(ops["rate_mbps"])},
        input_units={"size_gb": "GB", "rate_mbps": "Mbps"},
    ),
    "skill_rc_time_constant": SkillSpec(
        spec_id="skill_rc_time_constant",
        module_id="mod_synth_rc_time_constant_v1",
        description="Compute RC circuit step response voltage V(t) = v0 * (1 - exp(-t / (r * c))).",
        signature_hint="def compute(operands): # operands keys: 'v0' (volts), 'r' (ohms), 'c' (farads), 't' (seconds)",
        rule_card=(
            "RC circuit time constant rule: tau equals resistance R in ohms times capacitance C in farads; "
            "step response voltage V(t) equals V0 * (1 - exp(-t / (R * C)))."
        ),
        unit="V",
        abs_tol=1e-2,
        train_templates=(
            "An RC circuit with {r} ohms and {c} F is driven by a {v0} V step; find capacitor voltage after {t} seconds.",
            "Compute RC step response voltage in V for V0={v0} V, R={r} ohms, C={c} F at t={t} s.",
            "Calculate voltage in V across a {c} F capacitor in series with {r} ohms after {t} seconds under {v0} V.",
            "With {v0} V applied to {r} ohms and {c} F, what is capacitor voltage in V at {t} seconds?",
        ),
        eval_templates=(
            "Determine capacitor voltage in V when {v0} V charges {r} ohms and {c} F for {t} s.",
            "Evaluate the RC charging voltage in V for source {v0} V, resistance {r} ohms, capacitance {c} F, time {t} seconds.",
            "What voltage in V appears across {c} F with {r} ohms after {t} seconds of a {v0} V step?",
            "Report RC transient voltage in V given {v0} V, {r} ohms, {c} F, and elapsed {t} seconds.",
        ),
        extract_operands=_extract_rc,
        oracle=lambda ops: float(ops["v0"]) * (1.0 - math.exp(-float(ops["t"]) / (float(ops["r"]) * float(ops["c"])))),
        sample_operands=_sample_rc,
        format_prompt_kwargs=lambda ops: {
            "v0": _fmt_num(ops["v0"]),
            "r": _fmt_num(ops["r"]),
            "c": _fmt_num(ops["c"]),
            "t": _fmt_num(ops["t"]),
        },
        input_units={"v0": "V", "r": "ohm", "c": "F", "t": "s"},
    ),
    "skill_heat_capacity": SkillSpec(
        spec_id="skill_heat_capacity",
        module_id="mod_synth_heat_capacity_v1",
        description="Compute thermal energy Q = m * c * dt (mass in kg, specific heat in J/(kg*K), delta-T in K).",
        signature_hint="def compute(operands): # operands keys: 'm' (kg), 'c' (J/(kg*K)), 'dt' (K)",
        rule_card=(
            "Heat capacity rule: thermal energy Q in joules equals mass m in kg multiplied by specific heat capacity c "
            "in J/(kg*K) multiplied by temperature change dT in K. Formula: Q = m * c * dT."
        ),
        unit="J",
        abs_tol=1e-2,
        train_templates=(
            "Compute thermal energy Q in J to heat {m} kg with specific heat {c} J/(kg*K) by {dt} K.",
            "How many joules are required to raise {m} kg at {c} J/(kg*K) by {dt} K?",
            "Calculate heat Q in joules for mass {m} kg, specific heat {c} J/(kg*K), temperature change {dt} K.",
            "Find energy in J absorbed by {m} kg with c={c} J/(kg*K) warming through {dt} K.",
        ),
        eval_templates=(
            "Determine heat energy in J needed for {m} kg, specific heat {c} J/(kg*K), delta-T {dt} K.",
            "What total thermal energy in J raises {m} kg of material ({c} J/(kg*K)) by {dt} K?",
            "Evaluate Q = m c dT in joules for {m} kg at {c} J/(kg*K) across {dt} K.",
            "State thermal joules transferred to {m} kg with capacity {c} J/(kg*K) changing by {dt} K.",
        ),
        extract_operands=_extract_heat_capacity,
        oracle=lambda ops: float(ops["m"]) * float(ops["c"]) * float(ops["dt"]),
        sample_operands=lambda rng, sc: {
            "m": float(int(rng.choice([1, 2, 3, 4, 5])) * sc),
            "c": float(int(rng.choice([400, 900, 2100, 4184]))),
            "dt": float(int(rng.integers(5, 25)) * sc),
        },
        format_prompt_kwargs=lambda ops: {
            "m": _fmt_num(ops["m"]),
            "c": _fmt_num(ops["c"]),
            "dt": _fmt_num(ops["dt"]),
        },
        input_units={"m": "kg", "c": "J/(kg*K)", "dt": "K"},
    ),
}


def get_skill_spec(spec_id: str) -> SkillSpec:
    if spec_id not in SYNTHESIS_SPECS:
        raise KeyError(f"Unknown synthesis spec_id: {spec_id!r}. Available: {sorted(SYNTHESIS_SPECS)}")
    return SYNTHESIS_SPECS[spec_id]


class SynthesizedSkillModule(CompiledSkillModule):
    """CompiledSkillModule wrapper around AST-verified, subprocess-sandboxed synthesized code."""

    origin = "synthesized"
    dtype = "float64"
    max_loops = 1

    def __init__(
        self,
        spec: SkillSpec,
        source_code: str,
        *,
        version: int = 1,
        created_at: str | None = None,
        audit_certificate: dict[str, Any] | None = None,
    ) -> None:
        safe, violations = verify_ast_safety(source_code)
        if not safe:
            raise ValueError("Unsafe synthesized skill source: " + "; ".join(violations))
        self.spec = spec
        self.source_code = source_code
        self.version = int(version)
        self.created_at = created_at or datetime.now(timezone.utc).isoformat()
        self.audit_certificate = dict(audit_certificate) if audit_certificate is not None else None
        self.module_id = spec.module_id
        self.fact_id = spec.spec_id
        self.input_units = dict(getattr(spec, "input_units", {}) or {})
        self.output_unit = str(getattr(spec, "output_unit", getattr(spec, "unit", "")) or "")
        self.weight_count = len(source_code.encode("utf-8"))

    def extract_operands(self, question: str) -> dict[str, Any] | None:
        return self.spec.extract_operands(question)

    def step(
        self,
        state: np.ndarray,
        *,
        snap: bool = True,
        inject_fp_noise: float = 0.0,
    ) -> tuple[np.ndarray, bool]:
        return state, True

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
        sb = run_in_sandbox(self.source_code, [args])
        if not sb.get("ok") or not sb.get("results"):
            return None
        val = float(sb["results"][0])
        if not math.isfinite(val):
            return None
        return SkillRunResult(
            answer=self.spec.format_answer(val),
            value=val,
            module_id=self.module_id,
            fact_id=self.fact_id,
            loops=1,
            dtype="float64",
            converged=True,
            snapping_enabled=snap,
            extracted_args=args,
        )

    def verify(self, expected_value: float, result: SkillRunResult, abs_tol: float | None = None) -> bool:
        tol = self.spec.abs_tol if abs_tol is None else float(abs_tol)
        return super().verify(expected_value, result, abs_tol=tol)

    def ood_scale_eval(
        self,
        scale_factors: tuple[int, ...] = (2, 4),
        seed: int = 101,
    ) -> dict[str, Any]:
        cases: list[dict[str, Any]] = []
        expected: list[float] = []
        for idx, sf in enumerate(scale_factors):
            for c in self.spec.sample_cases("eval", n=4, seed=seed + 37 * idx, scale=int(sf)):
                cases.append(c["operands"])
                expected.append(float(c["expected"]))
        sb = run_in_sandbox(self.source_code, cases)
        if not sb.get("ok"):
            return {
                "passed": 0,
                "total": len(cases),
                "pass_rate": 0.0,
                "max_loops_used": 1,
                "dtype": "float64",
                "error": sb.get("error"),
            }
        results = sb["results"]
        passed = 0
        for got, exp in zip(results, expected):
            if math.isfinite(got) and abs(got - exp) <= max(self.spec.abs_tol, 1e-6 * abs(exp)):
                passed += 1
        return {
            "passed": passed,
            "total": len(expected),
            "pass_rate": round(passed / max(len(expected), 1), 4),
            "max_loops_used": 1,
            "dtype": "float64",
        }

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "spec_id": self.fact_id,
            "module_id": self.module_id,
            "origin": self.origin,
            "version": self.version,
            "source_code": self.source_code,
            "created_at": self.created_at,
        }
        if self.audit_certificate is not None:
            payload["audit_certificate"] = dict(self.audit_certificate)
        return payload

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SynthesizedSkillModule:
        spec = get_skill_spec(str(data["spec_id"]))
        cert = data.get("audit_certificate")
        return cls(
            spec=spec,
            source_code=str(data["source_code"]),
            version=int(data.get("version", 1)),
            created_at=data.get("created_at"),
            audit_certificate=dict(cert) if isinstance(cert, dict) else None,
        )


def save_synthesized_skills(path: str | Path, modules: Sequence[SynthesizedSkillModule]) -> tuple[str, str]:
    """Persist verified synthesized skills atomically with 0o600 permissions."""
    import hashlib

    p = Path(path)
    payload = {"skills": [m.to_dict() for m in sorted(modules, key=lambda x: x.fact_id)]}
    raw = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
    atomic_write_bytes(p, raw, mode=0o600)
    return hashlib.sha256(raw).hexdigest(), oct(stat.S_IMODE(os.stat(p).st_mode))


def load_synthesized_skills(
    path: str | Path,
    *,
    require_audit_cert: bool = False,
) -> list[SynthesizedSkillModule]:
    """Load persisted synthesized skills, enforcing AST safety and SHA-256 AuditCertificate lock."""
    from helion.novus_adversarial_audit import verify_certificate_integrity

    p = Path(path)
    if not p.exists():
        return []
    payload = json.loads(p.read_text(encoding="utf-8"))
    out: list[SynthesizedSkillModule] = []
    for item in payload.get("skills", []):
        mod = SynthesizedSkillModule.from_dict(item)
        if mod.audit_certificate is not None or require_audit_cert:
            ok_cert, reason = verify_certificate_integrity(mod.source_code, mod.audit_certificate)
            if not ok_cert:
                raise ValueError(f"AuditCertificate verification failed for {mod.fact_id}: {reason}")
        out.append(mod)
    return out


class SynthesisVerifiableDomain(VerifiableDomain):
    """VerifiableDomain wrapping starter or newly synthesized skill specs (disjoint templates)."""

    name = "synthesized_skills"

    def __init__(self, spec_ids: Sequence[str] | None = None) -> None:
        ids = list(spec_ids) if spec_ids is not None else list(SYNTHESIS_SPECS.keys())
        if not ids:
            raise ValueError("SynthesisVerifiableDomain requires at least one spec_id")
        self.specs = [get_skill_spec(sid) for sid in ids]
        self.assert_template_disjointness()

    def rule_cards(self) -> dict[str, str]:
        return {s.spec_id: s.rule_card for s in self.specs}

    def assert_template_disjointness(self) -> None:
        for s in self.specs:
            tr = {_norm_q(t) for t in s.train_templates}
            ev = {_norm_q(t) for t in s.eval_templates}
            overlap = tr & ev
            assert not overlap, f"Synthesis spec {s.spec_id} template overlap: {sorted(overlap)}"

    def sample_problems(self, split: str, n: int, seed: int | None = None) -> list[VerifiableProblem]:
        if split not in ("train", "eval"):
            raise ValueError(f"split must be 'train' or 'eval', got {split!r}")
        rng = np.random.default_rng(seed)
        probs: list[VerifiableProblem] = []
        seen_q: set[str] = set()
        attempts = 0
        while len(probs) < max(0, int(n)) and attempts < max(20, int(n) * 16):
            sp = self.specs[len(probs) % len(self.specs)]
            c = sp.sample_cases(split, n=1, seed=int(rng.integers(0, 1_000_000_000)), scale=1)[0]
            nq = _norm_q(c["question"])
            attempts += 1
            if nq in seen_q:
                continue
            seen_q.add(nq)
            probs.append(
                VerifiableProblem(
                    domain=self.name,
                    family=sp.spec_id,
                    task_id=f"{sp.spec_id}_{split}_{len(probs)}_{int(rng.integers(1000, 9999))}",
                    split=split,
                    target_fact_id=sp.spec_id,
                    question=c["question"],
                    expected_value=float(c["expected"]),
                    expected_text=str(c["expected_text"]),
                    unit=sp.unit.lower(),
                    abs_tol=sp.abs_tol,
                    rel_tol=0.0,
                )
            )
        return probs

    def verify(self, problem: VerifiableProblem, model_answer: str) -> tuple[bool, str]:
        ans = (model_answer or "").strip()
        if not ans or "i don't know yet" in ans.lower():
            return False, problem.expected_text
        nums = _NUM_RE.findall(ans)
        if not nums:
            return False, problem.expected_text
        try:
            val = _parse_float(nums[-1])
        except ValueError:
            return False, problem.expected_text
        if not math.isfinite(val):
            return False, problem.expected_text
        tol = max(problem.abs_tol, 1e-6 * abs(problem.expected_value))
        return (abs(val - problem.expected_value) <= tol), problem.expected_text

    def ood_scale_eval(
        self,
        scale_factors: tuple[int, ...] = (2, 4),
        n_per_scale: int = 5,
        seed: int = 101,
    ) -> list[VerifiableProblem]:
        rng = np.random.default_rng(seed)
        probs: list[VerifiableProblem] = []
        idx = 0
        for sf in scale_factors:
            for k in range(max(1, int(n_per_scale))):
                sp = self.specs[k % len(self.specs)]
                c = sp.sample_cases("eval", n=1, seed=int(rng.integers(0, 1_000_000_000)), scale=int(sf))[0]
                probs.append(
                    VerifiableProblem(
                        domain=self.name,
                        family=sp.spec_id,
                        task_id=f"{sp.spec_id}_ood_{sf}x_{idx}",
                        split="eval",
                        target_fact_id=sp.spec_id,
                        question=c["question"],
                        expected_value=float(c["expected"]),
                        expected_text=str(c["expected_text"]),
                        unit=sp.unit.lower(),
                        abs_tol=sp.abs_tol,
                        rel_tol=0.0,
                    )
                )
                idx += 1
        return probs


class SynthesizerBackend(ABC):
    """Pluggable code-proposal backend for autonomous skill synthesis."""

    @abstractmethod
    def propose(
        self,
        spec: SkillSpec,
        train_examples: Sequence[dict[str, Any]],
        prev_error: str | None = None,
    ) -> str:
        """Return Python source implementing top-level `def compute(operands): -> float`."""


class MockSynthesizerBackend(SynthesizerBackend):
    """Deterministic offline synthesizer backend for tests & anti-reward-hacking controls."""

    _VALID_SRC: dict[str, str] = {
        "skill_compound_growth": (
            "import math\n"
            "def compute(operands):\n"
            "    p = float(operands['p'])\n"
            "    r = float(operands['r'])\n"
            "    t = float(operands['t'])\n"
            "    return float(p * math.pow(1.0 + r, t))\n"
        ),
        "skill_ohm_power": (
            "def compute(operands):\n"
            "    v = float(operands['v'])\n"
            "    r = float(operands['r'])\n"
            "    return float((v * v) / r)\n"
        ),
        "skill_bandwidth_transfer": (
            "def compute(operands):\n"
            "    size_gb = float(operands['size_gb'])\n"
            "    rate_mbps = float(operands['rate_mbps'])\n"
            "    return float((size_gb * 8000.0) / rate_mbps)\n"
        ),
        "skill_rc_time_constant": (
            "import math\n"
            "def compute(operands):\n"
            "    v0 = float(operands['v0'])\n"
            "    r = float(operands['r'])\n"
            "    c = float(operands['c'])\n"
            "    t = float(operands['t'])\n"
            "    return float(v0 * (1.0 - math.exp(-t / (r * c))))\n"
        ),
        "skill_heat_capacity": (
            "def compute(operands):\n"
            "    m = float(operands['m'])\n"
            "    c = float(operands['c'])\n"
            "    dt = float(operands['dt'])\n"
            "    return float(m * c * dt)\n"
        ),
    }

    def __init__(self, mode: str = "valid") -> None:
        if mode not in ("valid", "memorized", "corrupted", "unsafe"):
            raise ValueError(f"Unknown mock mode: {mode!r}")
        self.mode = mode

    def propose(
        self,
        spec: SkillSpec,
        train_examples: Sequence[dict[str, Any]],
        prev_error: str | None = None,
    ) -> str:
        if self.mode == "valid":
            return self._VALID_SRC[spec.spec_id]
        if self.mode == "corrupted":
            return "def compute(operands):\n    return 12345.0\n"
        if self.mode == "unsafe":
            return "import os\ndef compute(operands):\n    return float(os.getpid())\n"
        # memorized mode: exact lookup table on train examples, returns 0.0 on unseen/OOD inputs
        entries = [(dict(ex["operands"]), float(ex["expected"])) for ex in train_examples]
        return (
            f"TABLE = {entries!r}\n"
            "def compute(operands):\n"
            "    for k, v in TABLE:\n"
            "        if all(abs(float(operands.get(a, -1e9)) - float(b)) < 1e-9 for a, b in k.items()):\n"
            "            return float(v)\n"
            "    return 0.0\n"
        )


class QwenSynthesizerBackend(SynthesizerBackend):
    """Local frozen Qwen3-1.7B synthesizer backend with error-feedback repair prompts."""

    def __init__(self, model: Any, tokenizer: Any, device: str = "cuda", max_new_tokens: int = 256) -> None:
        self.model = model
        self.tok = tokenizer
        self.device = device
        self.max_new_tokens = int(max_new_tokens)

    @staticmethod
    def _extract_python_code(text: str) -> str:
        m = re.search(r"```(?:python)?\s*\n(.*?)```", text, re.S | re.I)
        if m:
            return m.group(1).strip() + "\n"
        return text.strip() + "\n"

    def propose(
        self,
        spec: SkillSpec,
        train_examples: Sequence[dict[str, Any]],
        prev_error: str | None = None,
    ) -> str:
        import torch

        ex_lines = "\n".join(
            f"- operands={ex['operands']} -> expected={ex['expected']:.6g}" for ex in train_examples[:4]
        )
        err_block = f"\nPrevious attempt failed with: {prev_error}\nFix the implementation.\n" if prev_error else ""
        prompt = (
            f"Write ONLY a pure Python function inside a ```python code block.\n"
            f"Allowed imports: math or numpy only. Do NOT use os, sys, open, eval, exec, or dunder attributes.\n"
            f"Task: {spec.description}\n"
            f"Signature: {spec.signature_hint}\n"
            f"Examples:\n{ex_lines}\n{err_block}"
        )
        msgs = [
            {"role": "system", "content": "You write minimal, exact float64 Python math functions."},
            {"role": "user", "content": prompt},
        ]
        chat_p = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        inp = self.tok(chat_p, return_tensors="pt").to(self.device)
        with torch.no_grad():
            out = self.model.generate(
                **inp,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                pad_token_id=self.tok.eos_token_id,
            )
        gen_ids = out[0, inp["input_ids"].shape[1] :]
        raw = self.tok.decode(gen_ids, skip_special_tokens=True)
        return self._extract_python_code(raw)


def run_skill_synthesis_cycle(
    bot: Any,
    spec_id: str,
    *,
    backend: SynthesizerBackend | None = None,
    max_iters: int = 3,
    synth_store_path: str | Path | None = None,
    seed: int = 42,
    run_shadow_gate: bool = True,
    require_adversarial_audit: bool = False,
    existing_anchors: Any | None = None,
    candidate_anchor: Any | None = None,
) -> dict[str, Any]:
    """Synthesize -> AST check -> sandbox eval -> 2x-4x OOD gate -> Dual Shadow Gate -> promote/rollback."""
    from helion.novus_rsi_phase2 import evolution_file_lock, run_autonomous_evolution

    spec = get_skill_spec(spec_id)
    eff_backend = backend or QwenSynthesizerBackend(bot.model, bot.tok, device=getattr(bot, "device", "cuda"))
    store_path = (
        Path(synth_store_path)
        if synth_store_path is not None
        else Path(getattr(bot, "synthesized_skills_path", DEFAULT_SYNTH_SKILLS_PATH))
    )
    active_sha = bot.neural_projector.state_sha256() if getattr(bot, "neural_projector", None) is not None else ""
    active_gen = int(getattr(bot, "current_gen", 0))

    train_ex = spec.sample_cases("train", n=4, seed=seed, scale=1)
    eval_ex = spec.sample_cases("eval", n=6, seed=seed + 7919, scale=1)

    prev_error: str | None = None
    verified_mod: SynthesizedSkillModule | None = None
    failed_source_cache: dict[str, str] = {}
    cache_hits = 0
    attempts = 0
    import hashlib

    for it in range(1, max(1, int(max_iters)) + 1):
        attempts = it
        src = eff_backend.propose(spec, train_ex, prev_error=prev_error)
        src_sha = hashlib.sha256(src.encode("utf-8")).hexdigest()[:16]
        if src_sha in failed_source_cache:
            cache_hits += 1
            prev_error = failed_source_cache[src_sha]
            continue
        safe, violations = verify_ast_safety(src)
        if not safe:
            prev_error = "ast_rejected: " + "; ".join(violations)
            failed_source_cache[src_sha] = prev_error
            continue
        sb = run_in_sandbox(src, [c["operands"] for c in eval_ex])
        if not sb.get("ok"):
            prev_error = str(sb.get("error", "sandbox_failed"))
            failed_source_cache[src_sha] = prev_error
            continue
        eval_ok = 0
        for got, c in zip(sb["results"], eval_ex):
            exp = float(c["expected"])
            if math.isfinite(got) and abs(got - exp) <= max(spec.abs_tol, 1e-6 * abs(exp)):
                eval_ok += 1
        if eval_ok != len(eval_ex):
            prev_error = f"eval_failed: {eval_ok}/{len(eval_ex)} exact matches"
            failed_source_cache[src_sha] = prev_error
            continue
        mod = SynthesizedSkillModule(spec=spec, source_code=src)
        ood_res = mod.ood_scale_eval(scale_factors=(2, 4), seed=seed + 101)
        if float(ood_res.get("pass_rate", 0.0)) < 1.0 - 1e-6:
            prev_error = f"ood_scale_failed: {ood_res.get('passed')}/{ood_res.get('total')} ({ood_res.get('pass_rate')})"
            failed_source_cache[src_sha] = prev_error
            continue
        if require_adversarial_audit:
            from helion.novus_adversarial_audit import IndependentSkillAuditor, verify_certificate_integrity

            auditor = IndependentSkillAuditor()
            cert = auditor.audit(
                spec,
                src,
                existing_anchors=existing_anchors,
                candidate_anchor=candidate_anchor,
                seed=seed,
            )
            ok_int, int_reason = verify_certificate_integrity(src, cert)
            if not cert.passed or not ok_int:
                prev_error = "adversarial_audit_failed: " + (
                    int_reason if not ok_int else "; ".join(cert.failure_reasons)
                )
                failed_source_cache[src_sha] = prev_error
                continue
            mod = SynthesizedSkillModule(spec=spec, source_code=src, audit_certificate=cert.to_dict())
        verified_mod = mod
        break

    if verified_mod is None:
        return {
            "decision": "ROLLED_BACK",
            "stage": "sandbox_or_ood",
            "spec_id": spec_id,
            "module_id": spec.module_id,
            "attempts": attempts,
            "cache_hits": cache_hits,
            "from_gen": active_gen,
            "to_gen": active_gen,
            "active_sha256": active_sha,
            "fail_reasons": [prev_error or "synthesis_failed"],
        }

    # Pure offline registry persistence when shadow gate disabled (e.g., standalone test_03)
    if not run_shadow_gate or getattr(bot, "neural_projector", None) is None or getattr(bot, "skill_registry", None) is None:
        reg = getattr(bot, "skill_registry", None)
        if reg is not None:
            reg.register(verified_mod, require_ood_pass=True)
            synth_mods = [m for m in reg.iter_synthesized()]
            _, mode = save_synthesized_skills(store_path, synth_mods)
        else:
            _, mode = save_synthesized_skills(store_path, [verified_mod])
        return {
            "decision": "SYNTHESIZED",
            "stage": "verified",
            "spec_id": spec_id,
            "module_id": verified_mod.module_id,
            "attempts": attempts,
            "from_gen": active_gen,
            "to_gen": active_gen,
            "saved_path": str(store_path),
            "saved_mode": mode,
            "ood_scale_pass_rate": 1.0,
        }

    # Shadow clone test through Dual Shadow Gate without mutating live bot on failure
    shadow_reg = bot.skill_registry.clone()
    shadow_reg.register(verified_mod, require_ood_pass=True)
    synth_dom = SynthesisVerifiableDomain([spec_id])

    # Temporarily stage rule card in bot._records only for shadow evaluation and restore on rollback
    had_rec = spec.spec_id in bot._records
    orig_rec = bot._records.get(spec.spec_id)
    orig_base_k = bot._base_keys.get(spec.spec_id)
    orig_sal = bot.salience_ledger.get_slot(spec.spec_id) if hasattr(bot, "salience_ledger") else None
    orig_thr = bot.sim_threshold
    orig_promoted = getattr(bot, "_compiled_skills_promoted", False)

    try:
        if not had_rec:
            bot.teach(spec.spec_id, spec.rule_card, trust_tier=TrustTier.OWNER, is_correction=False, taught_by="novus_synth")
        rep = run_autonomous_evolution(
            bot,
            domain=synth_dom,
            n_practice=8,
            n_eval=8,
            seed=seed,
            practice_buffer_path=Path(bot.gen_dir) / f".synth_practice_{spec_id}.jsonl",
            skill_registry=shadow_reg,
        )
        if rep.get("decision") == "PROMOTED":
            bot.skill_registry.register(verified_mod, require_ood_pass=True)
            synth_mods = bot.skill_registry.iter_synthesized()
            _, mode = save_synthesized_skills(store_path, synth_mods)
            rep["spec_id"] = spec_id
            rep["module_id"] = verified_mod.module_id
            rep["attempts"] = attempts
            rep["synth_store_path"] = str(store_path)
            rep["synth_store_mode"] = mode
            return rep
        # Roll back staged rule card so live bot stays byte-identical on failure
        if not had_rec and spec.spec_id in bot._records:
            bot.forget(spec.spec_id)
            bot._base_keys.pop(spec.spec_id, None)
            bot.sim_threshold = orig_thr
            bot._compiled_skills_promoted = orig_promoted
        elif had_rec and orig_rec is not None:
            bot._records[spec.spec_id] = orig_rec
            if orig_base_k is not None:
                bot._base_keys[spec.spec_id] = orig_base_k
            bot.sim_threshold = orig_thr
        rep["spec_id"] = spec_id
        rep["module_id"] = verified_mod.module_id
        rep["attempts"] = attempts
        return rep
    except Exception:
        if not had_rec and spec.spec_id in bot._records:
            bot.forget(spec.spec_id)
            bot._base_keys.pop(spec.spec_id, None)
            bot.sim_threshold = orig_thr
            bot._compiled_skills_promoted = orig_promoted
        raise
    finally:
        _ = orig_sal  # keep variable clear for debugging
        tmp_buf = Path(bot.gen_dir) / f".synth_practice_{spec_id}.jsonl"
        if tmp_buf.exists():
            try:
                tmp_buf.unlink()
            except OSError:
                pass
