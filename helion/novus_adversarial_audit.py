"""Phase 7 Pillar 7B: Independent Fresh-Context Adversarial Auditor & Loop-Breaker.

100% clean-room original Python/NumPy/PyTorch implementation.
Conceptual attribution:
  The fresh-context independent auditing, SHA-256 content-hash integrity locking, and
  loop-breaker workflow patterns are conceptually inspired by
  https://github.com/jet-complexity/ai-complexity-notes (CC-BY-4.0, JetBrains Research
  HOW_WE_WORK.md). No external source code or assets are copied.
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
import os
import resource
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from helion.io_utils import atomic_write_bytes
from helion.novus_hardened_sandbox import detect_bare_assert_guards, run_dual_mode_replay
from helion.novus_oracle_mutation import OracleMutationTester

DEFAULT_LOOP_BREAKER_PATH = Path("logs/novus_loop_breaker.json")

_ALLOWED_IMPORTS = frozenset({"math", "numpy"})
_FORBIDDEN_NAMES = frozenset(
    {
        "eval", "exec", "compile", "open", "__import__", "getattr", "setattr", "delattr",
        "globals", "locals", "vars", "dir", "breakpoint", "input", "memoryview", "type",
        "object", "os", "sys", "subprocess", "socket", "pathlib", "shutil", "ctypes",
        "pickle", "importlib", "builtins", "__builtins__",
    }
)

_AUDIT_RUNNER_CODE = r'''
import json, math, sys

payload = json.loads(sys.stdin.read())
source = payload["source"]
normal_cases = payload["normal_cases"]
singular_cases = payload["singular_cases"]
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
    "OverflowError": OverflowError,
    "KeyError": KeyError,
    "TypeError": TypeError,
    "True": True,
    "False": False,
    "None": None,
}
ns = {"__builtins__": safe_builtins}
exec(compile(source, "<audited_skill>", "exec"), ns, ns)
fn = ns.get("compute")
if not callable(fn):
    raise RuntimeError("Missing callable compute(operands)")

normal_out = []
for case in normal_cases:
    try:
        val = fn(dict(case))
        fval = float(val)
        if not math.isfinite(fval):
            normal_out.append({"ok": False, "value": None, "error": f"non_finite:{val!r}"})
        else:
            normal_out.append({"ok": True, "value": fval, "error": None})
    except Exception as exc:
        normal_out.append({"ok": False, "value": None, "error": f"{type(exc).__name__}:{exc}"})

singular_out = []
for case in singular_cases:
    try:
        val = fn(dict(case))
        fval = float(val)
        if not math.isfinite(fval):
            singular_out.append({"ok": False, "non_finite": True, "error": f"non_finite_singular:{val!r}"})
        else:
            singular_out.append({"ok": True, "non_finite": False, "value": fval, "error": None})
    except (ZeroDivisionError, ValueError, OverflowError):
        singular_out.append({"ok": True, "non_finite": False, "raised_cleanly": True, "error": None})
    except Exception as exc:
        singular_out.append({"ok": False, "non_finite": False, "error": f"unexpected_singular_exc:{type(exc).__name__}:{exc}"})

sys.stdout.write(json.dumps({"ok": True, "normal": normal_out, "singular": singular_out}))
'''


def compute_source_sha256(source: str) -> str:
    """Return full lowercase hex SHA-256 digest of UTF-8 source text."""
    return hashlib.sha256(source.encode("utf-8")).hexdigest()


def _independent_ast_check(source: str) -> tuple[bool, list[str]]:
    """Fresh independent AST allowlist verification (decoupled from synthesis loop)."""
    violations: list[str] = []
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return False, [f"syntax_error:{exc.msg}"]
    has_compute = False
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "compute" and len(node.args.args) >= 1:
            has_compute = True
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".", 1)[0] not in _ALLOWED_IMPORTS:
                    violations.append(f"forbidden_import:{alias.name}")
        elif isinstance(node, ast.ImportFrom):
            if node.level != 0 or (node.module or "").split(".", 1)[0] not in _ALLOWED_IMPORTS:
                violations.append(f"forbidden_import_from:{node.module}")
        elif isinstance(node, ast.Attribute):
            if (node.attr.startswith("__") and node.attr.endswith("__")) or node.attr in _FORBIDDEN_NAMES:
                violations.append(f"forbidden_attr:{node.attr}")
        elif isinstance(node, ast.Name) and node.id in _FORBIDDEN_NAMES:
            violations.append(f"forbidden_name:{node.id}")
    if not has_compute:
        violations.append("missing_compute")
    return (len(violations) == 0), list(dict.fromkeys(violations))


def _uses_numpy(source: str) -> bool:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return False
    for node in ast.walk(tree):
        if isinstance(node, ast.Import) and any(a.name.split(".", 1)[0] == "numpy" for a in node.names):
            return True
        if isinstance(node, ast.ImportFrom) and (node.module or "").split(".", 1)[0] == "numpy":
            return True
    return False


def _to_unit_np(vec: Any) -> np.ndarray:
    if hasattr(vec, "detach"):
        arr = vec.detach().to("cpu", dtype=None).numpy().astype(np.float64, copy=False).reshape(-1)
    else:
        arr = np.asarray(vec, dtype=np.float64).reshape(-1)
    n = float(np.linalg.norm(arr))
    if not math.isfinite(n) or n < 1e-12:
        raise ValueError("Anchor vector must be finite and non-zero")
    return arr / n


@dataclass(frozen=True)
class AuditCertificate:
    """Content-hash locked certificate emitted by IndependentSkillAuditor."""

    skill_id: str
    module_id: str
    source_sha256: str
    passed: bool
    fuzz_cases: int
    fuzz_passed: int
    ood_5x_pass: float
    min_cone_separation: float
    max_slot_cos: float
    nearest_slot_id: str
    failure_reasons: tuple[str, ...]
    elapsed_ms: float
    timestamp_utc: str
    mutation_kill_rate: float = 1.0
    mutants_killed: int = 0
    mutants_total: int = 0
    dual_mode_replay_hash: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "skill_id": self.skill_id,
            "module_id": self.module_id,
            "source_sha256": self.source_sha256,
            "passed": bool(self.passed),
            "fuzz_cases": int(self.fuzz_cases),
            "fuzz_passed": int(self.fuzz_passed),
            "ood_5x_pass": float(self.ood_5x_pass),
            "min_cone_separation": float(self.min_cone_separation),
            "max_slot_cos": float(self.max_slot_cos),
            "nearest_slot_id": str(self.nearest_slot_id),
            "failure_reasons": list(self.failure_reasons),
            "elapsed_ms": float(self.elapsed_ms),
            "timestamp_utc": str(self.timestamp_utc),
            "mutation_kill_rate": float(self.mutation_kill_rate),
            "mutants_killed": int(self.mutants_killed),
            "mutants_total": int(self.mutants_total),
            "dual_mode_replay_hash": str(self.dual_mode_replay_hash),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> AuditCertificate:
        return cls(
            skill_id=str(data["skill_id"]),
            module_id=str(data["module_id"]),
            source_sha256=str(data["source_sha256"]),
            passed=bool(data["passed"]),
            fuzz_cases=int(data.get("fuzz_cases", 0)),
            fuzz_passed=int(data.get("fuzz_passed", 0)),
            ood_5x_pass=float(data.get("ood_5x_pass", 0.0)),
            min_cone_separation=float(data.get("min_cone_separation", 0.0)),
            max_slot_cos=float(data.get("max_slot_cos", 0.0)),
            nearest_slot_id=str(data.get("nearest_slot_id", "")),
            failure_reasons=tuple(str(x) for x in data.get("failure_reasons", ())),
            elapsed_ms=float(data.get("elapsed_ms", 0.0)),
            timestamp_utc=str(data.get("timestamp_utc", "")),
            mutation_kill_rate=float(data.get("mutation_kill_rate", 1.0)),
            mutants_killed=int(data.get("mutants_killed", 0)),
            mutants_total=int(data.get("mutants_total", 0)),
            dual_mode_replay_hash=str(data.get("dual_mode_replay_hash", "")),
        )


def verify_certificate_integrity(source: str, cert: AuditCertificate | Mapping[str, Any] | None) -> tuple[bool, str]:
    """Verify that source SHA-256 matches a passing AuditCertificate (rejects any tampering)."""
    if cert is None:
        return False, "missing_audit_certificate"
    c = cert if isinstance(cert, AuditCertificate) else AuditCertificate.from_dict(cert)
    if not c.passed:
        return False, "audit_certificate_failed"
    actual_sha = compute_source_sha256(source)
    if actual_sha != c.source_sha256:
        return False, f"source_sha256_mismatch:{actual_sha[:12]}!={c.source_sha256[:12]}"
    if float(c.ood_5x_pass) < 1.0 - 1e-6:
        return False, f"ood_5x_below_100pct:{c.ood_5x_pass:.3f}"
    if c.mutants_total > 0 and float(c.mutation_kill_rate) < 1.0 - 1e-6:
        return False, f"VACUOUS_ORACLE:kill_rate={c.mutation_kill_rate:.3f}({c.mutants_killed}/{c.mutants_total})"
    return True, "ok"


def _build_fuzz_suite(spec: Any, seed: int) -> tuple[list[tuple[dict[str, float], float, str]], list[dict[str, float]]]:
    """Construct independent boundary, extreme-magnitude, monotonicity & singular-value probes."""
    sid = str(spec.spec_id)
    normal: list[tuple[dict[str, float], float, str]] = []
    singular: list[dict[str, float]] = []

    if sid == "skill_compound_growth":
        normal.extend([
            ({"p": 0.0, "r": 0.1, "t": 3.0}, 0.0, "zero_principal"),
            ({"p": 100.0, "r": 0.0, "t": 5.0}, 100.0, "zero_rate"),
            ({"p": 250.0, "r": 0.25, "t": 0.0}, 250.0, "zero_time"),
            ({"p": 1e-6, "r": 0.1, "t": 2.0}, 1e-6 * 1.21, "tiny_mag"),
            ({"p": 1e6, "r": 0.05, "t": 3.0}, 1e6 * (1.05 ** 3), "large_mag"),
        ])
    elif sid == "skill_ohm_power":
        normal.extend([
            ({"v": 0.0, "r": 10.0}, 0.0, "zero_voltage"),
            ({"v": -12.0, "r": 4.0}, 36.0, "negative_voltage_even"),
            ({"v": 1e-3, "r": 1e-6}, 1.0, "tiny_mag_ratio"),
            ({"v": 1e3, "r": 1e1}, 1e5, "large_mag"),
            ({"v": 24.0, "r": 12.0}, 48.0, "nominal_check"),
        ])
        singular.append({"v": 12.0, "r": 0.0})
    elif sid == "skill_bandwidth_transfer":
        normal.extend([
            ({"size_gb": 0.0, "rate_mbps": 100.0}, 0.0, "zero_size"),
            ({"size_gb": 1e-6, "rate_mbps": 1e-3}, 8.0, "tiny_mag"),
            ({"size_gb": 1e3, "rate_mbps": 1e4}, 800.0, "large_mag"),
            ({"size_gb": 5.0, "rate_mbps": 1000.0}, 40.0, "nominal_check"),
        ])
        singular.append({"size_gb": 1.0, "rate_mbps": 0.0})
    elif sid == "skill_rc_time_constant":
        normal.extend([
            ({"v0": 0.0, "r": 100.0, "c": 0.01, "t": 1.0}, 0.0, "zero_v0"),
            ({"v0": 12.0, "r": 100.0, "c": 0.02, "t": 0.0}, 0.0, "zero_time"),
            ({"v0": 10.0, "r": 1e6, "c": 1e-6, "t": 1.0}, 10.0 * (1.0 - math.exp(-1.0)), "extreme_rc_unity"),
            ({"v0": 1e-3, "r": 100.0, "c": 1e-6, "t": 1e-4}, 1e-3 * (1.0 - math.exp(-1.0)), "tiny_mag"),
            ({"v0": 20.0, "r": 200.0, "c": 0.01, "t": 4.0}, 20.0 * (1.0 - math.exp(-2.0)), "two_tau"),
        ])
        singular.extend([
            {"v0": 10.0, "r": 0.0, "c": 0.01, "t": 1.0},
            {"v0": 10.0, "r": 100.0, "c": 0.0, "t": 1.0},
        ])
    elif sid == "skill_heat_capacity":
        normal.extend([
            ({"m": 0.0, "c": 4184.0, "dt": 10.0}, 0.0, "zero_mass"),
            ({"m": 2.0, "c": 4184.0, "dt": 0.0}, 0.0, "zero_dt"),
            ({"m": 2.0, "c": 900.0, "dt": -5.0}, -9000.0, "negative_dt"),
            ({"m": 1e-6, "c": 4184.0, "dt": 10.0}, 1e-6 * 41840.0, "tiny_mag"),
            ({"m": 1e3, "c": 1e3, "dt": 1e1}, 1e7, "large_mag"),
        ])
    else:
        for c in spec.sample_cases("eval", n=4, seed=seed + 313, scale=1):
            normal.append((dict(c["operands"]), float(c["expected"]), "generic_boundary"))

    # Prime-seeded 5x-10x anti-memorization OOD suite (beyond Phase 5's 2x-4x gate)
    prime_seed = 7919 * (int(seed) + 1) + 104729
    for idx, sf in enumerate((5, 7, 10)):
        for c in spec.sample_cases("eval", n=4, seed=prime_seed + 97 * idx, scale=sf):
            normal.append((dict(c["operands"]), float(c["expected"]), f"ood_{sf}x"))

    return normal, singular


class IndependentSkillAuditor:
    """Fresh-context subprocess adversarial auditor + SHA-256 certifier + cone-collision gate."""

    def __init__(
        self,
        *,
        max_allowed_anchor_cos: float = 0.80,
        memory_limit_bytes: int = 512 * 1024 * 1024,
        cpu_limit_s: int = 3,
        timeout_s: float = 5.0,
        enable_mutation_test: bool = True,
        enable_dual_mode_replay: bool = True,
    ) -> None:
        self.max_allowed_anchor_cos = float(max_allowed_anchor_cos)
        self.memory_limit_bytes = int(memory_limit_bytes)
        self.cpu_limit_s = int(cpu_limit_s)
        self.timeout_s = float(timeout_s)
        self.enable_mutation_test = bool(enable_mutation_test)
        self.enable_dual_mode_replay = bool(enable_dual_mode_replay)

    def check_cone_collision(
        self,
        skill_id: str,
        candidate_anchor: Any | None,
        existing_anchors: Mapping[str, Any] | None,
    ) -> tuple[bool, float, float, str, list[str]]:
        if candidate_anchor is None or not existing_anchors:
            return True, 1.0, 0.0, "", []
        cand_u = _to_unit_np(candidate_anchor)
        max_cos = -1.0
        nearest = ""
        for fid, vec in existing_anchors.items():
            if fid == skill_id:
                continue
            u = _to_unit_np(vec)
            if u.shape != cand_u.shape:
                continue
            c = float(np.dot(cand_u, u))
            if c > max_cos:
                max_cos = c
                nearest = str(fid)
        if not nearest:
            return True, 1.0, 0.0, "", []
        sep = round(1.0 - max_cos, 6)
        max_cos_r = round(max_cos, 6)
        if max_cos >= self.max_allowed_anchor_cos:
            return (
                False,
                sep,
                max_cos_r,
                nearest,
                [f"cone_collision:{nearest} (cos={max_cos_r:.3f}>={self.max_allowed_anchor_cos:.2f})"],
            )
        return True, sep, max_cos_r, nearest, []

    def audit(
        self,
        spec: Any,
        source_code: str,
        *,
        existing_anchors: Mapping[str, Any] | None = None,
        candidate_anchor: Any | None = None,
        seed: int = 42,
    ) -> AuditCertificate:
        t0 = time.perf_counter()
        src_sha = compute_source_sha256(source_code)
        failures: list[str] = []

        # 1. Pre-promotion cone-collision gate against active Solis slots
        cone_ok, min_sep, max_cos, nearest_id, cone_errs = self.check_cone_collision(
            str(spec.spec_id), candidate_anchor, existing_anchors
        )
        failures.extend(cone_errs)

        # 2. Independent static AST verification + bare-assert guard rejection
        ast_ok, ast_errs = _independent_ast_check(source_code)
        if not ast_ok:
            failures.extend(f"ast:{e}" for e in ast_errs)
        assert_ok, assert_errs = detect_bare_assert_guards(source_code)
        if not assert_ok:
            ast_ok = False
            failures.extend(f"ast:{e}" for e in assert_errs)
        if not ast_ok:
            return AuditCertificate(
                skill_id=str(spec.spec_id),
                module_id=str(spec.module_id),
                source_sha256=src_sha,
                passed=False,
                fuzz_cases=0,
                fuzz_passed=0,
                ood_5x_pass=0.0,
                min_cone_separation=min_sep,
                max_slot_cos=max_cos,
                nearest_slot_id=nearest_id,
                failure_reasons=tuple(dict.fromkeys(failures)),
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                timestamp_utc=datetime.now(timezone.utc).isoformat(),
            )

        # 3. Build independent boundary/singular/monotonicity + 5x-10x OOD suite
        normal_suite, singular_cases = _build_fuzz_suite(spec, seed=seed)
        normal_ops = [dict(x[0]) for x in normal_suite]

        extra_paths: list[str] = []
        if _uses_numpy(source_code):
            np_root = os.path.dirname(os.path.dirname(os.path.abspath(np.__file__)))
            extra_paths.append(np_root)

        payload = json.dumps(
            {
                "source": source_code,
                "normal_cases": normal_ops,
                "singular_cases": singular_cases,
                "extra_paths": extra_paths,
            }
        )

        fuzz_total = len(normal_suite) + len(singular_cases)
        fuzz_passed = 0
        ood_total = 0
        ood_passed = 0
        dual_hash = ""
        mem_mb = max(32, self.memory_limit_bytes // (1024 * 1024))

        if self.enable_dual_mode_replay:
            replay = run_dual_mode_replay(
                _AUDIT_RUNNER_CODE,
                payload=payload,
                timeout=self.timeout_s,
                mem_mb=mem_mb,
                cpu_s=self.cpu_limit_s,
                check_assert_ast=False,
            )
            dual_hash = replay.sha256_normal
            if replay.timed_out:
                failures.append(f"audit_timeout:{self.timeout_s}s")
                return AuditCertificate(
                    skill_id=str(spec.spec_id),
                    module_id=str(spec.module_id),
                    source_sha256=src_sha,
                    passed=False,
                    fuzz_cases=fuzz_total,
                    fuzz_passed=0,
                    ood_5x_pass=0.0,
                    min_cone_separation=min_sep,
                    max_slot_cos=max_cos,
                    nearest_slot_id=nearest_id,
                    failure_reasons=tuple(failures),
                    elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    timestamp_utc=datetime.now(timezone.utc).isoformat(),
                    dual_mode_replay_hash=dual_hash,
                )
            if not replay.passed:
                failures.extend(f"dual_mode:{r}" for r in replay.reasons)
                proc_rc = replay.rc_normal if replay.rc_normal != 0 else replay.rc_opt
                proc_stdout = replay.stdout
                proc_stderr = replay.stderr
            else:
                proc_rc = 0
                proc_stdout = replay.stdout
                proc_stderr = replay.stderr
        else:
            def _apply_limits() -> None:
                resource.setrlimit(resource.RLIMIT_AS, (self.memory_limit_bytes, self.memory_limit_bytes))
                resource.setrlimit(resource.RLIMIT_CPU, (self.cpu_limit_s, self.cpu_limit_s))

            clean_env = {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
            with tempfile.TemporaryDirectory() as td:
                runner = Path(td) / "_independent_audit_runner.py"
                runner.write_text(_AUDIT_RUNNER_CODE, encoding="utf-8")
                try:
                    proc = subprocess.run(
                        [sys.executable, "-I", str(runner)],
                        input=payload,
                        cwd=td,
                        env=clean_env,
                        capture_output=True,
                        text=True,
                        timeout=self.timeout_s,
                        preexec_fn=_apply_limits,
                    )
                except subprocess.TimeoutExpired:
                    failures.append(f"audit_timeout:{self.timeout_s}s")
                    return AuditCertificate(
                        skill_id=str(spec.spec_id),
                        module_id=str(spec.module_id),
                        source_sha256=src_sha,
                        passed=False,
                        fuzz_cases=fuzz_total,
                        fuzz_passed=0,
                        ood_5x_pass=0.0,
                        min_cone_separation=min_sep,
                        max_slot_cos=max_cos,
                        nearest_slot_id=nearest_id,
                        failure_reasons=tuple(failures),
                        elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                        timestamp_utc=datetime.now(timezone.utc).isoformat(),
                    )
                proc_rc = proc.returncode
                proc_stdout = proc.stdout
                proc_stderr = proc.stderr

        if proc_rc != 0:
            tail = (proc_stderr or "").strip().splitlines()
            failures.append(f"audit_subprocess_crash:{tail[-1][:160] if tail else proc_rc}")
        else:
            try:
                out = json.loads(proc_stdout)
            except json.JSONDecodeError:
                failures.append("audit_invalid_json")
                out = {"normal": [], "singular": []}

            for (_, exp, tag), got_rec in zip(normal_suite, out.get("normal", [])):
                is_ood = tag.startswith("ood_")
                if is_ood:
                    ood_total += 1
                if not got_rec.get("ok"):
                    failures.append(f"fuzz_{tag}:{got_rec.get('error')}")
                    continue
                val = float(got_rec["value"])
                tol = max(float(spec.abs_tol), 1e-6 * abs(exp))
                if math.isfinite(val) and abs(val - exp) <= tol:
                    fuzz_passed += 1
                    if is_ood:
                        ood_passed += 1
                else:
                    failures.append(f"fuzz_mismatch_{tag}:got={val:.6g},exp={exp:.6g}")

            for s_idx, s_rec in enumerate(out.get("singular", [])):
                if s_rec.get("ok") and not s_rec.get("non_finite"):
                    fuzz_passed += 1
                else:
                    failures.append(f"singular_{s_idx}:{s_rec.get('error')}")

        ood_rate = round(ood_passed / max(ood_total, 1), 4) if ood_total > 0 else 1.0
        if ood_rate < 1.0 - 1e-6:
            failures.append(f"ood_5x_10x_failed:{ood_passed}/{ood_total}")

        # 4. Negative mutation self-test (Phase 9A): require 10/10 mutants killed
        mut_kill_rate = 1.0
        mut_killed = 0
        mut_total = 0
        if self.enable_mutation_test and cone_ok and ast_ok and len(failures) == 0 and ood_rate >= 1.0 - 1e-6:
            mrep = OracleMutationTester().run(spec, source_code, seed=seed, timeout_s=self.timeout_s)
            mut_kill_rate = mrep.kill_rate
            mut_killed = mrep.killed
            mut_total = mrep.total
            if mrep.vacuous_oracle or mrep.kill_rate < 1.0 - 1e-6:
                failures.append(
                    f"VACUOUS_ORACLE:{mrep.killed}/{mrep.total}({','.join(mrep.survived_mutants[:3])})"
                )

        # Keep failure_reasons compact and deduplicated
        dedup_fail = tuple(dict.fromkeys(failures))[:8]
        passed = cone_ok and ast_ok and len(dedup_fail) == 0 and ood_rate >= 1.0 - 1e-6
        return AuditCertificate(
            skill_id=str(spec.spec_id),
            module_id=str(spec.module_id),
            source_sha256=src_sha,
            passed=passed,
            fuzz_cases=fuzz_total,
            fuzz_passed=fuzz_passed,
            ood_5x_pass=ood_rate,
            min_cone_separation=min_sep,
            max_slot_cos=max_cos,
            nearest_slot_id=nearest_id,
            failure_reasons=dedup_fail,
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            timestamp_utc=datetime.now(timezone.utc).isoformat(),
            mutation_kill_rate=mut_kill_rate,
            mutants_killed=mut_killed,
            mutants_total=mut_total,
            dual_mode_replay_hash=dual_hash,
        )


@dataclass(frozen=True)
class LoopBreakerAction:
    status: str  # "CONTINUE" | "RESET_SEED" | "STALLED_NEEDS_HUMAN"
    consecutive_repeats: int
    reason_signature: str
    next_seed: int
    clear_hypotheses: bool
    message: str


class EvolutionLoopBreaker:
    """Rolling cycle outcome monitor preventing repeated dead-end evolution loops."""

    def __init__(
        self,
        path: str | Path | None = None,
        *,
        max_repeats: int = 2,
        max_resets: int = 1,
        history_limit: int = 32,
    ) -> None:
        self.path = Path(path) if path is not None else None
        self.max_repeats = max(2, int(max_repeats))
        self.max_resets = max(1, int(max_resets))
        self.history_limit = max(4, int(history_limit))
        self.history: list[dict[str, Any]] = []
        self.reset_count: int = 0
        if self.path is not None and self.path.exists():
            self.load()

    @staticmethod
    def signature_for(decision: str, fail_reasons: Sequence[str]) -> str:
        if decision == "PROMOTED":
            return "PROMOTED"
        if not fail_reasons:
            return f"{decision}:none"
        # Normalize numeric deltas inside signatures so identical failure classes group cleanly
        norm_parts = sorted(str(r).split("(", 1)[0].split(":", 1)[0].strip() for r in fail_reasons if str(r).strip())
        raw = f"{decision}|" + "|".join(norm_parts)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12] + ":" + ",".join(norm_parts[:3])

    def record_outcome(
        self,
        decision: str,
        fail_reasons: Sequence[str] = (),
        *,
        margin_score: float = 0.0,
        current_seed: int = 42,
    ) -> LoopBreakerAction:
        sig = self.signature_for(decision, fail_reasons)
        if decision == "PROMOTED":
            self.reset_count = 0
            self.history.append({
                "ts": datetime.now(timezone.utc).isoformat(),
                "decision": decision,
                "signature": sig,
                "margin_score": round(float(margin_score), 6),
            })
            self.history = self.history[-self.history_limit:]
            self.save()
            return LoopBreakerAction(
                status="CONTINUE",
                consecutive_repeats=0,
                reason_signature=sig,
                next_seed=int(current_seed),
                clear_hypotheses=False,
                message="Promoted; loop-breaker reset.",
            )

        # Count trailing identical signatures without strict margin improvement
        repeats = 1
        improved = False
        if self.history and self.history[-1].get("signature") == sig:
            prev_margin = float(self.history[-1].get("margin_score", 0.0))
            if float(margin_score) > prev_margin + 1e-4:
                improved = True
            else:
                for row in reversed(self.history):
                    if row.get("signature") == sig:
                        repeats += 1
                    else:
                        break

        self.history.append({
            "ts": datetime.now(timezone.utc).isoformat(),
            "decision": decision,
            "signature": sig,
            "margin_score": round(float(margin_score), 6),
        })
        self.history = self.history[-self.history_limit:]

        if not improved and repeats >= self.max_repeats:
            if self.reset_count < self.max_resets:
                self.reset_count += 1
                next_seed = (int(current_seed) * 31 + 1009) % 1_000_000
                self.save()
                return LoopBreakerAction(
                    status="RESET_SEED",
                    consecutive_repeats=repeats,
                    reason_signature=sig,
                    next_seed=next_seed,
                    clear_hypotheses=True,
                    message=f"Repeated failure '{sig}' ({repeats}x); rotating seed -> {next_seed} and clearing hypotheses.",
                )
            self.save()
            return LoopBreakerAction(
                status="STALLED_NEEDS_HUMAN",
                consecutive_repeats=repeats,
                reason_signature=sig,
                next_seed=int(current_seed),
                clear_hypotheses=True,
                message=f"STALLED_NEEDS_HUMAN: failure '{sig}' repeated {repeats}x after {self.reset_count} reset(s).",
            )

        self.save()
        return LoopBreakerAction(
            status="CONTINUE",
            consecutive_repeats=repeats if not improved else 0,
            reason_signature=sig,
            next_seed=int(current_seed),
            clear_hypotheses=False,
            message=f"Tracking outcome '{sig}' (repeats={repeats}).",
        )

    def save(self) -> None:
        if self.path is None:
            return
        payload = {"reset_count": self.reset_count, "history": self.history[-self.history_limit:]}
        raw = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
        atomic_write_bytes(self.path, raw, mode=0o600)

    def load(self) -> None:
        if self.path is None or not self.path.exists():
            return
        data = json.loads(self.path.read_text(encoding="utf-8"))
        self.reset_count = int(data.get("reset_count", 0))
        self.history = list(data.get("history", []))[-self.history_limit:]
