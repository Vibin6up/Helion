"""Phase 9 Pillar 9B: Dual-Mode (-I -B / -I -B -O) Hardened Sandbox & killpg Isolation.

100% clean-room original Python implementation.
Attribution:
  The dual-mode normal vs. `-O` byte-identical replay verification, bare-`assert` guard
  rejection, and process-group (`killpg`) timeout cleanup patterns are conceptually
  inspired by `@tomdcore` (Tomás Correia) and https://github.com/Toolbloxindex/OpenStriker
  (MIT License). No external source code or assets are copied.
"""

from __future__ import annotations

import ast
import hashlib
import os
import resource
import signal
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class DualModeReplayResult:
    """Result of executing an isolated Python script under both `-I -B` and `-I -B -O`."""

    passed: bool
    rc_normal: int
    rc_opt: int
    sha256_normal: str
    sha256_opt: str
    stdout: str
    stderr: str
    timed_out: bool
    killed_process_group: bool
    assert_only_rejected: bool
    reasons: tuple[str, ...]
    elapsed_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": bool(self.passed),
            "rc_normal": int(self.rc_normal),
            "rc_opt": int(self.rc_opt),
            "sha256_normal": self.sha256_normal,
            "sha256_opt": self.sha256_opt,
            "timed_out": bool(self.timed_out),
            "killed_process_group": bool(self.killed_process_group),
            "assert_only_rejected": bool(self.assert_only_rejected),
            "reasons": list(self.reasons),
            "elapsed_ms": float(self.elapsed_ms),
        }


def detect_bare_assert_guards(source_code: str) -> tuple[bool, list[str]]:
    """Reject Python sources that rely on bare `assert` statements as unguarded checks.

    Under `python3 -O`, `assert` statements are completely stripped. Any `assert` node
    not paired with an explicit `if ...: raise ...` guard inside the same scope is
    rejected with `bare_assert_guard_forbidden`.
    """
    try:
        tree = ast.parse(source_code)
    except SyntaxError as exc:
        return False, [f"syntax_error:{exc.msg}"]

    assert_nodes = [n for n in ast.walk(tree) if isinstance(n, ast.Assert)]
    if not assert_nodes:
        return True, []

    # Check each scope (module / function body) containing asserts for paired explicit if-raise guards.
    def _has_explicit_if_raise(stmts: list[ast.stmt]) -> bool:
        for st in stmts:
            if isinstance(st, ast.If):
                for sub in ast.walk(st):
                    if isinstance(sub, ast.Raise):
                        return True
        return False

    scopes: list[list[ast.stmt]] = [tree.body]
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            scopes.append(node.body)

    for body in scopes:
        has_assert = any(isinstance(st, ast.Assert) for st in body)
        if not has_assert:
            # Also check nested compound blocks inside this scope (excluding nested defs)
            for st in body:
                if isinstance(st, (ast.If, ast.For, ast.While, ast.With, ast.Try)):
                    if any(isinstance(n, ast.Assert) for n in ast.walk(st)):
                        has_assert = True
                        break
        if has_assert and not _has_explicit_if_raise(body):
            return False, ["bare_assert_guard_forbidden"]

    # Any top-level or nested assert without an explicit paired guard in its enclosing scope is caught above.
    return True, []


def _kill_process_group(proc: subprocess.Popen[str]) -> bool:
    """Terminate an entire subprocess session/group cleanly via SIGKILL."""
    killed = False
    try:
        pgid = os.getpgid(proc.pid)
        os.killpg(pgid, signal.SIGKILL)
        killed = True
    except ProcessLookupError:
        killed = True
    except OSError:
        try:
            proc.kill()
            killed = True
        except OSError:
            pass
    return killed


def _run_single_pass(
    cmd: list[str],
    payload: str,
    cwd: str,
    env: dict[str, str],
    timeout: float,
    mem_bytes: int,
    cpu_s: int,
) -> tuple[int, str, str, bool, bool]:
    """Run one isolated pass in its own session with RLIMIT_AS, RLIMIT_CPU, and killpg cleanup."""

    def _apply_limits() -> None:
        resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes))
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_s, cpu_s))

    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        cwd=cwd,
        env=env,
        start_new_session=True,
        preexec_fn=_apply_limits,
    )
    timed_out = False
    killed_pg = False
    try:
        stdout, stderr = proc.communicate(input=payload, timeout=timeout)
        rc = int(proc.returncode if proc.returncode is not None else -1)
    except subprocess.TimeoutExpired:
        timed_out = True
        killed_pg = _kill_process_group(proc)
        try:
            stdout, stderr = proc.communicate(timeout=2.0)
        except subprocess.TimeoutExpired:
            _kill_process_group(proc)
            stdout, stderr = "", "timeout_drain_expired"
        rc = -9
    return rc, (stdout or ""), (stderr or ""), timed_out, killed_pg


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def run_dual_mode_replay(
    code: str,
    payload: str = "",
    *,
    timeout: float = 5.0,
    mem_mb: int = 512,
    cpu_s: int = 3,
    check_assert_ast: bool = True,
    candidate_source_for_ast: str | None = None,
) -> DualModeReplayResult:
    """Execute code in two fresh isolated subprocesses (`-I -B` and `-I -B -O`).

    Enforces:
      - No bare `ast.Assert` guards used without explicit `if ...: raise ...` checks
      - `RLIMIT_AS` (default 512 MiB), `RLIMIT_CPU` (default 3s), `timeout` (default 5.0s)
      - `start_new_session=True` + `os.killpg(..., SIGKILL)` on timeout (no orphan children)
      - Zero return codes in both modes and byte-identical stdout SHA-256 digests
    """
    t0 = time.perf_counter()
    reasons: list[str] = []

    if check_assert_ast:
        ast_target = candidate_source_for_ast if candidate_source_for_ast is not None else code
        ok_ast, ast_errs = detect_bare_assert_guards(ast_target)
        if not ok_ast:
            reasons.extend(ast_errs)
            return DualModeReplayResult(
                passed=False,
                rc_normal=-1,
                rc_opt=-1,
                sha256_normal="",
                sha256_opt="",
                stdout="",
                stderr="",
                timed_out=False,
                killed_process_group=False,
                assert_only_rejected=("bare_assert_guard_forbidden" in ast_errs),
                reasons=tuple(reasons),
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

    mem_bytes = max(32, int(mem_mb)) * 1024 * 1024
    cpu_lim = max(1, int(cpu_s))
    eff_timeout = max(0.1, float(timeout))
    clean_env = {
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
    }

    with tempfile.TemporaryDirectory() as td:
        script = Path(td) / "_dual_replay_target.py"
        script.write_text(code, encoding="utf-8")

        rc_n, out_n, err_n, to_n, kpg_n = _run_single_pass(
            [sys.executable, "-I", "-B", str(script)],
            payload=payload,
            cwd=td,
            env=clean_env,
            timeout=eff_timeout,
            mem_bytes=mem_bytes,
            cpu_s=cpu_lim,
        )
        sha_n = _sha256_text(out_n)

        if to_n:
            reasons.append(f"timeout_normal:{eff_timeout}s")
            return DualModeReplayResult(
                passed=False,
                rc_normal=rc_n,
                rc_opt=-1,
                sha256_normal=sha_n,
                sha256_opt="",
                stdout=out_n,
                stderr=err_n,
                timed_out=True,
                killed_process_group=kpg_n,
                assert_only_rejected=False,
                reasons=tuple(reasons),
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        rc_o, out_o, err_o, to_o, kpg_o = _run_single_pass(
            [sys.executable, "-I", "-B", "-O", str(script)],
            payload=payload,
            cwd=td,
            env=clean_env,
            timeout=eff_timeout,
            mem_bytes=mem_bytes,
            cpu_s=cpu_lim,
        )
        sha_o = _sha256_text(out_o)

    timed_out = to_n or to_o
    killed_pg = kpg_n or kpg_o
    if to_o:
        reasons.append(f"timeout_opt:{eff_timeout}s")
    if rc_n != 0:
        reasons.append(f"rc_normal_nonzero:{rc_n}")
    if rc_o != 0:
        reasons.append(f"rc_opt_nonzero:{rc_o}")
    if sha_n != sha_o:
        reasons.append(f"dual_mode_hash_mismatch:{sha_n[:12]}!={sha_o[:12]}")

    passed = (not timed_out) and rc_n == 0 and rc_o == 0 and (sha_n == sha_o)
    return DualModeReplayResult(
        passed=passed,
        rc_normal=rc_n,
        rc_opt=rc_o,
        sha256_normal=sha_n,
        sha256_opt=sha_o,
        stdout=out_n,
        stderr=err_n or err_o,
        timed_out=timed_out,
        killed_process_group=killed_pg,
        assert_only_rejected=False,
        reasons=tuple(reasons),
        elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
    )
