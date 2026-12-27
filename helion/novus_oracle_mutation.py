"""Phase 9 Pillar 9A: Oracle Negative Mutation Self-Testing.

100% clean-room original Python/NumPy implementation.
Attribution:
  The negative mutation self-testing pattern (deliberately injecting deterministic
  AST/code mutants and requiring 100% kill rate to reject vacuous or rubber-stamp
  verification oracles) is conceptually inspired by `@tomdcore` (Tomás Correia) and
  https://github.com/Toolbloxindex/OpenStriker (MIT License). No external source code
  or assets are copied.
"""

from __future__ import annotations

import ast
import copy
import json
import math
import os
import time
from dataclasses import dataclass
from typing import Any, Callable, Mapping

import numpy as np

from helion.novus_hardened_sandbox import run_dual_mode_replay

_BATCH_MUTATION_RUNNER = r'''
import json, math, sys

payload = json.loads(sys.stdin.read())
mutants = payload["mutants"]
cases = payload["cases"]
abs_tol = float(payload["abs_tol"])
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
    "str": str,
    "sum": sum,
    "tuple": tuple,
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

outcomes = []
for m in mutants:
    name = m["name"]
    src = m["source"]
    killed = False
    stage = "survived"
    ns = {"__builtins__": safe_builtins}
    try:
        exec(compile(src, f"<mutant_{name}>", "exec"), ns, ns)
        fn = ns.get("compute")
        if not callable(fn):
            killed = True
            stage = "missing_compute"
        else:
            for c in cases:
                ops = dict(c["operands"])
                exp = float(c["expected"])
                tag = str(c["tag"])
                try:
                    val = float(fn(ops))
                except Exception:
                    killed = True
                    stage = f"exception:{tag}"
                    break
                if not math.isfinite(val):
                    killed = True
                    stage = f"non_finite:{tag}"
                    break
                tol = max(abs_tol, 1e-6 * abs(exp))
                if abs(val - exp) > tol:
                    killed = True
                    stage = f"mismatch:{tag}"
                    break
    except Exception:
        killed = True
        stage = "compile_or_exec_error"
    outcomes.append({"name": name, "killed": killed, "stage": stage})

sys.stdout.write(json.dumps({"ok": True, "outcomes": outcomes}))
'''


@dataclass(frozen=True)
class MutantOutcome:
    """Outcome of testing a single deterministic mutant against the verification oracle."""

    name: str
    description: str
    killed: bool
    kill_stage: str
    mutated_source: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "killed": bool(self.killed),
            "kill_stage": self.kill_stage,
        }


@dataclass(frozen=True)
class MutationReport:
    """Aggregated negative mutation self-test report."""

    skill_id: str
    total: int
    killed: int
    survived: int
    kill_rate: float
    vacuous_oracle: bool
    survived_mutants: tuple[str, ...]
    outcomes: tuple[MutantOutcome, ...]
    elapsed_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "skill_id": self.skill_id,
            "total": int(self.total),
            "killed": int(self.killed),
            "survived": int(self.survived),
            "kill_rate": float(self.kill_rate),
            "vacuous_oracle": bool(self.vacuous_oracle),
            "survived_mutants": list(self.survived_mutants),
            "outcomes": [o.to_dict() for o in self.outcomes],
            "elapsed_ms": float(self.elapsed_ms),
        }


def _find_compute_and_return(tree: ast.Module) -> tuple[ast.FunctionDef, int]:
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "compute":
            for idx in range(len(node.body) - 1, -1, -1):
                if isinstance(node.body[idx], ast.Return) and node.body[idx].value is not None:
                    return node, idx
    raise ValueError("Source must define `def compute(operands):` with a return expression")


def _unwrap_float_call(expr: ast.expr) -> tuple[ast.expr, bool]:
    if (
        isinstance(expr, ast.Call)
        and isinstance(expr.func, ast.Name)
        and expr.func.id == "float"
        and len(expr.args) == 1
        and not expr.keywords
    ):
        return expr.args[0], True
    return expr, False


def _wrap_return_expr(tree: ast.Module, transform_fn: Callable[[ast.expr], ast.expr]) -> str:
    t = copy.deepcopy(tree)
    fn, ret_idx = _find_compute_and_return(t)
    ret_stmt = fn.body[ret_idx]
    assert isinstance(ret_stmt, ast.Return) and ret_stmt.value is not None
    inner, was_float = _unwrap_float_call(ret_stmt.value)
    new_inner = transform_fn(inner)
    if was_float:
        ret_stmt.value = ast.Call(func=ast.Name(id="float", ctx=ast.Load()), args=[new_inner], keywords=[])
    else:
        ret_stmt.value = new_inner
    ast.fix_missing_locations(t)
    return ast.unparse(t) + "\n"


def _collect_local_operand_names(fn: ast.FunctionDef, expr: ast.expr) -> list[str]:
    assigned: list[str] = []
    for st in fn.body:
        if isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name):
            nm = st.targets[0].id
            if nm not in assigned:
                assigned.append(nm)
    refs: list[str] = []
    for n in ast.walk(expr):
        if isinstance(n, ast.Name) and n.id in assigned and n.id not in refs:
            refs.append(n.id)
    if refs:
        return refs
    for n in ast.walk(expr):
        if isinstance(n, ast.Name) and n.id not in ("math", "np", "numpy", "float", "abs", "pow") and n.id not in refs:
            refs.append(n.id)
    return refs


def _build_exponent_mutant(expr: ast.expr, fallback_var: str, direction: int) -> ast.expr:
    """Increment/decrement first Pow exponent, or raise first operand var to power 2/3."""
    e = copy.deepcopy(expr)
    mutated = False

    class _PowMut(ast.NodeTransformer):
        def visit_BinOp(self, node: ast.BinOp) -> ast.AST:
            nonlocal mutated
            if not mutated and isinstance(node.op, ast.Pow):
                if isinstance(node.right, ast.Constant) and isinstance(node.right.value, (int, float)):
                    val = float(node.right.value)
                    if direction > 0:
                        new_v = int(val) + 1 if val.is_integer() else val + 1.0
                    else:
                        if val > 1.0:
                            new_v = int(val) - 1 if val.is_integer() else max(0.5, val - 1.0)
                        else:
                            new_v = int(val) + 2 if val.is_integer() else val + 2.0
                    mutated = True
                    node.right = ast.Constant(value=new_v)
                    return node
            return self.generic_visit(node)

    out = _PowMut().visit(e)
    if mutated:
        return out

    # No Pow node present: raise the first operand variable to power 2 (up) or 3 (down)
    exp_k = 2 if direction > 0 else 3
    var_mutated = False

    class _VarPow(ast.NodeTransformer):
        def visit_Name(self, node: ast.Name) -> ast.AST:
            nonlocal var_mutated
            if not var_mutated and node.id == fallback_var:
                var_mutated = True
                return ast.BinOp(left=node, op=ast.Pow(), right=ast.Constant(value=exp_k))
            return node

    out2 = _VarPow().visit(copy.deepcopy(expr))
    if var_mutated:
        return out2
    return ast.BinOp(left=copy.deepcopy(expr), op=ast.Pow(), right=ast.Constant(value=exp_k))


def _build_op_swap_mutant(expr: ast.expr) -> ast.expr:
    e = copy.deepcopy(expr)
    swapped = False
    swap_map = {
        ast.Mult: ast.Add,
        ast.Div: ast.Mult,
        ast.Add: ast.Sub,
        ast.Sub: ast.Add,
        ast.Pow: ast.Mult,
    }

    class _OpSwap(ast.NodeTransformer):
        def visit_BinOp(self, node: ast.BinOp) -> ast.AST:
            nonlocal swapped
            node = self.generic_visit(node)  # type: ignore[assignment]
            if not swapped:
                for src_op, dst_op in swap_map.items():
                    if isinstance(node.op, src_op):
                        node.op = dst_op()
                        swapped = True
                        break
            return node

    out = _OpSwap().visit(e)
    if swapped:
        return out
    return ast.BinOp(left=out, op=ast.Add(), right=ast.Constant(value=1.0))


def _build_drop_operand_mutant(expr: ast.expr, target_var: str) -> ast.expr:
    e = copy.deepcopy(expr)
    replaced = False

    class _Drop(ast.NodeTransformer):
        def visit_Name(self, node: ast.Name) -> ast.AST:
            nonlocal replaced
            if node.id == target_var:
                replaced = True
                return ast.Constant(value=1.0)
            return node

        def visit_Subscript(self, node: ast.Subscript) -> ast.AST:
            nonlocal replaced
            if isinstance(node.slice, ast.Constant) and str(node.slice.value) == target_var:
                replaced = True
                return ast.Constant(value=1.0)
            return self.generic_visit(node)

    out = _Drop().visit(e)
    if replaced:
        return out
    return ast.Constant(value=1.0)


def _extract_anchor_entry(spec: Any | None) -> tuple[dict[str, float], float]:
    if spec is not None:
        ancs = getattr(spec, "reference_anchors", None)
        if ancs:
            first = ancs[0]
            ops = {str(k): float(v) for k, v in dict(first["operands"]).items()}
            exp = float(first["expected"])
            return ops, exp
        sample_fn = getattr(spec, "sample_cases", None)
        if callable(sample_fn):
            cases = sample_fn("eval", n=1, seed=42, scale=1)
            if cases:
                ops = {str(k): float(v) for k, v in dict(cases[0]["operands"]).items()}
                exp = float(cases[0]["expected"])
                return ops, exp
    return {"x": 2.0}, 4.0


def _build_anchor_lookup_stub(spec: Any | None) -> str:
    ops, exp = _extract_anchor_entry(spec)
    fallback = 13.37 if abs(exp) < 1e-9 else 0.0
    conds = " and ".join(f"abs(float(operands.get({k!r}, 0.0)) - ({v!r})) <= 1e-6" for k, v in ops.items())
    return (
        "def compute(operands):\n"
        f"    if {conds}:\n"
        f"        return {exp!r}\n"
        f"    return {fallback!r}\n"
    )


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


def _collect_verification_cases(spec: Any, seed: int) -> list[dict[str, Any]]:
    """Build anchor + multi-scale metamorphic + prime-seeded 5x-10x OOD cases."""
    cases: list[dict[str, Any]] = []
    ancs = getattr(spec, "reference_anchors", None)
    if ancs:
        for i, anc in enumerate(ancs):
            cases.append(
                {
                    "operands": {str(k): float(v) for k, v in dict(anc["operands"]).items()},
                    "expected": float(anc["expected"]),
                    "tag": f"anchor_{i}",
                }
            )
    sample_fn = getattr(spec, "sample_cases", None)
    if callable(sample_fn):
        for i, c in enumerate(sample_fn("eval", n=3, seed=seed + 313, scale=1)):
            cases.append(
                {
                    "operands": {str(k): float(v) for k, v in dict(c["operands"]).items()},
                    "expected": float(c["expected"]),
                    "tag": f"nominal_{i}",
                }
            )
        prime_seed = 7919 * (int(seed) + 1) + 104729
        for idx, sf in enumerate((5, 10)):
            for j, c in enumerate(sample_fn("eval", n=2, seed=prime_seed + 97 * idx, scale=sf)):
                cases.append(
                    {
                        "operands": {str(k): float(v) for k, v in dict(c["operands"]).items()},
                        "expected": float(c["expected"]),
                        "tag": f"ood_{sf}x_{j}",
                    }
                )
    return cases


class OracleMutationTester:
    """Generates 10 deterministic AST/code mutants and requires 100% kill rate (10/10)."""

    REQUIRED_KILL_RATE: float = 1.0

    def generate_mutants(self, source_code: str, spec: Any | None = None) -> list[tuple[str, str, str]]:
        """Return exactly 10 `(name, description, mutated_source)` tuples."""
        tree = ast.parse(source_code)
        fn, ret_idx = _find_compute_and_return(tree)
        ret_stmt = fn.body[ret_idx]
        assert isinstance(ret_stmt, ast.Return) and ret_stmt.value is not None
        inner_expr, _ = _unwrap_float_call(ret_stmt.value)
        op_vars = _collect_local_operand_names(fn, inner_expr)
        first_var = op_vars[0] if op_vars else "operands"
        last_var = op_vars[-1] if op_vars else "operands"

        mutants: list[tuple[str, str, str]] = [
            (
                "negate_output",
                "Negated return expression -(expr)",
                _wrap_return_expr(tree, lambda e: ast.UnaryOp(op=ast.USub(), operand=e)),
            ),
            (
                "scale_2x",
                "Scaled return expression 2.0 * (expr)",
                _wrap_return_expr(tree, lambda e: ast.BinOp(left=ast.Constant(value=2.0), op=ast.Mult(), right=e)),
            ),
            (
                "scale_half",
                "Scaled return expression 0.5 * (expr)",
                _wrap_return_expr(tree, lambda e: ast.BinOp(left=ast.Constant(value=0.5), op=ast.Mult(), right=e)),
            ),
            (
                "add_bias_1",
                "Additive bias (expr) + 1.0",
                _wrap_return_expr(tree, lambda e: ast.BinOp(left=e, op=ast.Add(), right=ast.Constant(value=1.0))),
            ),
            (
                "exponent_up",
                "Incremented exponent (or squared linear term)",
                _wrap_return_expr(tree, lambda e: _build_exponent_mutant(e, first_var, direction=+1)),
            ),
            (
                "exponent_down",
                "Decremented exponent (or cubed linear term)",
                _wrap_return_expr(tree, lambda e: _build_exponent_mutant(e, first_var, direction=-1)),
            ),
            (
                "op_swap",
                "Swapped binary arithmetic operator",
                _wrap_return_expr(tree, lambda e: _build_op_swap_mutant(e)),
            ),
            (
                "drop_operand",
                f"Dropped operand variable {last_var!r} -> 1.0",
                _wrap_return_expr(tree, lambda e: _build_drop_operand_mutant(e, last_var)),
            ),
            (
                "zero_stub",
                "Constant zero stub",
                "def compute(operands):\n    return 0.0\n",
            ),
            (
                "anchor_lookup_stub",
                "Anchor-memorizing lookup stub (fails OOD)",
                _build_anchor_lookup_stub(spec),
            ),
        ]
        assert len(mutants) == 10
        return mutants

    def run(
        self,
        spec: Any,
        source_code: str,
        *,
        oracle_fn: Callable[[str], bool] | None = None,
        seed: int = 42,
        timeout_s: float = 5.0,
    ) -> MutationReport:
        """Run all 10 deterministic mutants against `oracle_fn` or the isolated dual-mode verifier."""
        t0 = time.perf_counter()
        skill_id = str(getattr(spec, "spec_id", "unknown_skill"))
        mutants = self.generate_mutants(source_code, spec=spec)
        outcomes: list[MutantOutcome] = []

        if oracle_fn is not None:
            for name, desc, mut_src in mutants:
                try:
                    accepted = bool(oracle_fn(mut_src))
                except Exception:
                    accepted = False
                outcomes.append(
                    MutantOutcome(
                        name=name,
                        description=desc,
                        killed=(not accepted),
                        kill_stage=("oracle_rejected" if not accepted else "survived"),
                        mutated_source=mut_src,
                    )
                )
        else:
            cases = _collect_verification_cases(spec, seed=seed)
            abs_tol = float(getattr(spec, "abs_tol", 1e-2))
            extra_paths: list[str] = []
            if _uses_numpy(source_code):
                extra_paths.append(os.path.dirname(os.path.dirname(os.path.abspath(np.__file__))))

            payload = json.dumps(
                {
                    "mutants": [{"name": n, "source": s} for n, _, s in mutants],
                    "cases": cases,
                    "abs_tol": abs_tol,
                    "extra_paths": extra_paths,
                }
            )
            replay = run_dual_mode_replay(
                _BATCH_MUTATION_RUNNER,
                payload=payload,
                timeout=timeout_s,
                mem_mb=512,
                cpu_s=3,
                check_assert_ast=False,
            )
            if not replay.passed:
                for name, desc, mut_src in mutants:
                    outcomes.append(
                        MutantOutcome(
                            name=name,
                            description=desc,
                            killed=False,
                            kill_stage="mutation_runner_failed",
                            mutated_source=mut_src,
                        )
                    )
            else:
                data = json.loads(replay.stdout)
                by_name = {str(r["name"]): r for r in data.get("outcomes", [])}
                for name, desc, mut_src in mutants:
                    rec = by_name.get(name, {})
                    killed = bool(rec.get("killed", False))
                    stage = str(rec.get("stage", "survived"))
                    outcomes.append(
                        MutantOutcome(
                            name=name,
                            description=desc,
                            killed=killed,
                            kill_stage=stage,
                            mutated_source=mut_src,
                        )
                    )

        total = len(outcomes)
        killed_n = sum(1 for o in outcomes if o.killed)
        survived_names = tuple(o.name for o in outcomes if not o.killed)
        kill_rate = round(killed_n / max(total, 1), 4)
        vacuous = killed_n < total
        return MutationReport(
            skill_id=skill_id,
            total=total,
            killed=killed_n,
            survived=total - killed_n,
            kill_rate=kill_rate,
            vacuous_oracle=vacuous,
            survived_mutants=survived_names,
            outcomes=tuple(outcomes),
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )
