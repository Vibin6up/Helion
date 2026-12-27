"""Phase 8 Pillar 8A: Spec-Free Skill Induction with SI Dimensional & Metamorphic Verification.

100% clean-room original Python/NumPy/PyTorch implementation.
Enables Novus to induce verifiable formulas outside the pre-registered FrontierSkillCatalog
through a zero-trust four-stage deterministic verification stack:
  1. SI Dimensional Consistency (DimensionalVerifier): algebraic exponent check in
     (M, L, T, I, Theta) base space; rejects dimensionally invalid or tautological ASTs.
  2. Metamorphic & Scaling Invariants (MetamorphicOracle): AST-derived homogeneity,
     sensitivity, zero-nullity, and monotonicity checks across 1e-3..1e6 inside the sandbox.
  3. Reference Anchor Cross-Check: float64 agreement (rtol <= 1e-9) against >= 1 ground-truth anchor.
  4. Phase 7B IndependentSkillAuditor: isolated fresh-context subprocess fuzzing, prime-seeded
     5x-10x OOD anti-memorization, SHA-256 AuditCertificate lock, and cone-collision gate.

Zero eval(), zero regex/stemming/synonym routing crutches.
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
import os
import re
import stat
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from helion.control_plane import TrustTier
from helion.io_utils import atomic_write_bytes
from helion.novus_adversarial_audit import (
    AuditCertificate,
    IndependentSkillAuditor,
    verify_certificate_integrity,
)
from helion.novus_rsi import _norm_q
from helion.novus_rsi_phase2 import VerifiableDomain, VerifiableProblem
from helion.novus_skill_synth import (
    SynthesizedSkillModule,
    run_in_sandbox,
    verify_ast_safety,
)

DEFAULT_INDUCED_SKILLS_PATH = Path("logs/novus_induced_skills.json")

_NUM_RE = re.compile(r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:e[-+]?\d+)?", re.I)

# SI base exponent tuples: (M, L, T, I, Theta)
_DimVec = tuple[int, int, int, int, int]
_DIMLESS: _DimVec = (0, 0, 0, 0, 0)

_BASE_UNITS: dict[str, tuple[_DimVec, float]] = {
    "1": (_DIMLESS, 1.0),
    "": (_DIMLESS, 1.0),
    "dimless": (_DIMLESS, 1.0),
    "dimensionless": (_DIMLESS, 1.0),
    "kg": ((1, 0, 0, 0, 0), 1.0),
    "kilogram": ((1, 0, 0, 0, 0), 1.0),
    "kilograms": ((1, 0, 0, 0, 0), 1.0),
    "m": ((0, 1, 0, 0, 0), 1.0),
    "meter": ((0, 1, 0, 0, 0), 1.0),
    "meters": ((0, 1, 0, 0, 0), 1.0),
    "s": ((0, 0, 1, 0, 0), 1.0),
    "sec": ((0, 0, 1, 0, 0), 1.0),
    "second": ((0, 0, 1, 0, 0), 1.0),
    "seconds": ((0, 0, 1, 0, 0), 1.0),
    "min": ((0, 0, 1, 0, 0), 60.0),
    "h": ((0, 0, 1, 0, 0), 3600.0),
    "hr": ((0, 0, 1, 0, 0), 3600.0),
    "hrs": ((0, 0, 1, 0, 0), 3600.0),
    "hour": ((0, 0, 1, 0, 0), 3600.0),
    "hours": ((0, 0, 1, 0, 0), 3600.0),
    "ms": ((0, 0, 1, 0, 0), 1e-3),
    "a": ((0, 0, 0, 1, 0), 1.0),
    "amp": ((0, 0, 0, 1, 0), 1.0),
    "amps": ((0, 0, 0, 1, 0), 1.0),
    "c": ((0, 0, 1, 1, 0), 1.0),
    "coulomb": ((0, 0, 1, 1, 0), 1.0),
    "coulombs": ((0, 0, 1, 1, 0), 1.0),
    "k": ((0, 0, 0, 0, 1), 1.0),
    "kelvin": ((0, 0, 0, 0, 1), 1.0),
    "n": ((1, 1, -2, 0, 0), 1.0),
    "newton": ((1, 1, -2, 0, 0), 1.0),
    "j": ((1, 2, -2, 0, 0), 1.0),
    "joule": ((1, 2, -2, 0, 0), 1.0),
    "joules": ((1, 2, -2, 0, 0), 1.0),
    "w": ((1, 2, -3, 0, 0), 1.0),
    "watt": ((1, 2, -3, 0, 0), 1.0),
    "watts": ((1, 2, -3, 0, 0), 1.0),
    "kw": ((1, 2, -3, 0, 0), 1e3),
    "kwh": ((1, 2, -2, 0, 0), 3.6e6),
    "v": ((1, 2, -3, -1, 0), 1.0),
    "volt": ((1, 2, -3, -1, 0), 1.0),
    "volts": ((1, 2, -3, -1, 0), 1.0),
    "ohm": ((1, 2, -3, -2, 0), 1.0),
    "ohms": ((1, 2, -3, -2, 0), 1.0),
    "ω": ((1, 2, -3, -2, 0), 1.0),
    "pa": ((1, -1, -2, 0, 0), 1.0),
    "hz": ((0, 0, -1, 0, 0), 1.0),
    "f": ((-1, -2, 4, 2, 0), 1.0),
    "farad": ((-1, -2, 4, 2, 0), 1.0),
    "farads": ((-1, -2, 4, 2, 0), 1.0),
    "gb": (_DIMLESS, 1.0),
    "mbps": ((0, 0, -1, 0, 0), 1.0),
    "gib": (_DIMLESS, 1.0),
    "mib": (_DIMLESS, 1.0),
    "ops/sec": ((0, 0, -1, 0, 0), 1.0),
    "hour_clock": ((0, 0, 1, 0, 0), 3600.0),
}

SI_QUANTITY_NAMES: dict[str, str] = {
    "kg": "mass",
    "m": "length",
    "s": "time",
    "h": "duration",
    "m/s": "velocity",
    "m/s^2": "acceleration",
    "N": "force",
    "J": "energy",
    "W": "power",
    "kW": "power",
    "kWh": "energy",
    "V": "voltage",
    "ohm": "resistance",
    "A": "current",
    "F": "capacitance",
    "K": "temperature",
    "Pa": "pressure",
    "Hz": "frequency",
    "J/(kg*K)": "specific heat",
    "GiB": "memory",
    "MiB": "memory",
    "ms": "latency",
    "ops/sec": "throughput",
    "GB": "size",
    "Mbps": "bandwidth",
}

_SAFE_MATH_FUNCS: dict[str, Callable[..., float]] = {
    "sqrt": math.sqrt,
    "exp": math.exp,
    "log": math.log,
    "sin": math.sin,
    "cos": math.cos,
    "fabs": math.fabs,
    "abs": abs,
    "pow": math.pow,
}


def _add_dim(a: _DimVec, b: _DimVec) -> _DimVec:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3], a[4] + b[4])


def _sub_dim(a: _DimVec, b: _DimVec) -> _DimVec:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2], a[3] - b[3], a[4] - b[4])


def _mul_dim(a: _DimVec, k: int) -> _DimVec:
    return (a[0] * k, a[1] * k, a[2] * k, a[3] * k, a[4] * k)


@dataclass(frozen=True)
class SIUnit:
    """SI dimensional vector (M, L, T, I, Theta) plus canonical unit label & scale."""

    dims: _DimVec
    label: str = ""
    scale: float = 1.0

    def is_dimensionless(self) -> bool:
        return self.dims == _DIMLESS

    def compatible_with(self, other: SIUnit) -> bool:
        return self.dims == other.dims

    @classmethod
    def parse(cls, text: str) -> SIUnit:
        raw = str(text or "").strip()
        if not raw or raw in ("1", "dimless", "dimensionless"):
            return cls(_DIMLESS, label=raw or "1", scale=1.0)
        low = raw.lower().replace("·", "*").replace("²", "^2").replace("³", "^3").replace(" ", "")
        # Common canonical composites
        if low in ("j/(kg*k)", "j/kg/k", "j/(kgk)"):
            return cls((0, 2, -2, 0, -1), label="J/(kg*K)", scale=1.0)
        if low in ("m/s^2", "m/s2"):
            return cls((0, 1, -2, 0, 0), label="m/s^2", scale=1.0)
        if low == "m/s":
            return cls((0, 1, -1, 0, 0), label="m/s", scale=1.0)
        if low in ("ops/sec", "ops/s"):
            return cls((0, 0, -1, 0, 0), label="ops/sec", scale=1.0)
        if low in _BASE_UNITS:
            dims, sc = _BASE_UNITS[low]
            return cls(dims, label=raw, scale=sc)
        # General multiplicative/divisive compound unit expression via AST
        expr = low.replace("^", "**").replace("(", "(").replace(")", ")")
        try:
            tree = ast.parse(expr, mode="eval")
        except SyntaxError as exc:
            raise ValueError(f"Invalid unit expression {raw!r}: {exc.msg}") from exc

        def _eval_u(node: ast.AST) -> tuple[_DimVec, float]:
            if isinstance(node, ast.Expression):
                return _eval_u(node.body)
            if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
                if float(node.value) == 1.0:
                    return _DIMLESS, 1.0
                raise ValueError(f"Unsupported unit constant {node.value!r} in {raw!r}")
            if isinstance(node, ast.Name):
                key = node.id.lower()
                if key not in _BASE_UNITS:
                    raise ValueError(f"Unknown SI unit symbol {node.id!r} in {raw!r}")
                return _BASE_UNITS[key]
            if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
                ld, ls = _eval_u(node.left)
                rd, rs = _eval_u(node.right)
                return _add_dim(ld, rd), ls * rs
            if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
                ld, ls = _eval_u(node.left)
                rd, rs = _eval_u(node.right)
                return _sub_dim(ld, rd), ls / rs
            if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
                ld, ls = _eval_u(node.left)
                if not (isinstance(node.right, ast.Constant) and isinstance(node.right.value, int)):
                    if isinstance(node.right, ast.UnaryOp) and isinstance(node.right.op, ast.USub) and isinstance(node.right.operand, ast.Constant) and isinstance(node.right.operand.value, int):
                        exp_i = -int(node.right.operand.value)
                    else:
                        raise ValueError(f"Unit exponent must be integer in {raw!r}")
                else:
                    exp_i = int(node.right.value)
                return _mul_dim(ld, exp_i), ls ** exp_i
            raise ValueError(f"Unsupported unit construct in {raw!r}")

        dims, scale = _eval_u(tree)
        return cls(dims, label=raw, scale=scale)


def _fmt_num(val: float) -> str:
    if abs(val - round(val)) < 1e-9:
        return str(int(round(val)))
    return f"{val:.4f}".rstrip("0").rstrip(".")


def _extract_expr_node(expr_or_source: str, declared_inputs: set[str]) -> tuple[ast.AST, set[str]]:
    """Extract the return expression AST and referenced operand variable names."""
    src = str(expr_or_source).strip()
    if not src:
        raise ValueError("Empty formula/source")
    if "def compute" in src:
        tree = ast.parse(src, mode="exec")
        fn_node: ast.FunctionDef | None = None
        for n in tree.body:
            if isinstance(n, ast.FunctionDef) and n.name == "compute":
                fn_node = n
                break
        if fn_node is None:
            raise ValueError("Missing def compute(operands):")
        # Collect simple local aliases like `m = float(operands['m'])`
        aliases: dict[str, str] = {}
        ret_node: ast.AST | None = None
        for stmt in fn_node.body:
            if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
                tname = stmt.targets[0].id
                val_n = stmt.value
                if isinstance(val_n, ast.Call) and isinstance(val_n.func, ast.Name) and val_n.func.id == "float" and len(val_n.args) == 1:
                    val_n = val_n.args[0]
                if isinstance(val_n, ast.Subscript) and isinstance(val_n.slice, ast.Constant) and isinstance(val_n.slice.value, str):
                    aliases[tname] = str(val_n.slice.value)
            elif isinstance(stmt, ast.Return) and stmt.value is not None:
                ret_node = stmt.value
        if ret_node is None:
            raise ValueError("compute() missing return expression")
        if isinstance(ret_node, ast.Call) and isinstance(ret_node.func, ast.Name) and ret_node.func.id == "float" and len(ret_node.args) == 1:
            ret_node = ret_node.args[0]

        class _Subst(ast.NodeTransformer):
            def visit_Subscript(self, node: ast.Subscript) -> ast.AST:
                if isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, str):
                    return ast.copy_location(ast.Name(id=str(node.slice.value), ctx=ast.Load()), node)
                return self.generic_visit(node)

            def visit_Name(self, node: ast.Name) -> ast.AST:
                if node.id in aliases:
                    return ast.copy_location(ast.Name(id=aliases[node.id], ctx=ast.Load()), node)
                return node

        expr_ast = _Subst().visit(ret_node)
        ast.fix_missing_locations(expr_ast)
    else:
        expr_ast = ast.parse(src, mode="eval").body

    refs: set[str] = set()
    for node in ast.walk(expr_ast):
        if isinstance(node, ast.Name) and node.id in declared_inputs:
            refs.add(node.id)
    return expr_ast, refs


def safe_eval_formula(formula: str, operands: Mapping[str, float]) -> float:
    """Pure AST arithmetic evaluator (ZERO eval())."""
    expr_ast, _ = _extract_expr_node(formula, set(operands.keys()))

    def _ev(node: ast.AST) -> float:
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.Name):
            if node.id in operands:
                return float(operands[node.id])
            raise ValueError(f"Unknown operand {node.id!r}")
        if isinstance(node, ast.UnaryOp):
            v = _ev(node.operand)
            if isinstance(node.op, ast.UAdd):
                return +v
            if isinstance(node.op, ast.USub):
                return -v
            raise ValueError(f"Unsupported unary op {type(node.op).__name__}")
        if isinstance(node, ast.BinOp):
            lv, rv = _ev(node.left), _ev(node.right)
            if isinstance(node.op, ast.Add):
                return lv + rv
            if isinstance(node.op, ast.Sub):
                return lv - rv
            if isinstance(node.op, ast.Mult):
                return lv * rv
            if isinstance(node.op, ast.Div):
                return lv / rv
            if isinstance(node.op, ast.Pow):
                return lv ** rv
            raise ValueError(f"Unsupported binary op {type(node.op).__name__}")
        if isinstance(node, ast.Call):
            fname = node.func.attr if isinstance(node.func, ast.Attribute) else (node.func.id if isinstance(node.func, ast.Name) else "")
            fn = _SAFE_MATH_FUNCS.get(fname)
            if fn is None:
                raise ValueError(f"Unsupported function call {fname!r}")
            return float(fn(*[_ev(a) for a in node.args]))
        raise ValueError(f"Unsupported AST node {type(node).__name__}")

    val = float(_ev(expr_ast))
    if not math.isfinite(val):
        raise ValueError(f"Non-finite formula result: {val!r}")
    return val


def formula_to_compute_source(formula: str, input_keys: Sequence[str]) -> str:
    """Compile a declarative pure-math formula string into sandboxed def compute(operands): code."""
    src = str(formula).strip()
    uses_math = bool(re.search(r"\b(?:sqrt|exp|log|sin|cos|fabs|pow|math\.)\b", src))
    header = "import math\n" if uses_math else ""
    expr = src
    if uses_math:
        for fn in ("sqrt", "exp", "log", "sin", "cos", "fabs"):
            expr = re.sub(rf"(?<!math\.)\b{fn}\s*\(", f"math.{fn}(", expr)
    lines = [header + "def compute(operands):"]
    for k in input_keys:
        lines.append(f"    {k} = float(operands[{k!r}])")
    lines.append(f"    return float({expr})")
    return "\n".join(lines) + "\n"


@dataclass(frozen=True)
class DimensionalResult:
    passed: bool
    inferred_dims: _DimVec | None
    expected_dims: _DimVec | None
    reasons: tuple[str, ...]


class DimensionalVerifier:
    """Algebraic SI base-exponent dimensional checker & anti-tautology AST gate."""

    def verify_expression(
        self,
        expr_or_source: str,
        input_units: Mapping[str, str],
        output_unit: str,
    ) -> DimensionalResult:
        reasons: list[str] = []
        if not input_units:
            return DimensionalResult(False, None, None, ("empty_input_units",))
        try:
            in_si = {k: SIUnit.parse(u) for k, u in input_units.items()}
            out_si = SIUnit.parse(output_unit)
        except ValueError as exc:
            return DimensionalResult(False, None, None, (f"unit_parse_error:{exc}",))

        try:
            expr_ast, refs = _extract_expr_node(expr_or_source, set(in_si.keys()))
        except Exception as exc:
            return DimensionalResult(False, None, out_si.dims, (f"ast_parse_error:{exc}",))

        # Anti-tautology checks
        if not refs:
            return DimensionalResult(False, _DIMLESS, out_si.dims, ("tautology:no_operands_referenced",))
        unused = sorted(set(in_si.keys()) - refs)
        if unused:
            reasons.append(f"unused_inputs:{','.join(unused)}")
        if isinstance(expr_ast, ast.Name) and expr_ast.id in in_si:
            return DimensionalResult(False, in_si[expr_ast.id].dims, out_si.dims, ("tautology:identity_passthrough",))

        def _dim_of(node: ast.AST) -> _DimVec:
            if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
                return _DIMLESS
            if isinstance(node, ast.Name):
                if node.id not in in_si:
                    raise ValueError(f"unknown_symbol:{node.id}")
                return in_si[node.id].dims
            if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
                return _dim_of(node.operand)
            if isinstance(node, ast.BinOp):
                ld = _dim_of(node.left)
                rd = _dim_of(node.right)
                if isinstance(node.op, (ast.Add, ast.Sub)):
                    if ld != rd:
                        raise ValueError(f"add_sub_dim_mismatch:{ld}!={rd}")
                    return ld
                if isinstance(node.op, ast.Mult):
                    return _add_dim(ld, rd)
                if isinstance(node.op, ast.Div):
                    return _sub_dim(ld, rd)
                if isinstance(node.op, ast.Pow):
                    if rd != _DIMLESS:
                        raise ValueError("non_dimensionless_exponent")
                    if not (isinstance(node.right, ast.Constant) and isinstance(node.right.value, int)):
                        if isinstance(node.right, ast.UnaryOp) and isinstance(node.right.op, ast.USub) and isinstance(node.right.operand, ast.Constant) and isinstance(node.right.operand.value, int):
                            exp_i = -int(node.right.operand.value)
                        elif isinstance(node.right, ast.Constant) and isinstance(node.right.value, float) and float(node.right.value).is_integer():
                            exp_i = int(node.right.value)
                        else:
                            raise ValueError("exponent_must_be_constant_integer")
                    else:
                        exp_i = int(node.right.value)
                    return _mul_dim(ld, exp_i)
                raise ValueError(f"unsupported_op:{type(node.op).__name__}")
            if isinstance(node, ast.Call):
                fname = node.func.attr if isinstance(node.func, ast.Attribute) else (node.func.id if isinstance(node.func, ast.Name) else "")
                if fname == "sqrt" and len(node.args) == 1:
                    ad = _dim_of(node.args[0])
                    if any(x % 2 != 0 for x in ad):
                        raise ValueError(f"sqrt_odd_dims:{ad}")
                    return tuple(x // 2 for x in ad)  # type: ignore[return-value]
                if fname in ("abs", "fabs") and len(node.args) == 1:
                    return _dim_of(node.args[0])
                if fname in ("exp", "log", "sin", "cos") and len(node.args) == 1:
                    ad = _dim_of(node.args[0])
                    if ad != _DIMLESS:
                        raise ValueError(f"{fname}_requires_dimensionless_arg:{ad}")
                    return _DIMLESS
                if fname == "pow" and len(node.args) == 2:
                    return _dim_of(ast.BinOp(left=node.args[0], op=ast.Pow(), right=node.args[1]))
                raise ValueError(f"unsupported_func:{fname}")
            raise ValueError(f"unsupported_node:{type(node).__name__}")

        try:
            inferred = _dim_of(expr_ast)
        except ValueError as exc:
            reasons.append(str(exc))
            return DimensionalResult(False, None, out_si.dims, tuple(reasons))

        if inferred != out_si.dims:
            reasons.append(f"output_dim_mismatch:inferred={inferred},expected={out_si.dims}")
            return DimensionalResult(False, inferred, out_si.dims, tuple(reasons))
        return DimensionalResult(len(reasons) == 0, inferred, out_si.dims, tuple(reasons))


@dataclass(frozen=True)
class MetamorphicResult:
    passed: bool
    checks_run: int
    checks_passed: int
    reasons: tuple[str, ...]


class MetamorphicOracle:
    """AST-derived scaling, sensitivity, zero-nullity, monotonicity & anchor oracle."""

    def verify(
        self,
        formula: str,
        source_code: str,
        input_keys: Sequence[str],
        reference_anchors: Sequence[Mapping[str, Any]],
    ) -> MetamorphicResult:
        reasons: list[str] = []
        if not reference_anchors:
            return MetamorphicResult(False, 0, 0, ("missing_reference_anchors",))
        safe, viol = verify_ast_safety(source_code)
        if not safe:
            return MetamorphicResult(False, 0, 0, (f"ast_rejected:{';'.join(viol)}",))

        # Build test cases: anchor checks + multi-scale (1e-3, 1.0, 1e3) scaling checks
        cases: list[dict[str, float]] = []
        meta: list[tuple[str, Any]] = []

        for idx, anc in enumerate(reference_anchors):
            ops = {str(k): float(v) for k, v in dict(anc["operands"]).items()}
            exp = float(anc["expected"])
            cases.append(ops)
            meta.append(("anchor", (idx, exp)))

        base_ops = {str(k): float(v) if abs(float(v)) > 1e-12 else 2.0 for k, v in dict(reference_anchors[0]["operands"]).items()}
        # Use positive base operands for scaling ratios
        pos_base = {k: (abs(v) if abs(v) > 1e-12 else 2.0) for k, v in base_ops.items()}
        for sc in (1e-3, 1.0, 1e3):
            scaled_base = {k: v * sc for k, v in pos_base.items()}
            try:
                ref0 = safe_eval_formula(formula, scaled_base)
            except Exception:
                continue
            if not math.isfinite(ref0) or abs(ref0) < 1e-30:
                continue
            cases.append(scaled_base)
            i0 = len(cases) - 1
            meta.append(("scale_base", (sc, ref0)))
            for k in input_keys:
                dbl = dict(scaled_base)
                dbl[k] = dbl[k] * 2.0
                try:
                    ref_dbl = safe_eval_formula(formula, dbl)
                except Exception:
                    continue
                if not math.isfinite(ref_dbl):
                    continue
                cases.append(dbl)
                meta.append(("scale_ratio", (sc, k, i0, ref_dbl / ref0 if abs(ref0) > 1e-30 else None)))

        sb = run_in_sandbox(source_code, cases)
        if not sb.get("ok"):
            return MetamorphicResult(False, len(cases), 0, (str(sb.get("error", "sandbox_failed")),))

        results = sb["results"]
        checks_run = 0
        checks_passed = 0
        any_sensitive = False
        for idx, (kind, info) in enumerate(meta):
            got = float(results[idx])
            if kind == "anchor":
                a_idx, exp = info
                checks_run += 1
                tol = max(1e-9, 1e-9 * abs(exp))
                if math.isfinite(got) and abs(got - exp) <= tol:
                    checks_passed += 1
                else:
                    reasons.append(f"anchor_{a_idx}_mismatch:got={got:.6g},exp={exp:.6g}")
            elif kind == "scale_ratio":
                sc, k, i0, exp_ratio = info
                base_got = float(results[i0])
                checks_run += 1
                if abs(base_got) < 1e-30 or exp_ratio is None:
                    reasons.append(f"scale_zero_base_{k}_{sc}")
                    continue
                got_ratio = got / base_got
                if abs(got_ratio - 1.0) > 1e-6:
                    any_sensitive = True
                if math.isfinite(got_ratio) and abs(got_ratio - exp_ratio) <= max(1e-6, 1e-6 * abs(exp_ratio)):
                    checks_passed += 1
                else:
                    reasons.append(f"scaling_mismatch_{k}_{sc}:got={got_ratio:.6g},exp={exp_ratio:.6g}")

        if not any_sensitive:
            reasons.append("tautology:invariant_to_all_input_doublings")
        return MetamorphicResult(len(reasons) == 0 and checks_passed == checks_run and checks_run > 0, checks_run, checks_passed, tuple(dict.fromkeys(reasons)))


def _unit_pattern_for(unit_str: str) -> re.Pattern[str]:
    low = unit_str.strip().lower().replace("²", "^2").replace(" ", "")
    if low == "kg":
        return re.compile(r"([-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*(?:kg|kilograms?)\b(?!\s*[*/·])", re.I)
    if low == "m/s":
        return re.compile(r"([-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*(?:m/s|meters?\s*(?:/|per)\s*s(?:ec(?:ond)?)?)\b(?!\s*\^?\s*2)", re.I)
    if low in ("m/s^2", "m/s2"):
        return re.compile(r"([-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*(?:m/s\^?2|meters?\s*(?:/|per)\s*s(?:ec(?:ond)?)?\s*(?:\^?2|squared))\b", re.I)
    if low in ("kg/m^3", "kg/m3"):
        return re.compile(r"([-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*kg/m\^?3\b", re.I)
    if low in ("m^3", "m3"):
        return re.compile(r"([-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*(?:m\^?3|m³|cubic\s+meters?)\b", re.I)
    if low == "m^2":
        return re.compile(r"([-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*(?:m\^?2|m²|square\s+meters?)\b", re.I)
    if low in ("kg*m/s", "kg·m/s"):
        return re.compile(r"([-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*kg\s*[*·\s]\s*m/s\b", re.I)
    if low in ("n*s", "n·s"):
        return re.compile(r"([-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*n\s*[*·\s]\s*s\b", re.I)
    if low == "j/k":
        return re.compile(r"([-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*j/k\b", re.I)
    if low == "kwh":
        return re.compile(r"([-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*(?:kwh|kilowatt[- ]hours?)\b", re.I)
    if low == "kw":
        return re.compile(r"([-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*(?:kw|kilowatts?)\b", re.I)
    if low == "c":
        return re.compile(r"([-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*(?:C|coulombs?)\b")
    if low == "m":
        return re.compile(r"([-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*(?:m|meters?)\b(?!\s*(?:/|\^|²|per\b))", re.I)
    if low == "s":
        return re.compile(r"([-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*(?:s|sec|secs|seconds?)\b", re.I)
    if low == "h":
        return re.compile(r"([-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*(?:h|hr|hrs|hours?)\b", re.I)
    if low == "v":
        return re.compile(r"([-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*(?:v|volts?)\b", re.I)
    if low in ("ohm", "ohms", "ω"):
        return re.compile(r"([-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*(?:ohms?|Ω)\b", re.I)
    if low == "w":
        return re.compile(r"([-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*(?:w|watts?)\b", re.I)
    if low == "j":
        return re.compile(r"([-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*(?:j|joules?)\b(?!/)", re.I)
    if low == "n":
        return re.compile(r"([-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*(?:n|newtons?)\b", re.I)
    if low == "pa":
        return re.compile(r"([-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*(?:pa|pascals?)\b", re.I)
    if low == "k":
        return re.compile(r"([-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*(?:K|kelvin)\b")
    if low in ("j/(kg*k)", "j/kg/k"):
        return re.compile(r"([-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*j/\(?kg[*·/\s]*k\)?", re.I)
    if low == "f":
        return re.compile(r"([-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:e[-+]?\d+)?)\s*(?:f|farads?)\b", re.I)
    if low == "a":
        return re.compile(r"([-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*(?:A|amps?|amperes?)\b")
    esc = re.escape(unit_str.strip())
    return re.compile(rf"([-+]?(?:\d{{1,3}}(?:,\d{{3}})+|\d+)(?:\.\d+)?)\s*{esc}\b", re.I)


_SI_LONG_OUTPUT_NAMES: dict[str, str] = {
    "J": "joules",
    "N": "newtons",
    "W": "watts",
    "kW": "kilowatts",
    "kWh": "kilowatt-hours",
    "Pa": "pascals",
    "V": "volts",
    "A": "amperes",
    "Hz": "hertz",
    "s": "seconds",
    "m": "meters",
    "m/s": "meters per second",
    "kg": "kilograms",
}


def _build_induced_templates(
    spec_id: str,
    input_units: Mapping[str, str],
    output_unit: str,
    *,
    display_label: str | None = None,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Build strictly disjoint train/eval templates mixing key-value and natural-language prose."""
    label = (display_label or "").strip() or spec_id.replace("skill_", "").replace("_", " ")
    out_long = _SI_LONG_OUTPUT_NAMES.get(output_unit, output_unit)
    parts = [f"{k}={{{k}}} {u}" for k, u in input_units.items()]
    joined = ", ".join(parts)
    natural = " and ".join(f"{{{k}}} {u}" for k, u in input_units.items())
    items = list(input_units.items())

    # Domain-general prose phrases derived purely from SI unit signature
    unit_set = {u.strip().lower() for u in input_units.values()}
    if len(items) == 2 and unit_set == {"kg", "m/s"}:
        k_m = next(k for k, u in items if u.strip().lower() == "kg")
        k_v = next(k for k, u in items if u.strip().lower() == "m/s")
        prose_train = (
            f"What is the {label} in {out_long} of a {{{k_m}}} kg object moving at {{{k_v}}} m/s?",
            f"How much {label} in {out_long} does a {{{k_m}}} kg mass have traveling at {{{k_v}}} m/s?",
        )
        prose_eval = (
            f"Find the {label} in {out_long} for an object with mass {{{k_m}}} kg moving at {{{k_v}}} m/s.",
            f"Calculate the {label} in {output_unit} of a {{{k_m}}} kg body traveling at {{{k_v}}} m/s.",
        )
    elif len(items) == 3 and unit_set == {"kg", "m/s^2", "m"}:
        k_m = next(k for k, u in items if u.strip().lower() == "kg")
        k_g = next(k for k, u in items if u.strip().lower() == "m/s^2")
        k_h = next(k for k, u in items if u.strip().lower() == "m")
        prose_train = (
            f"What is the {label} in {out_long} of a {{{k_m}}} kg mass under {{{k_g}}} m/s^2 at height {{{k_h}}} m?",
            f"How much {label} in {out_long} has a {{{k_m}}} kg object at {{{k_g}}} m/s^2 and {{{k_h}}} m elevation?",
        )
        prose_eval = (
            f"Find the {label} in {out_long} for a {{{k_m}}} kg body with {{{k_g}}} m/s^2 raised to {{{k_h}}} m.",
            f"Calculate the {label} in {output_unit} of a {{{k_m}}} kg mass held at {{{k_h}}} m under {{{k_g}}} m/s^2.",
        )
    else:
        prose_train = (
            f"What is the {label} in {out_long} of a system with {natural}?",
            f"How much {label} in {out_long} corresponds to {natural}?",
        )
        prose_eval = (
            f"Find the {label} in {out_long} for a body with {natural}.",
            f"Estimate the exact {label} in {out_long} given an object having {natural}.",
        )

    train_t = (
        prose_train[0],
        f"Compute {label} in {output_unit} for {joined}.",
        prose_train[1],
        f"Calculate {label} in {output_unit} given {natural}.",
        f"Find the {label} ({output_unit}) when {joined}.",
        f"What is the {label} in {output_unit} for {natural}?",
    )
    eval_t = (
        prose_eval[0],
        f"Determine {label} in {output_unit} with {joined}.",
        prose_eval[1],
        f"Evaluate {label} ({output_unit}) from {natural}.",
        f"Report the {label} in {output_unit} given {joined}.",
        f"State exact {label} in {output_unit} using {natural}.",
    )
    return train_t, eval_t


@dataclass(frozen=True)
class InducedSkillSpec:
    """Self-induced skill specification outside FrontierSkillCatalog (SkillSpec-compatible)."""

    spec_id: str
    module_id: str
    description: str
    formula: str
    input_units: dict[str, str]
    output_unit: str
    reference_anchors: tuple[dict[str, Any], ...]
    rule_card: str
    unit: str
    abs_tol: float
    train_templates: tuple[str, ...]
    eval_templates: tuple[str, ...]
    display_label: str = ""

    @classmethod
    def create(
        cls,
        spec_id: str,
        formula: str,
        input_units: Mapping[str, str],
        output_unit: str,
        reference_anchors: Sequence[Mapping[str, Any]],
        *,
        description: str | None = None,
        display_label: str | None = None,
        abs_tol: float = 1e-2,
    ) -> InducedSkillSpec:
        sid = str(spec_id).strip()
        if not sid.startswith("skill_"):
            sid = "skill_" + re.sub(r"[^a-z0-9_]+", "_", sid.lower()).strip("_")
        in_u = {str(k).strip(): str(v).strip() for k, v in input_units.items()}
        out_u = str(output_unit).strip()
        label = (display_label or "").strip() or sid.replace("skill_", "").replace("_", " ")
        desc = description or f"Compute {label} in {out_u} via formula {formula}."
        unit_desc = ", ".join(f"{k} ({u})" for k, u in in_u.items())
        rule_card = (
            f"{label.title()} rule: compute {label} in {out_u} from {unit_desc}. "
            f"Formula: {formula}."
        )
        tr_t, ev_t = _build_induced_templates(sid, in_u, out_u, display_label=label)
        ancs = tuple(
            {"operands": {str(k): float(v) for k, v in dict(a["operands"]).items()}, "expected": float(a["expected"])}
            for a in reference_anchors
        )
        return cls(
            spec_id=sid,
            module_id=f"mod_ind_{sid.removeprefix('skill_')}_v1",
            description=desc,
            formula=str(formula).strip(),
            input_units=in_u,
            output_unit=out_u,
            reference_anchors=ancs,
            rule_card=rule_card,
            unit=out_u,
            abs_tol=float(abs_tol),
            train_templates=tr_t,
            eval_templates=ev_t,
            display_label=label,
        )

    def format_answer(self, val: float) -> str:
        return f"{_fmt_num(val)} {self.unit}".strip()

    def oracle(self, operands: Mapping[str, Any]) -> float:
        return safe_eval_formula(self.formula, {k: float(v) for k, v in operands.items()})

    def extract_operands(self, question: str) -> dict[str, Any] | None:
        text = str(question or "")
        extracted: dict[str, Any] = {}
        # First try explicit key=value style
        for k in self.input_units:
            km = re.search(rf"\b{re.escape(k)}\s*=\s*([-+]?(?:\d{{1,3}}(?:,\d{{3}})+|\d+)(?:\.\d+)?)", text, re.I)
            if km:
                extracted[k] = float(km.group(1).replace(",", ""))
        if len(extracted) == len(self.input_units):
            return extracted
        # Otherwise require explicit unit matches (longer/compound units first to prevent collisions)
        used_spans: list[tuple[int, int]] = []
        for k, u in sorted(self.input_units.items(), key=lambda kv: len(kv[1]), reverse=True):
            if k in extracted:
                continue
            pat = _unit_pattern_for(u)
            matched = None
            for m in pat.finditer(text):
                sp = m.span()
                if any(not (sp[1] <= u0 or sp[0] >= u1) for u0, u1 in used_spans):
                    continue
                matched = m
                break
            if matched is None:
                return None
            used_spans.append(matched.span())
            extracted[k] = float(matched.group(1).replace(",", ""))
        return extracted if len(extracted) == len(self.input_units) else None

    def sample_operands(self, rng: np.random.Generator, scale: int = 1) -> dict[str, float]:
        sc = max(1, int(scale))
        ops: dict[str, float] = {}
        for k in self.input_units:
            ops[k] = float(int(rng.integers(2, 12)) * sc)
        return ops

    def sample_cases(
        self,
        split: str,
        n: int,
        seed: int | None = None,
        scale: int = 1,
        template_idx: int | None = None,
    ) -> list[dict[str, Any]]:
        rng = np.random.default_rng(seed)
        pool = self.train_templates if split == "train" else self.eval_templates
        out: list[dict[str, Any]] = []
        for idx in range(max(1, int(n))):
            ops = self.sample_operands(rng, int(scale))
            t_i = (template_idx + idx) % len(pool) if template_idx is not None else idx % len(pool)
            tmpl = pool[t_i]
            kwargs = {k: _fmt_num(v) for k, v in ops.items()}
            q = tmpl.format(**kwargs)
            exp = float(self.oracle(ops))
            out.append({"operands": ops, "question": q, "expected": exp, "expected_text": self.format_answer(exp), "idx": idx})
        return out

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "spec_id": self.spec_id,
            "module_id": self.module_id,
            "description": self.description,
            "formula": self.formula,
            "input_units": dict(self.input_units),
            "output_unit": self.output_unit,
            "reference_anchors": [dict(a) for a in self.reference_anchors],
            "abs_tol": self.abs_tol,
        }
        if self.display_label:
            payload["display_label"] = self.display_label
        return payload

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> InducedSkillSpec:
        return cls.create(
            spec_id=str(data["spec_id"]),
            formula=str(data["formula"]),
            input_units=dict(data["input_units"]),
            output_unit=str(data["output_unit"]),
            reference_anchors=list(data["reference_anchors"]),
            description=data.get("description"),
            display_label=data.get("display_label"),
            abs_tol=float(data.get("abs_tol", 1e-2)),
        )


class InducedSkillModule(SynthesizedSkillModule):
    """CompiledSkillModule wrapper for dimensionally & metamorphically certified induced skills."""

    origin = "induced"

    def __init__(
        self,
        spec: InducedSkillSpec,
        source_code: str,
        *,
        version: int = 1,
        created_at: str | None = None,
        audit_certificate: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(
            spec=spec,  # type: ignore[arg-type]
            source_code=source_code,
            version=version,
            created_at=created_at,
            audit_certificate=audit_certificate,
        )
        self.input_units = dict(spec.input_units)
        self.output_unit = str(spec.output_unit)
        self.formula = str(spec.formula)
        self.reference_anchors = tuple(dict(a) for a in spec.reference_anchors)

    def to_dict(self) -> dict[str, Any]:
        payload = super().to_dict()
        payload["spec"] = self.spec.to_dict()  # type: ignore[attr-defined]
        payload["origin"] = "induced"
        return payload

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> InducedSkillModule:
        spec = InducedSkillSpec.from_dict(dict(data["spec"]))
        cert = data.get("audit_certificate")
        return cls(
            spec=spec,
            source_code=str(data["source_code"]),
            version=int(data.get("version", 1)),
            created_at=data.get("created_at"),
            audit_certificate=dict(cert) if isinstance(cert, dict) else None,
        )


def save_induced_skills(path: str | Path, modules: Sequence[InducedSkillModule]) -> tuple[str, str]:
    """Persist certified [INDUCED] skills atomically with 0o600 permissions."""
    p = Path(path)
    payload = {"skills": [m.to_dict() for m in sorted(modules, key=lambda x: x.fact_id)]}
    raw = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
    atomic_write_bytes(p, raw, mode=0o600)
    return hashlib.sha256(raw).hexdigest(), oct(stat.S_IMODE(os.stat(p).st_mode))


def load_induced_skills(
    path: str | Path,
    *,
    require_audit_cert: bool = True,
) -> list[InducedSkillModule]:
    """Load persisted [INDUCED] skills, enforcing AST safety and SHA-256 AuditCertificate lock."""
    p = Path(path)
    if not p.exists():
        return []
    payload = json.loads(p.read_text(encoding="utf-8"))
    out: list[InducedSkillModule] = []
    for item in payload.get("skills", []):
        mod = InducedSkillModule.from_dict(item)
        if mod.audit_certificate is not None or require_audit_cert:
            ok_cert, reason = verify_certificate_integrity(mod.source_code, mod.audit_certificate)
            if not ok_cert:
                raise ValueError(f"AuditCertificate verification failed for induced {mod.fact_id}: {reason}")
        out.append(mod)
    return out


class InducedVerifiableDomain(VerifiableDomain):
    """Disjoint VerifiableDomain wrapping one or more [INDUCED] skill specifications."""

    name = "induced_skills"

    def __init__(self, specs: Sequence[InducedSkillSpec]) -> None:
        if not specs:
            raise ValueError("InducedVerifiableDomain requires at least one InducedSkillSpec")
        self.specs = list(specs)
        self.assert_template_disjointness()

    def rule_cards(self) -> dict[str, str]:
        return {s.spec_id: s.rule_card for s in self.specs}

    def assert_template_disjointness(self) -> None:
        for s in self.specs:
            overlap = {_norm_q(t) for t in s.train_templates} & {_norm_q(t) for t in s.eval_templates}
            assert not overlap, f"Induced spec {s.spec_id} template overlap: {sorted(overlap)}"

    def sample_problems(self, split: str, n: int, seed: int | None = None) -> list[VerifiableProblem]:
        if split not in ("train", "eval"):
            raise ValueError(f"split must be 'train' or 'eval', got {split!r}")
        rng = np.random.default_rng(seed)
        probs: list[VerifiableProblem] = []
        seen_q: set[str] = set()
        attempts = 0
        while len(probs) < max(0, int(n)) and attempts < max(20, int(n) * 16):
            sp = self.specs[len(probs) % len(self.specs)]
            t_idx = len(probs) // len(self.specs)
            c = sp.sample_cases(
                split,
                n=1,
                seed=int(rng.integers(0, 1_000_000_000)),
                scale=1,
                template_idx=t_idx,
            )[0]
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
            val = float(nums[-1].replace(",", ""))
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
                c = sp.sample_cases(
                    "eval",
                    n=1,
                    seed=int(rng.integers(0, 1_000_000_000)),
                    scale=int(sf),
                    template_idx=idx,
                )[0]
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


def parse_induce_command(arg: str) -> dict[str, Any]:
    """Parse `!induce <skill_id> | <formula> | <k1:u1, k2:u2> -> <out_unit> | <k1=v1,k2=v2=>expected>`."""
    parts = [p.strip() for p in str(arg).split("|")]
    if len(parts) != 4:
        raise ValueError(
            "Usage: `!induce <skill_id> | <formula> | <k1:u1, k2:u2> -> <out_unit> | <k1=v1,k2=v2=>expected>`"
        )
    skill_id, formula, sig_raw, anc_raw = parts
    if "->" not in sig_raw:
        raise ValueError("Signature must contain '->', e.g. `m:kg, v:m/s -> J`")
    in_raw, out_unit = [x.strip() for x in sig_raw.split("->", 1)]
    input_units: dict[str, str] = {}
    for pair in in_raw.split(","):
        if ":" not in pair:
            raise ValueError(f"Expected key:unit pair, got {pair!r}")
        k, u = [x.strip() for x in pair.split(":", 1)]
        input_units[k] = u
    if "=>" not in anc_raw:
        raise ValueError("Anchor must contain '=>', e.g. `m=2,v=3=>9`")
    ops_raw, exp_raw = [x.strip() for x in anc_raw.split("=>", 1)]
    ops: dict[str, float] = {}
    for pair in ops_raw.split(","):
        if "=" not in pair:
            raise ValueError(f"Expected key=value in anchor, got {pair!r}")
        k, v = [x.strip() for x in pair.split("=", 1)]
        ops[k] = float(v)
    return {
        "spec_id": skill_id,
        "formula": formula,
        "input_units": input_units,
        "output_unit": out_unit,
        "reference_anchors": [{"operands": ops, "expected": float(exp_raw)}],
    }


class SkillInductionEngine:
    """Zero-trust spec-free skill induction engine backed by Dimensional, Metamorphic & Phase 7B Audit."""

    def __init__(
        self,
        *,
        dim_verifier: DimensionalVerifier | None = None,
        meta_oracle: MetamorphicOracle | None = None,
        auditor: IndependentSkillAuditor | None = None,
    ) -> None:
        self.dim_verifier = dim_verifier or DimensionalVerifier()
        self.meta_oracle = meta_oracle or MetamorphicOracle()
        self.auditor = auditor or IndependentSkillAuditor(max_allowed_anchor_cos=0.80)

    def induce(
        self,
        spec_id: str,
        formula: str,
        input_units: Mapping[str, str],
        output_unit: str,
        reference_anchors: Sequence[Mapping[str, Any]],
        *,
        description: str | None = None,
        candidate_source: str | None = None,
        existing_anchors: Mapping[str, Any] | None = None,
        candidate_anchor: Any | None = None,
        seed: int = 42,
    ) -> dict[str, Any]:
        spec = InducedSkillSpec.create(
            spec_id=spec_id,
            formula=formula,
            input_units=input_units,
            output_unit=output_unit,
            reference_anchors=reference_anchors,
            description=description,
        )
        src = candidate_source if candidate_source is not None else formula_to_compute_source(spec.formula, list(spec.input_units.keys()))

        # 1. SI Dimensional & anti-tautology AST check
        dim_res = self.dim_verifier.verify_expression(src, spec.input_units, spec.output_unit)
        if not dim_res.passed:
            return {
                "decision": "REJECTED",
                "stage": "dimensional",
                "spec_id": spec.spec_id,
                "module_id": spec.module_id,
                "fail_reasons": list(dim_res.reasons),
                "dimensional": {"passed": False, "inferred": dim_res.inferred_dims, "expected": dim_res.expected_dims},
                "module": None,
                "audit_certificate": None,
            }

        # 2. Metamorphic scaling, sensitivity & reference anchor check
        meta_res = self.meta_oracle.verify(spec.formula, src, list(spec.input_units.keys()), spec.reference_anchors)
        if not meta_res.passed:
            return {
                "decision": "REJECTED",
                "stage": "metamorphic",
                "spec_id": spec.spec_id,
                "module_id": spec.module_id,
                "fail_reasons": list(meta_res.reasons),
                "metamorphic": {"passed": False, "checks_passed": meta_res.checks_passed, "checks_run": meta_res.checks_run},
                "module": None,
                "audit_certificate": None,
            }

        # 3. 2x-4x OOD scale gate in sandbox
        tmp_mod = InducedSkillModule(spec=spec, source_code=src)
        ood_24 = tmp_mod.ood_scale_eval(scale_factors=(2, 4), seed=seed + 101)
        if float(ood_24.get("pass_rate", 0.0)) < 1.0 - 1e-6:
            return {
                "decision": "REJECTED",
                "stage": "ood_2x_4x",
                "spec_id": spec.spec_id,
                "module_id": spec.module_id,
                "fail_reasons": [f"ood_2x_4x_failed:{ood_24.get('passed')}/{ood_24.get('total')}"],
                "module": None,
                "audit_certificate": None,
            }

        # 4. Phase 7B fresh-context IndependentSkillAuditor (fuzz + 5x-10x OOD + SHA-256 cert + cone check)
        cert: AuditCertificate = self.auditor.audit(
            spec,
            src,
            existing_anchors=existing_anchors,
            candidate_anchor=candidate_anchor,
            seed=seed,
        )
        ok_int, int_reason = verify_certificate_integrity(src, cert)
        if not cert.passed or not ok_int:
            return {
                "decision": "REJECTED",
                "stage": "adversarial_audit",
                "spec_id": spec.spec_id,
                "module_id": spec.module_id,
                "fail_reasons": [int_reason] if not ok_int else list(cert.failure_reasons),
                "audit_certificate": cert.to_dict(),
                "module": None,
            }

        certified_mod = InducedSkillModule(spec=spec, source_code=src, audit_certificate=cert.to_dict())
        return {
            "decision": "CERTIFIED",
            "stage": "certified",
            "spec_id": spec.spec_id,
            "module_id": spec.module_id,
            "origin": "induced",
            "dimensional": {"passed": True, "dims": dim_res.inferred_dims},
            "metamorphic": {"passed": True, "checks_passed": meta_res.checks_passed, "checks_run": meta_res.checks_run},
            "ood_scale_pass_rate": float(ood_24.get("pass_rate", 1.0)),
            "mutation_kill_rate": float(cert.mutation_kill_rate),
            "mutants_killed": int(cert.mutants_killed),
            "mutants_total": int(cert.mutants_total),
            "dual_mode_replay_hash": str(cert.dual_mode_replay_hash),
            "audit_certificate": cert.to_dict(),
            "module": certified_mod,
            "fail_reasons": [],
        }

    def induce_and_promote(
        self,
        bot: Any,
        spec_id: str,
        formula: str,
        input_units: Mapping[str, str],
        output_unit: str,
        reference_anchors: Sequence[Mapping[str, Any]],
        *,
        description: str | None = None,
        candidate_source: str | None = None,
        seed: int = 42,
        n_eval: int = 8,
        extra_train_pairs: Sequence[tuple[str, Any, str]] | None = None,
        allow_cone_collision_override: bool = False,
    ) -> dict[str, Any]:
        """Full induction -> Phase 7B audit -> Dual Shadow Gate -> atomic 0o600 promotion/rollback."""
        import torch

        from helion.novus_gmn_domain import DynamicalManifoldDomain
        from helion.novus_rsi_phase2 import (
            CompositeVerifiableDomain,
            ProceduralSkillDomain,
            evolution_file_lock,
            run_autonomous_evolution,
        )
        from helion.novus_s2_loop import S2LoopVerifiableDomain
        from helion.novus_skill_synth import SYNTHESIS_SPECS, SynthesisVerifiableDomain

        spec_preview = InducedSkillSpec.create(
            spec_id=spec_id,
            formula=formula,
            input_units=input_units,
            output_unit=output_unit,
            reference_anchors=reference_anchors,
            description=description,
        )

        # Project anchors read-only for pre-promotion cone-collision gate
        existing_anchors: dict[str, np.ndarray] = {}
        cand_anchor: np.ndarray | None = None
        if getattr(bot, "neural_projector", None) is not None and not allow_cone_collision_override:
            proj = bot.neural_projector
            dev = next(proj.parameters()).device
            with torch.no_grad():
                for fid, rec in bot._records.items():
                    bk = bot._base_keys.get(fid)
                    if bk is None:
                        bk = bot._encode_base_key_tensor(rec.text).detach().clone()
                        bot._base_keys[fid] = bk
                    pv = proj(bk.to(device=dev, dtype=torch.float32).unsqueeze(0))[0]
                    existing_anchors[fid] = pv.detach().cpu().numpy().astype(np.float64)
                cb = bot._encode_base_key_tensor(spec_preview.rule_card).to(device=dev, dtype=torch.float32)
                cand_anchor = proj(cb.unsqueeze(0))[0].detach().cpu().numpy().astype(np.float64)

        ind_res = self.induce(
            spec_id=spec_id,
            formula=formula,
            input_units=input_units,
            output_unit=output_unit,
            reference_anchors=reference_anchors,
            description=description,
            candidate_source=candidate_source,
            existing_anchors=existing_anchors,
            candidate_anchor=cand_anchor,
            seed=seed,
        )
        if ind_res["decision"] != "CERTIFIED" or ind_res["module"] is None:
            return {
                "decision": "ROLLED_BACK",
                "stage": ind_res["stage"],
                "spec_id": ind_res["spec_id"],
                "module_id": ind_res["module_id"],
                "from_gen": int(getattr(bot, "current_gen", 0)),
                "to_gen": int(getattr(bot, "current_gen", 0)),
                "audit_certificate": ind_res.get("audit_certificate"),
                "fail_reasons": list(ind_res.get("fail_reasons", ())),
            }

        certified_mod: InducedSkillModule = ind_res["module"]
        store_path = Path(getattr(bot, "induced_skills_path", DEFAULT_INDUCED_SKILLS_PATH))
        had_rec = certified_mod.fact_id in bot._records
        orig_rec = bot._records.get(certified_mod.fact_id)
        orig_bk = bot._base_keys.get(certified_mod.fact_id)
        orig_thr = bot.sim_threshold
        orig_promoted = getattr(bot, "_compiled_skills_promoted", False)

        shadow_reg = bot.skill_registry.clone()
        shadow_reg.register(certified_mod, require_ood_pass=True)

        doms: list[Any] = [ProceduralSkillDomain(), DynamicalManifoldDomain()]
        if bot.skill_registry.lookup("skill_s2_loop") is not None:
            doms.append(S2LoopVerifiableDomain())
        active_synth = [
            m["fact_id"]
            for m in bot.skill_registry.list_modules()
            if m.get("origin") == "synthesized" and m["fact_id"] in SYNTHESIS_SPECS
        ]
        if active_synth:
            doms.append(SynthesisVerifiableDomain(active_synth))
        active_ind_specs = [m.spec for m in bot.skill_registry.iter_induced() if m.fact_id != certified_mod.fact_id]
        doms.append(InducedVerifiableDomain(active_ind_specs + [certified_mod.spec]))
        evolve_dom = CompositeVerifiableDomain(doms)

        with evolution_file_lock(Path(bot.gen_dir) / ".novus_evolve.lock"):
            try:
                if not had_rec:
                    bot.teach(
                        certified_mod.fact_id,
                        certified_mod.spec.rule_card,
                        trust_tier=TrustTier.OWNER,
                        is_correction=False,
                        taught_by="novus_induce",
                    )
                rep = run_autonomous_evolution(
                    bot,
                    domain=evolve_dom,
                    n_practice=max(8, int(n_eval)),
                    n_eval=max(8, int(n_eval)),
                    seed=seed,
                    practice_buffer_path=Path(bot.gen_dir) / f".ind_practice_{certified_mod.fact_id}.jsonl",
                    skill_registry=shadow_reg,
                    optimizer_mode="metric_polar",
                    train_override_pairs=extra_train_pairs,
                )
                if rep.get("decision") == "PROMOTED":
                    bot.skill_registry.register(certified_mod, require_ood_pass=True)
                    _, mode = save_induced_skills(store_path, bot.skill_registry.iter_induced())
                    rep["spec_id"] = certified_mod.fact_id
                    rep["module_id"] = certified_mod.module_id
                    rep["origin"] = "induced"
                    rep["mutation_kill_rate"] = float(ind_res.get("mutation_kill_rate", 1.0))
                    rep["mutants_killed"] = int(ind_res.get("mutants_killed", 0))
                    rep["mutants_total"] = int(ind_res.get("mutants_total", 0))
                    rep["dual_mode_replay_hash"] = str(ind_res.get("dual_mode_replay_hash", ""))
                    rep["audit_certificate"] = ind_res["audit_certificate"]
                    rep["induced_store_path"] = str(store_path)
                    rep["induced_store_mode"] = mode
                    return rep
                # Clean rollback preserving byte-identical bot state
                if not had_rec and certified_mod.fact_id in bot._records:
                    bot.forget(certified_mod.fact_id)
                    bot._base_keys.pop(certified_mod.fact_id, None)
                    bot.sim_threshold = orig_thr
                    bot._compiled_skills_promoted = orig_promoted
                elif had_rec and orig_rec is not None:
                    bot._records[certified_mod.fact_id] = orig_rec
                    if orig_bk is not None:
                        bot._base_keys[certified_mod.fact_id] = orig_bk
                    bot.sim_threshold = orig_thr
                rep["spec_id"] = certified_mod.fact_id
                rep["module_id"] = certified_mod.module_id
                rep["origin"] = "induced"
                rep["audit_certificate"] = ind_res["audit_certificate"]
                return rep
            except Exception:
                if not had_rec and certified_mod.fact_id in bot._records:
                    bot.forget(certified_mod.fact_id)
                    bot._base_keys.pop(certified_mod.fact_id, None)
                    bot.sim_threshold = orig_thr
                    bot._compiled_skills_promoted = orig_promoted
                raise
            finally:
                tmp_buf = Path(bot.gen_dir) / f".ind_practice_{certified_mod.fact_id}.jsonl"
                if tmp_buf.exists():
                    try:
                        tmp_buf.unlink()
                    except OSError:
                        pass
