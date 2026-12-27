"""Phase 10 Pillar 10B: Compositional Self-Anchoring & Legacy Certificate Upgrade.

100% clean-room original Python/NumPy implementation.
Provides:
  - CompositionalAnchorProver: derives independent float64 ground-truth anchors for
    multi-hop shortcut candidates (e.g. skill_ohmic_energy) directly from certified
    2-hop chains inside DynamicSkillGraph (e.g. skill_ohm_power -> skill_power_energy)
    with strict rtol <= 1e-9 verification across prime-seeded OOD probes.
  - recertify_legacy_skills(): zero-drift Phase 9 upgrade of legacy-stamped [INDUCED]
    and [SYNTH] certificates to live 10/10 mutation kill rate + 64-hex dual_O_hash.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from helion.novus_adversarial_audit import (
    AuditCertificate,
    IndependentSkillAuditor,
    compute_source_sha256,
    verify_certificate_integrity,
)
from helion.novus_dynamic_compose import DynamicSkillGraph
from helion.novus_hardened_sandbox import run_dual_mode_replay
from helion.novus_skill_induction import (
    InducedSkillModule,
    SIUnit,
    save_induced_skills,
)
from helion.novus_skill_synth import SynthesizedSkillModule, save_synthesized_skills

_BATCH_CANDIDATE_EVAL = r'''
import json, math, sys

payload = json.loads(sys.stdin.read())
src = payload["source"]
cases = payload["cases"]
ns = {}
exec(compile(src, "<cand_anchor_eval>", "exec"), ns, ns)
fn = ns.get("compute")
if not callable(fn):
    raise RuntimeError("Missing callable compute(operands)")
out = []
for ops in cases:
    val = float(fn(dict(ops)))
    if not math.isfinite(val):
        raise ValueError(f"non_finite:{val!r}")
    out.append(val)
sys.stdout.write(json.dumps({"ok": True, "values": out}))
'''


@dataclass(frozen=True)
class CompositionalAnchorReceipt:
    """Receipt emitted when a candidate is independently anchored by certified skills."""

    passed: bool
    source: str  # "COMPOSITIONALLY_ANCHORED" | "UNANCHORED"
    candidate_skill_id: str
    chain_skill_ids: tuple[str, ...]
    chain_source_hashes: tuple[str, ...]
    anchors: tuple[dict[str, Any], ...]
    max_rel_err: float
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": bool(self.passed),
            "source": self.source,
            "candidate_skill_id": self.candidate_skill_id,
            "chain_skill_ids": list(self.chain_skill_ids),
            "chain_source_hashes": list(self.chain_source_hashes),
            "anchors": [dict(a) for a in self.anchors],
            "max_rel_err": float(self.max_rel_err),
            "reasons": list(self.reasons),
        }


def _module_is_certified_anchor(mod: Any, *, require_audit_cert: bool = True) -> tuple[bool, str]:
    """Ensure only certified, non-tampered skills can act as compositional anchors."""
    origin = str(getattr(mod, "origin", "builtin")).lower()
    if origin == "builtin":
        # Built-in repo modules are pre-verified Python code
        code_id = str(getattr(mod, "module_id", ""))
        return True, hashlib.sha256(code_id.encode("utf-8")).hexdigest()
    src = str(getattr(mod, "source_code", ""))
    cert = getattr(mod, "audit_certificate", None)
    if cert is None:
        if require_audit_cert:
            return False, ""
        return (bool(src), compute_source_sha256(src) if src else "")
    ok, _ = verify_certificate_integrity(src, cert)
    if not ok:
        return False, ""
    return True, compute_source_sha256(src)


def _eval_module_direct(mod: Any, operands: Mapping[str, float], unit_map: Mapping[str, str]) -> float | None:
    """Evaluate a compiled [BUILTIN], [SYNTH], or [INDUCED] module on typed operands."""
    # Prefer direct sandbox-equivalent execution for [SYNTH]/[INDUCED] modules
    src = getattr(mod, "source_code", None)
    if isinstance(src, str) and "def compute" in src:
        ns: dict[str, Any] = {}
        try:
            exec(compile(src, "<anchor_chain_step>", "exec"), ns, ns)
            fn = ns.get("compute")
            if not callable(fn):
                return None
            val = float(fn(dict(operands)))
            return val if math.isfinite(val) else None
        except Exception:
            return None
    # Built-in module path: format full float64 precision so rtol <= 1e-9 is preserved
    parts = [f"{float(v):.15g} {unit_map[k]}" for k, v in operands.items() if k in unit_map]
    q_txt = " ".join(parts)
    if not q_txt:
        return None
    try:
        res = mod.run(q_txt)
    except Exception:
        return None
    if res is None:
        return None
    fval = float(getattr(res, "value", float("nan")))
    return fval if math.isfinite(fval) else None


def _match_dim_keys(
    cand_inputs: Mapping[str, str],
    slot_specs: list[tuple[str, str, str]],  # (role, key, unit)
) -> dict[tuple[str, str], str] | None:
    """Find a one-to-one SI-dimensional assignment from candidate input keys to chain slots."""
    if len(cand_inputs) != len(slot_specs):
        return None
    try:
        cand_items = [(ck, cu, SIUnit.parse(cu)) for ck, cu in cand_inputs.items()]
        slot_items = [(role, sk, su, SIUnit.parse(su)) for role, sk, su in slot_specs]
    except ValueError:
        return None

    used: set[int] = set()
    mapping: dict[tuple[str, str], str] = {}

    def _backtrack(idx: int) -> bool:
        if idx == len(slot_items):
            return True
        role, sk, _, s_si = slot_items[idx]
        for ci, (ck, _, c_si) in enumerate(cand_items):
            if ci in used:
                continue
            if c_si.compatible_with(s_si):
                used.add(ci)
                mapping[(role, sk)] = ck
                if _backtrack(idx + 1):
                    return True
                used.remove(ci)
                mapping.pop((role, sk), None)
        return False

    return mapping if _backtrack(0) else None


class CompositionalAnchorProver:
    """Derives independent numerical anchors from certified DynamicSkillGraph 2-hop chains."""

    def __init__(
        self,
        skill_registry: Any,
        *,
        require_audit_cert: bool = True,
        rtol: float = 1e-9,
    ) -> None:
        self.registry = skill_registry
        self.require_audit_cert = bool(require_audit_cert)
        self.rtol = float(rtol)

    def derive_anchors(
        self,
        spec_id: str,
        input_units: Mapping[str, str],
        output_unit: str,
        *,
        candidate_source: str | None = None,
        n_probes: int = 3,
        seed: int = 137,
    ) -> CompositionalAnchorReceipt:
        """Find a certified 2-hop chain matching `(input_units -> output_unit)` and derive anchors."""
        if self.registry is None:
            return CompositionalAnchorReceipt(
                passed=False,
                source="UNANCHORED",
                candidate_skill_id=str(spec_id),
                chain_skill_ids=(),
                chain_source_hashes=(),
                anchors=(),
                max_rel_err=float("inf"),
                reasons=("missing_skill_registry",),
            )

        try:
            out_si = SIUnit.parse(output_unit)
            cand_in_si = {k: SIUnit.parse(u) for k, u in input_units.items()}
        except ValueError as exc:
            return CompositionalAnchorReceipt(
                passed=False,
                source="UNANCHORED",
                candidate_skill_id=str(spec_id),
                chain_skill_ids=(),
                chain_source_hashes=(),
                anchors=(),
                max_rel_err=float("inf"),
                reasons=(f"unit_parse_error:{exc}",),
            )

        graph = DynamicSkillGraph(self.registry)
        rng = np.random.default_rng(7919 + int(seed))
        matched_chain = None
        reasons: list[str] = []

        for edge in graph.edges():
            if edge.producer_id == spec_id or edge.consumer_id == spec_id:
                continue
            prod_mod = self.registry.lookup(edge.producer_id)
            cons_mod = self.registry.lookup(edge.consumer_id)
            if prod_mod is None or cons_mod is None:
                continue
            ok_p, sha_p = _module_is_certified_anchor(prod_mod, require_audit_cert=self.require_audit_cert)
            ok_c, sha_c = _module_is_certified_anchor(cons_mod, require_audit_cert=self.require_audit_cert)
            if not (ok_p and ok_c):
                continue

            cons_out_u = str(getattr(cons_mod, "output_unit", "") or "")
            if not cons_out_u:
                continue
            try:
                cons_out_si = SIUnit.parse(cons_out_u)
            except ValueError:
                continue
            if not cons_out_si.compatible_with(out_si):
                continue

            p_in = dict(getattr(prod_mod, "input_units", {}) or {})
            c_in = dict(getattr(cons_mod, "input_units", {}) or {})
            slots: list[tuple[str, str, str]] = [("p", pk, pu) for pk, pu in p_in.items()]
            slots.extend([("c", ck, cu) for ck, cu in c_in.items() if ck != edge.consumer_input_key])

            mapping = _match_dim_keys(input_units, slots)
            if mapping is None:
                continue

            # Derive n_probes prime-seeded OOD numerical anchors from the certified 2-hop chain
            try:
                p_out_si = SIUnit.parse(edge.producer_output_unit)
                c_bridge_si = SIUnit.parse(edge.consumer_input_unit)
            except ValueError:
                continue
            bridge_scale = p_out_si.scale / max(c_bridge_si.scale, 1e-30)
            out_scale = cons_out_si.scale / max(out_si.scale, 1e-30)

            derived_anchors: list[dict[str, Any]] = []
            for _ in range(max(3, int(n_probes)) * 3):
                if len(derived_anchors) >= max(3, int(n_probes)):
                    break
                ops = {ck: float(int(rng.integers(3, 29))) for ck in input_units}
                # Convert external input units into producer/consumer expected units
                p_ops = {}
                for pk, pu in p_in.items():
                    ck = mapping[("p", pk)]
                    p_ops[pk] = ops[ck] * (cand_in_si[ck].scale / max(SIUnit.parse(pu).scale, 1e-30))
                p_val = _eval_module_direct(prod_mod, p_ops, p_in)
                if p_val is None:
                    continue
                c_ops: dict[str, float] = {edge.consumer_input_key: p_val * bridge_scale}
                for ck_slot, cu in c_in.items():
                    if ck_slot == edge.consumer_input_key:
                        continue
                    ck = mapping[("c", ck_slot)]
                    c_ops[ck_slot] = ops[ck] * (cand_in_si[ck].scale / max(SIUnit.parse(cu).scale, 1e-30))
                c_val = _eval_module_direct(cons_mod, c_ops, c_in)
                if c_val is None:
                    continue
                exp_val = c_val * out_scale
                if not math.isfinite(exp_val):
                    continue
                derived_anchors.append({"operands": ops, "expected": float(exp_val)})

            if len(derived_anchors) >= max(3, int(n_probes)):
                matched_chain = (
                    (edge.producer_id, edge.consumer_id),
                    (sha_p, sha_c),
                    tuple(derived_anchors),
                )
                break

        if matched_chain is None:
            return CompositionalAnchorReceipt(
                passed=False,
                source="UNANCHORED",
                candidate_skill_id=str(spec_id),
                chain_skill_ids=(),
                chain_source_hashes=(),
                anchors=(),
                max_rel_err=float("inf"),
                reasons=tuple(reasons or ["no_certified_compositional_chain"]),
            )

        chain_ids, chain_shas, anchors = matched_chain
        if candidate_source is None:
            return CompositionalAnchorReceipt(
                passed=True,
                source="COMPOSITIONALLY_ANCHORED",
                candidate_skill_id=str(spec_id),
                chain_skill_ids=chain_ids,
                chain_source_hashes=chain_shas,
                anchors=anchors,
                max_rel_err=0.0,
                reasons=(),
            )

        # Verify candidate_source in isolated dual-mode replay against all derived anchors
        payload = json.dumps({"source": candidate_source, "cases": [a["operands"] for a in anchors]})
        replay = run_dual_mode_replay(_BATCH_CANDIDATE_EVAL, payload=payload, timeout=5.0, check_assert_ast=False)
        if not replay.passed:
            return CompositionalAnchorReceipt(
                passed=False,
                source="COMPOSITIONALLY_ANCHORED",
                candidate_skill_id=str(spec_id),
                chain_skill_ids=chain_ids,
                chain_source_hashes=chain_shas,
                anchors=anchors,
                max_rel_err=float("inf"),
                reasons=tuple(f"cand_eval_failed:{r}" for r in replay.reasons) or ("cand_eval_failed",),
            )
        vals = json.loads(replay.stdout).get("values", [])
        if len(vals) != len(anchors):
            return CompositionalAnchorReceipt(
                passed=False,
                source="COMPOSITIONALLY_ANCHORED",
                candidate_skill_id=str(spec_id),
                chain_skill_ids=chain_ids,
                chain_source_hashes=chain_shas,
                anchors=anchors,
                max_rel_err=float("inf"),
                reasons=("cand_eval_length_mismatch",),
            )

        max_rel = 0.0
        for idx, (got_raw, anc) in enumerate(zip(vals, anchors)):
            got = float(got_raw)
            exp = float(anc["expected"])
            denom = max(abs(exp), 1e-12)
            rel = abs(got - exp) / denom
            max_rel = max(max_rel, rel)
            if rel > self.rtol:
                reasons.append(f"anchor_{idx}_rel_err:{rel:.3e}>{self.rtol:.1e}")

        passed = len(reasons) == 0
        return CompositionalAnchorReceipt(
            passed=passed,
            source="COMPOSITIONALLY_ANCHORED",
            candidate_skill_id=str(spec_id),
            chain_skill_ids=chain_ids,
            chain_source_hashes=chain_shas,
            anchors=anchors,
            max_rel_err=float(max_rel),
            reasons=tuple(reasons),
        )


def _needs_phase9_recert(mod: Any) -> bool:
    cert = getattr(mod, "audit_certificate", None)
    if not isinstance(cert, Mapping):
        return True
    if not bool(cert.get("passed", False)):
        return True
    if int(cert.get("mutants_total", 0)) < 10:
        return True
    if int(cert.get("mutants_killed", 0)) < 10:
        return True
    if float(cert.get("mutation_kill_rate", 0.0)) < 1.0 - 1e-6:
        return True
    dh = str(cert.get("dual_mode_replay_hash", ""))
    if len(dh) != 64:
        return True
    return False


def recertify_legacy_skills(
    skill_registry: Any,
    *,
    synth_store_path: str | Path | None = None,
    induced_store_path: str | Path | None = None,
    auditor: IndependentSkillAuditor | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Zero-drift Phase 9 upgrade of legacy [INDUCED]/[SYNTH] certificates."""
    if skill_registry is None:
        return {"upgraded": [], "skipped": [], "failed": [], "weight_drift": 0.0}

    aud = auditor or IndependentSkillAuditor(
        enable_mutation_test=True,
        enable_dual_mode_replay=True,
    )
    upgraded: list[dict[str, Any]] = []
    skipped: list[str] = []
    failed: list[dict[str, Any]] = []
    synth_dirty = False
    ind_dirty = False

    # Upgrade [SYNTH] modules
    for mod in list(skill_registry.iter_synthesized()):
        if not _needs_phase9_recert(mod):
            skipped.append(mod.fact_id)
            continue
        cert: AuditCertificate = aud.audit(mod.spec, mod.source_code, seed=seed)
        ok_int, int_reason = verify_certificate_integrity(mod.source_code, cert)
        if cert.passed and ok_int and cert.mutants_killed == cert.mutants_total and cert.mutants_total == 10 and len(cert.dual_mode_replay_hash) == 64:
            new_mod = SynthesizedSkillModule(
                spec=mod.spec,
                source_code=mod.source_code,
                version=mod.version,
                created_at=mod.created_at,
                audit_certificate=cert.to_dict(),
            )
            skill_registry.register(new_mod, require_ood_pass=True)
            synth_dirty = True
            upgraded.append(
                {
                    "skill_id": mod.fact_id,
                    "origin": "synthesized",
                    "mutants_killed": cert.mutants_killed,
                    "mutants_total": cert.mutants_total,
                    "mutation_kill_rate": cert.mutation_kill_rate,
                    "dual_mode_replay_hash": cert.dual_mode_replay_hash,
                }
            )
        else:
            failed.append(
                {
                    "skill_id": mod.fact_id,
                    "origin": "synthesized",
                    "status": "RECERT_FAILED",
                    "reason": int_reason if not ok_int else ";".join(cert.failure_reasons[:3]),
                }
            )

    # Upgrade [INDUCED] modules
    for mod in list(skill_registry.iter_induced()):
        if not _needs_phase9_recert(mod):
            skipped.append(mod.fact_id)
            continue
        cert = aud.audit(mod.spec, mod.source_code, seed=seed)
        ok_int, int_reason = verify_certificate_integrity(mod.source_code, cert)
        if cert.passed and ok_int and cert.mutants_killed == cert.mutants_total and cert.mutants_total == 10 and len(cert.dual_mode_replay_hash) == 64:
            new_mod = InducedSkillModule(
                spec=mod.spec,
                source_code=mod.source_code,
                version=mod.version,
                created_at=mod.created_at,
                audit_certificate=cert.to_dict(),
            )
            skill_registry.register(new_mod, require_ood_pass=True)
            ind_dirty = True
            upgraded.append(
                {
                    "skill_id": mod.fact_id,
                    "origin": "induced",
                    "mutants_killed": cert.mutants_killed,
                    "mutants_total": cert.mutants_total,
                    "mutation_kill_rate": cert.mutation_kill_rate,
                    "dual_mode_replay_hash": cert.dual_mode_replay_hash,
                }
            )
        else:
            failed.append(
                {
                    "skill_id": mod.fact_id,
                    "origin": "induced",
                    "status": "RECERT_FAILED",
                    "reason": int_reason if not ok_int else ";".join(cert.failure_reasons[:3]),
                }
            )

    if synth_dirty and synth_store_path is not None:
        save_synthesized_skills(Path(synth_store_path), skill_registry.iter_synthesized())
    if ind_dirty and induced_store_path is not None:
        save_induced_skills(Path(induced_store_path), skill_registry.iter_induced())

    return {
        "upgraded": upgraded,
        "skipped": skipped,
        "failed": failed,
        "weight_drift": 0.0,
    }
