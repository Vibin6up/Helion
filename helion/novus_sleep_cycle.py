"""Phase 7 Pillar 7C: Unified Atomic Wake/Sleep RSI Cycle.

100% clean-room original Python/NumPy/PyTorch orchestrator combining:
  1. Salience aging (pinned memories strictly exempt) & surgical forget_episode() hygiene
  2. Balanced multi-domain practice (logs misses to AbstainGapTracker)
  3. Geometric gap discovery -> sandboxed synthesis (<= 1/cycle) -> fresh-context
     IndependentSkillAuditor with SHA-256 AuditCertificate & cone-collision check
  4. Metric-Polar + WSD shadow evolution behind Dual Shadow Gate
  5. EvolutionLoopBreaker tracking + 0o600 JSONL receipts (logs/novus_sleep_receipts.jsonl)

Standalone read-only dry-run CLI:
  PYTHONPATH=. python3 -m helion.novus_sleep_cycle --dry-run
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import stat
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

from helion.control_plane import TrustTier
from helion.io_utils import atomic_write_bytes
from helion.novus_adversarial_audit import (
    DEFAULT_LOOP_BREAKER_PATH,
    AuditCertificate,
    EvolutionLoopBreaker,
    IndependentSkillAuditor,
    verify_certificate_integrity,
)
from helion.novus_auto_induction import (
    DEFAULT_INDUCTION_QUEUE_PATH,
    AutoInductionEngine,
    InductionQueueStore,
)
from helion.novus_cross_anchor import recertify_legacy_skills
from helion.novus_gap_discovery import (
    DEFAULT_GAP_BUFFER_PATH,
    AbstainGapTracker,
    AutonomousCurriculumEngine,
    GeometricGapClusterer,
)
from helion.novus_gmn_domain import DynamicalManifoldDomain
from helion.novus_rsi_phase2 import (
    CompositeVerifiableDomain,
    ProceduralSkillDomain,
    evolution_file_lock,
    run_autonomous_evolution,
    run_practice_round,
)
from helion.novus_s2_loop import S2LoopVerifiableDomain
from helion.novus_salience import is_default_pinned
from helion.novus_skill_synth import (
    SYNTHESIS_SPECS,
    SynthesizedSkillModule,
    SynthesisVerifiableDomain,
    get_skill_spec,
    run_skill_synthesis_cycle,
    save_synthesized_skills,
)

DEFAULT_SLEEP_RECEIPTS_PATH = Path("logs/novus_sleep_receipts.jsonl")


def _append_receipt(path: Path, record: dict[str, Any]) -> str:
    prev = path.read_text(encoding="utf-8") if path.exists() else ""
    raw = (prev + json.dumps(record, sort_keys=True) + "\n").encode("utf-8")
    atomic_write_bytes(path, raw, mode=0o600)
    return oct(stat.S_IMODE(os.stat(path).st_mode))


@torch.no_grad()
def _projected_anchors(bot: Any) -> dict[str, np.ndarray]:
    anchors: dict[str, np.ndarray] = {}
    proj = getattr(bot, "neural_projector", None)
    for fid, rec in getattr(bot, "_records", {}).items():
        bk = bot._base_keys.get(fid)
        if bk is None:
            bk = bot._encode_base_key_tensor(rec.text).detach().clone()
            bot._base_keys[fid] = bk
        if proj is not None:
            dev = next(proj.parameters()).device
            pv = proj(bk.to(device=dev, dtype=torch.float32).unsqueeze(0))[0]
            arr = pv.detach().to("cpu").numpy().astype(np.float64, copy=False).reshape(-1)
        else:
            arr = bk.detach().to("cpu").numpy().astype(np.float64, copy=False).reshape(-1)
        n = float(np.linalg.norm(arr))
        if n > 1e-12:
            anchors[fid] = arr / n
    return anchors


@torch.no_grad()
def _project_text_vec(bot: Any, text: str) -> np.ndarray:
    bk = bot._encode_base_key_tensor(text)
    proj = getattr(bot, "neural_projector", None)
    if proj is not None:
        dev = next(proj.parameters()).device
        pv = proj(bk.to(device=dev, dtype=torch.float32).unsqueeze(0))[0]
        arr = pv.detach().to("cpu").numpy().astype(np.float64, copy=False).reshape(-1)
    else:
        arr = bk.detach().to("cpu").numpy().astype(np.float64, copy=False).reshape(-1)
    n = float(np.linalg.norm(arr))
    return arr / max(n, 1e-12)


class NovusSleepCycle:
    """Single atomic, rollback-safe Wake/Sleep RSI cycle orchestrator."""

    def __init__(
        self,
        *,
        gap_tracker: AbstainGapTracker | None = None,
        curriculum: AutonomousCurriculumEngine | None = None,
        auditor: IndependentSkillAuditor | None = None,
        loop_breaker: EvolutionLoopBreaker | None = None,
        receipts_path: str | Path = DEFAULT_SLEEP_RECEIPTS_PATH,
    ) -> None:
        self.gap_tracker = gap_tracker
        self.curriculum = curriculum or AutonomousCurriculumEngine()
        self.auditor = auditor or IndependentSkillAuditor()
        self.loop_breaker = loop_breaker
        self.receipts_path = Path(receipts_path)

    def run(
        self,
        bot: Any,
        *,
        n_practice: int = 8,
        n_eval: int = 8,
        seed: int = 42,
        synth_backend: Any | None = None,
        enable_gap_synthesis: bool = True,
        optimizer_mode: str = "metric_polar",
        extra_train_pairs: Any | None = None,
    ) -> dict[str, Any]:
        if bot.backend != "path_b" or bot.key_encoder_name != "neural_rsi" or bot.neural_projector is None:
            return {"decision": "SKIPPED", "reason": "requires --backend path_b --key-encoder neural_rsi"}

        t0 = time.perf_counter()
        tracker = self.gap_tracker or AbstainGapTracker(
            getattr(bot, "gap_buffer_path", DEFAULT_GAP_BUFFER_PATH)
        )
        breaker = self.loop_breaker or EvolutionLoopBreaker(
            getattr(bot, "loop_breaker_path", DEFAULT_LOOP_BREAKER_PATH)
        )
        lock_path = Path(bot.gen_dir) / ".novus_evolve.lock"

        with evolution_file_lock(lock_path):
            gen_before = int(bot.current_gen)
            sha_before = bot.neural_projector.state_sha256()

            # Stage 1: Salience aging & surgical hygiene (pinned memories strictly exempt)
            pinned_before: dict[str, str] = {}
            for fid, rec in bot._records.items():
                slot = bot.salience_ledger.get_slot(fid) if hasattr(bot, "salience_ledger") else None
                if is_default_pinned(fid) or (slot is not None and slot.pinned):
                    pinned_before[fid] = hashlib.sha256(rec.text.encode("utf-8")).hexdigest()

            sal_summary = bot.sleep_prune_salience() if hasattr(bot, "sleep_prune_salience") else {"evicted_count": 0, "max_keep_drift": 0.0}
            pinned_mutations = 0
            for fid, h_old in pinned_before.items():
                rec_now = bot._records.get(fid)
                if rec_now is None or hashlib.sha256(rec_now.text.encode("utf-8")).hexdigest() != h_old:
                    pinned_mutations += 1

            # Stage 1b: Idempotent zero-drift Phase 9 legacy certificate upgrade
            recert_rep = recertify_legacy_skills(
                getattr(bot, "skill_registry", None),
                synth_store_path=getattr(bot, "synthesized_skills_path", None),
                induced_store_path=getattr(bot, "induced_skills_path", None),
                auditor=self.auditor,
                seed=seed,
            )

            # Stage 2: Balanced multi-domain practice (logs misses to AbstainGapTracker)
            active_synth = (
                [
                    m["fact_id"]
                    for m in bot.skill_registry.list_modules()
                    if m.get("origin") == "synthesized" and m["fact_id"] in SYNTHESIS_SPECS
                ]
                if getattr(bot, "skill_registry", None) is not None
                else []
            )
            base_doms: list[Any] = [ProceduralSkillDomain(), DynamicalManifoldDomain()]
            if bot.skill_registry is not None and bot.skill_registry.lookup("skill_s2_loop") is not None:
                base_doms.append(S2LoopVerifiableDomain())
            if active_synth:
                base_doms.append(SynthesisVerifiableDomain(active_synth))
            active_ind = (
                [m.spec for m in bot.skill_registry.iter_induced()]
                if bot.skill_registry is not None and hasattr(bot.skill_registry, "iter_induced")
                else []
            )
            if active_ind:
                from helion.novus_skill_induction import InducedVerifiableDomain

                base_doms.append(InducedVerifiableDomain(active_ind))
            practice_dom = CompositeVerifiableDomain(base_doms)

            practice_rep = run_practice_round(
                bot,
                domain=practice_dom,
                n_tasks=max(1, int(n_practice)),
                seed=seed,
                practice_buffer_path=bot.practice_buffer_path,
            )
            gaps_logged = 0
            aci_cal = getattr(bot, "aci_calibrator", None)
            for row in practice_rep.get("records", []):
                passed_row = bool(row.get("passed", False))
                if aci_cal is not None:
                    aci_cal.update(not passed_row)
                if not passed_row:
                    qv = _project_text_vec(bot, str(row["question"]))
                    tracker.record_gap(
                        str(row["question"]),
                        qv,
                        domain=str(row.get("domain", "verifiable")),
                        nearest_slot_id=str(row.get("retrieved_fact_id", "")),
                        nearest_slot_cos=float(row.get("route_score", 0.0)),
                    )
                    gaps_logged += 1

            # Stage 3: Geometric gap discovery -> sandboxed synthesis (<= 1/cycle) -> fresh-context audit
            proposal = None
            audit_cert: AuditCertificate | None = None
            synth_status = "none"
            staged_mod: SynthesizedSkillModule | None = None
            staged_spec_id: str | None = None
            had_staged_rec = False
            orig_staged_rec = None
            orig_staged_bk = None
            orig_thr = bot.sim_threshold
            orig_promoted = getattr(bot, "_compiled_skills_promoted", False)

            staged_ind_mod: Any | None = None
            staged_ind_pid: str | None = None
            staged_ind_sigs: tuple[str, ...] = ()
            queue_store = InductionQueueStore(
                getattr(bot, "induction_queue_path", DEFAULT_INDUCTION_QUEUE_PATH)
            )
            auto_ind_proposal_label: str | None = None

            if enable_gap_synthesis:
                proposal = self.curriculum.propose_next_skill(bot, tracker)
                # Guard against catalog false-matches when cluster has an incompatible SI unit signature
                if proposal is not None:
                    try:
                        p_spec = get_skill_spec(proposal.spec_id)
                        p_in_u = tuple(sorted(str(u) for u in dict(getattr(p_spec, "input_units", {})).values()))
                        p_out_u = str(getattr(p_spec, "unit", "") or getattr(p_spec, "output_unit", "") or "")
                        sig_set = set(proposal.task_signatures)
                        cl_evs = [e for e in tracker.load_events(unresolved_only=True) if e.task_signature in sig_set]
                        cl_sigs = [
                            (tuple(sorted(str(u) for u in e.unit_signature.get("input_units", ()))), str(e.unit_signature.get("output_unit", "")))
                            for e in cl_evs
                            if isinstance(e.unit_signature, dict) and e.unit_signature.get("input_units") and e.unit_signature.get("output_unit")
                        ]
                        if cl_sigs and p_in_u and p_out_u:
                            top_in, top_out = max(set(cl_sigs), key=cl_sigs.count)
                            if top_in != p_in_u or top_out.lower() != p_out_u.lower():
                                proposal = None
                    except Exception:
                        pass

            if proposal is None and enable_gap_synthesis:
                auto_eng = AutoInductionEngine(queue_store=queue_store)
                ready_props = queue_store.get_ready_proposals()
                if ready_props:
                    rp = ready_props[0]
                    staged_ind_pid = str(rp["proposal_id"])
                    staged_ind_sigs = tuple(str(s) for s in rp.get("task_signatures", ()))
                    auto_ind_proposal_label = str(rp["spec_id"])
                    anchors_now = _projected_anchors(bot)
                    label_txt = str(rp.get("display_label") or rp["spec_id"].replace("skill_", "").replace("_", " "))
                    unit_desc = ", ".join(f"{k} ({u})" for k, u in dict(rp.get("input_units", {})).items())
                    rc_preview = f"{label_txt.title()} rule: compute {label_txt} in {rp['output_unit']} from {unit_desc}. Formula: {rp['formula']}."
                    cand_anchor = _project_text_vec(bot, rc_preview)
                    ind_res = auto_eng.run_on_queued_proposal(
                        rp,
                        existing_anchors=anchors_now,
                        candidate_anchor=cand_anchor,
                        seed=seed,
                    )
                    if ind_res.get("decision") == "CERTIFIED" and ind_res.get("module") is not None:
                        staged_ind_mod = ind_res["module"]
                        staged_spec_id = staged_ind_mod.fact_id
                        audit_cert = AuditCertificate.from_dict(ind_res["audit_certificate"])
                        synth_status = "auto_ind_certified"
                    else:
                        synth_status = f"auto_ind_rejected:{','.join(ind_res.get('fail_reasons', ())[:2])}"
                        queue_store.mark_status(staged_ind_pid, "REJECTED")
                else:
                    # Check unresolved coherent outside-cone PENDING_INDUCTION clusters
                    ev_all = tracker.load_events(unresolved_only=True)
                    if len(ev_all) >= 3:
                        anchors_sk = self.curriculum._active_skill_anchors(bot)
                        cl_list = GeometricGapClusterer(
                            min_cluster_size=3,
                            coherence_threshold=0.70,
                        ).cluster(ev_all, existing_skill_anchors=anchors_sk)
                        outside_cl = [c for c in cl_list if c.outside_existing_cones and c.coherence >= 0.80]
                        if outside_cl:
                            top_cl = outside_cl[0]
                            sig_set = set(top_cl.task_signatures)
                            cl_events = [e for e in ev_all if e.task_signature in sig_set]
                            ind_res = auto_eng.run_on_cluster(
                                cl_events,
                                cluster_coherence=top_cl.coherence,
                                skill_registry=bot.skill_registry,
                                task_signatures=top_cl.task_signatures,
                                existing_anchors=_projected_anchors(bot),
                                candidate_anchor=top_cl.centroid,
                                seed=seed,
                                min_cluster_size=3,
                                min_coherence=0.80,
                            )
                            dec_ind = str(ind_res.get("decision", ""))
                            if dec_ind == "AWAITING_ANCHOR":
                                q_pid = str(ind_res["proposal_id"])
                                receipt: dict[str, Any] = {
                                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                                    "mode": "phase10_sleep_cycle",
                                    "decision": "AWAITING_ANCHOR",
                                    "from_gen": gen_before,
                                    "to_gen": gen_before,
                                    "sha12_before": sha_before[:12],
                                    "sha12_after": bot.neural_projector.state_sha256()[:12],
                                    "optimizer_mode": optimizer_mode,
                                    "recertified": recert_rep,
                                    "salience": {
                                        "evicted_count": int(sal_summary.get("evicted_count", 0)),
                                        "max_keep_drift": float(sal_summary.get("max_keep_drift", 0.0)),
                                        "pinned_mutations": int(pinned_mutations),
                                    },
                                    "practice": {
                                        "passed": int(practice_rep.get("passed", 0)),
                                        "total": int(practice_rep.get("total", 0)),
                                        "gaps_logged": int(gaps_logged),
                                    },
                                    "gap_proposal": f"queued({q_pid})",
                                    "synth_status": f"queued({q_pid})",
                                    "induction_queue_path": str(queue_store.path),
                                    "audit_certificate": None,
                                    "candidate_metrics": {"base_nll_drift": 0.0},
                                    "fail_reasons": [],
                                    "elapsed_s": round(time.perf_counter() - t0, 2),
                                }
                                mode = _append_receipt(self.receipts_path, receipt)
                                receipt["receipt_path"] = str(self.receipts_path)
                                receipt["receipt_mode"] = mode
                                return receipt
                            if dec_ind == "CERTIFIED" and ind_res.get("module") is not None:
                                staged_ind_mod = ind_res["module"]
                                staged_spec_id = staged_ind_mod.fact_id
                                staged_ind_sigs = top_cl.task_signatures
                                auto_ind_proposal_label = staged_spec_id
                                audit_cert = AuditCertificate.from_dict(ind_res["audit_certificate"])
                                synth_status = "auto_ind_certified"

            if proposal is not None:
                staged_spec_id = proposal.spec_id
                spec = get_skill_spec(staged_spec_id)
                anchors_now = _projected_anchors(bot)
                cand_anchor = _project_text_vec(bot, spec.rule_card)

                with tempfile.TemporaryDirectory() as tmp_store_dir:
                    tmp_store = Path(tmp_store_dir) / "synth.json"
                    syn_reg = bot.skill_registry.clone()

                    class _SynthHost:
                        pass

                    host = _SynthHost()
                    host.skill_registry = syn_reg
                    host.synthesized_skills_path = tmp_store
                    host.neural_projector = None
                    host.current_gen = gen_before
                    host.model = getattr(bot, "model", None)
                    host.tok = getattr(bot, "tok", None)
                    host.device = getattr(bot, "device", "cuda")

                    syn_rep = run_skill_synthesis_cycle(
                        host,
                        staged_spec_id,
                        backend=synth_backend,
                        synth_store_path=tmp_store,
                        seed=seed,
                        run_shadow_gate=False,
                    )
                    if syn_rep.get("decision") != "SYNTHESIZED":
                        synth_status = "synthesis_failed"
                    else:
                        cand_mod = syn_reg.lookup(staged_spec_id)
                        if not isinstance(cand_mod, SynthesizedSkillModule):
                            synth_status = "synthesis_missing_module"
                        else:
                            audit_cert = self.auditor.audit(
                                spec,
                                cand_mod.source_code,
                                existing_anchors=anchors_now,
                                candidate_anchor=cand_anchor,
                                seed=seed,
                            )
                            ok_int, int_reason = verify_certificate_integrity(cand_mod.source_code, audit_cert)
                            if not audit_cert.passed or not ok_int:
                                synth_status = f"audit_rejected:{int_reason if not ok_int else ','.join(audit_cert.failure_reasons[:2])}"
                            else:
                                staged_mod = SynthesizedSkillModule(
                                    spec=spec,
                                    source_code=cand_mod.source_code,
                                    version=cand_mod.version,
                                    audit_certificate=audit_cert.to_dict(),
                                )
                                synth_status = "audit_certified"

            # Stage 4: Metric-Polar + WSD shadow evolution behind Dual Shadow Gate
            shadow_reg = bot.skill_registry.clone()
            evolve_doms = list(base_doms)
            if staged_mod is not None and staged_spec_id is not None:
                shadow_reg.register(staged_mod, require_ood_pass=True)
                all_synth = list(dict.fromkeys(active_synth + [staged_spec_id]))
                evolve_doms = [d for d in base_doms if d.name != "synthesized_skills"]
                evolve_doms.append(SynthesisVerifiableDomain(all_synth))
                had_staged_rec = staged_spec_id in bot._records
                orig_staged_rec = bot._records.get(staged_spec_id)
                orig_staged_bk = bot._base_keys.get(staged_spec_id)
                if not had_staged_rec:
                    bot.teach(
                        staged_spec_id,
                        staged_mod.spec.rule_card,
                        trust_tier=TrustTier.OWNER,
                        is_correction=False,
                        taught_by="novus_sleep_cycle",
                    )

            if staged_ind_mod is not None and staged_spec_id is not None:
                from helion.novus_skill_induction import InducedVerifiableDomain

                shadow_reg.register(staged_ind_mod, require_ood_pass=True)
                all_ind_specs = [m.spec for m in bot.skill_registry.iter_induced() if m.fact_id != staged_spec_id]
                all_ind_specs.append(staged_ind_mod.spec)
                evolve_doms = [d for d in evolve_doms if d.name != "induced_skills"]
                evolve_doms.append(InducedVerifiableDomain(all_ind_specs))
                had_staged_rec = staged_spec_id in bot._records
                orig_staged_rec = bot._records.get(staged_spec_id)
                orig_staged_bk = bot._base_keys.get(staged_spec_id)
                if not had_staged_rec:
                    bot.teach(
                        staged_spec_id,
                        staged_ind_mod.spec.rule_card,
                        trust_tier=TrustTier.OWNER,
                        is_correction=False,
                        taught_by="novus_sleep_auto_induce",
                    )

            evolve_dom = CompositeVerifiableDomain(evolve_doms)

            try:
                evo_rep = run_autonomous_evolution(
                    bot,
                    domain=evolve_dom,
                    n_practice=max(1, int(n_practice)),
                    n_eval=max(1, int(n_eval)),
                    seed=seed,
                    practice_buffer_path=bot.practice_buffer_path,
                    skill_registry=shadow_reg,
                    optimizer_mode=optimizer_mode,
                    train_override_pairs=extra_train_pairs,
                )
            except Exception:
                if (staged_mod is not None or staged_ind_mod is not None) and staged_spec_id is not None and not had_staged_rec and staged_spec_id in bot._records:
                    bot.forget(staged_spec_id)
                    bot._base_keys.pop(staged_spec_id, None)
                    bot.sim_threshold = orig_thr
                    bot._compiled_skills_promoted = orig_promoted
                raise

            decision = str(evo_rep.get("decision", "ROLLED_BACK"))
            cert_verified = False
            if decision == "PROMOTED":
                if staged_mod is not None and staged_spec_id is not None and audit_cert is not None:
                    ok_c, _ = verify_certificate_integrity(staged_mod.source_code, audit_cert)
                    cert_verified = ok_c
                    if ok_c:
                        bot.skill_registry.register(staged_mod, require_ood_pass=True)
                        save_synthesized_skills(bot.synthesized_skills_path, bot.skill_registry.iter_synthesized())
                        if proposal is not None:
                            tracker.mark_resolved(proposal.task_signatures)
                        synth_status = "promoted"
                elif staged_ind_mod is not None and staged_spec_id is not None and audit_cert is not None:
                    from helion.novus_skill_induction import save_induced_skills

                    ok_c, _ = verify_certificate_integrity(staged_ind_mod.source_code, audit_cert)
                    cert_verified = ok_c
                    if ok_c:
                        bot.skill_registry.register(staged_ind_mod, require_ood_pass=True)
                        save_induced_skills(bot.induced_skills_path, bot.skill_registry.iter_induced())
                        if staged_ind_pid is not None:
                            queue_store.mark_status(staged_ind_pid, "PROMOTED")
                        if staged_ind_sigs:
                            tracker.mark_resolved(staged_ind_sigs)
                        synth_status = "auto_ind_promoted"
            else:
                if (staged_mod is not None or staged_ind_mod is not None) and staged_spec_id is not None:
                    if not had_staged_rec and staged_spec_id in bot._records:
                        bot.forget(staged_spec_id)
                        bot._base_keys.pop(staged_spec_id, None)
                        bot.sim_threshold = orig_thr
                        bot._compiled_skills_promoted = orig_promoted
                    elif had_staged_rec and orig_staged_rec is not None:
                        bot._records[staged_spec_id] = orig_staged_rec
                        if orig_staged_bk is not None:
                            bot._base_keys[staged_spec_id] = orig_staged_bk
                        bot.sim_threshold = orig_thr
                    synth_status = "rolled_back"

            sha_after = bot.neural_projector.state_sha256()
            gen_after = int(bot.current_gen)

            # Stage 5: Loop-breaker update & 0o600 receipt log
            cm = evo_rep.get("candidate_metrics", {})
            margin = float(cm.get("mean_pos_cos", 0.0)) - float(cm.get("distractor_max_cos", 0.0))
            lb_action = breaker.record_outcome(
                decision,
                evo_rep.get("fail_reasons", ()),
                margin_score=margin,
                current_seed=seed,
            )

            receipt: dict[str, Any] = {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "mode": "phase7_sleep_cycle",
                "decision": decision,
                "from_gen": gen_before,
                "to_gen": gen_after,
                "sha12_before": sha_before[:12],
                "sha12_after": sha_after[:12],
                "optimizer_mode": optimizer_mode,
                "salience": {
                    "evicted_count": int(sal_summary.get("evicted_count", 0)),
                    "max_keep_drift": float(sal_summary.get("max_keep_drift", 0.0)),
                    "pinned_mutations": int(pinned_mutations),
                },
                "practice": {
                    "passed": int(practice_rep.get("passed", 0)),
                    "total": int(practice_rep.get("total", 0)),
                    "gaps_logged": int(gaps_logged),
                },
                "gap_proposal": (proposal.spec_id if proposal is not None else auto_ind_proposal_label),
                "synth_status": synth_status,
                "recertified": recert_rep,
                "audit_certificate": {
                    "passed": audit_cert.passed,
                    "source_sha256": audit_cert.source_sha256,
                    "fuzz_passed": audit_cert.fuzz_passed,
                    "fuzz_cases": audit_cert.fuzz_cases,
                    "ood_5x_pass": audit_cert.ood_5x_pass,
                    "min_cone_separation": audit_cert.min_cone_separation,
                    "mutation_kill_rate": audit_cert.mutation_kill_rate,
                    "mutants_killed": audit_cert.mutants_killed,
                    "mutants_total": audit_cert.mutants_total,
                    "dual_mode_replay_hash": audit_cert.dual_mode_replay_hash,
                    "failure_reasons": list(audit_cert.failure_reasons),
                    "elapsed_ms": audit_cert.elapsed_ms,
                    "integrity_verified": cert_verified,
                }
                if audit_cert is not None
                else None,
                "verifiable_pass_rate": evo_rep.get("verifiable_pass_rate"),
                "ood_scale_pass_rate": evo_rep.get("ood_scale_pass_rate"),
                "human_metrics": evo_rep.get("human_metrics"),
                "baseline_metrics": evo_rep.get("baseline_metrics"),
                "candidate_metrics": evo_rep.get("candidate_metrics"),
                "fail_reasons": list(evo_rep.get("fail_reasons", ())),
                "loop_breaker": {
                    "status": lb_action.status,
                    "consecutive_repeats": lb_action.consecutive_repeats,
                    "next_seed": lb_action.next_seed,
                    "message": lb_action.message,
                },
                "aci": bot.aci_calibrator.summary(base_tau=float(bot.sim_threshold))
                if getattr(bot, "aci_calibrator", None) is not None
                else None,
                "elapsed_s": round(time.perf_counter() - t0, 2),
            }
            mode = _append_receipt(self.receipts_path, receipt)
            receipt["receipt_path"] = str(self.receipts_path)
            receipt["receipt_mode"] = mode
            return receipt

    @classmethod
    def run_dry_copy(
        cls,
        logs_dir: str | Path = "logs",
        *,
        device: str = "cuda",
        seed: int = 42,
        n_practice: int = 8,
        n_eval: int = 8,
        synth_backend: Any | None = None,
        enable_gap_synthesis: bool = True,
    ) -> dict[str, Any]:
        """Run a full sleep cycle on an isolated temp copy of live logs (zero live mutation)."""
        from discord_lab import DualBackendLabBot

        src_dir = Path(logs_dir)
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            for fn in (
                "helion_lab_state.pt",
                "helion_lab_corrections.jsonl",
                "novus_evolution.jsonl",
                "novus_synthesized_skills.json",
                "novus_induced_skills.json",
                "novus_induction_queue.json",
                "novus_aci_state.json",
                "novus_salience.json",
                "novus_practice_buffer.jsonl",
                "novus_gap_buffer.jsonl",
                "novus_loop_breaker.json",
            ):
                src = src_dir / fn
                if src.exists():
                    shutil.copy2(src, tdp / fn)
            for gp in sorted(src_dir.glob("novus_gen_*.pt")):
                shutil.copy2(gp, tdp / gp.name)

            eff_dev = device if (device == "cpu" or torch.cuda.is_available()) else "cpu"
            bot = DualBackendLabBot(
                backend="path_b",
                key_encoder="neural_rsi",
                device=eff_dev,
                gen_dir=tdp,
                corrections_log_path=tdp / "helion_lab_corrections.jsonl",
                evolution_log_path=tdp / "novus_evolution.jsonl",
                practice_buffer_path=tdp / "novus_practice_buffer.jsonl",
                salience_path=tdp / "novus_salience.json",
                synthesized_skills_path=tdp / "novus_synthesized_skills.json",
            )
            sp = tdp / "helion_lab_state.pt"
            if sp.exists():
                bot.load_snapshot(sp)
            cycle = cls(
                gap_tracker=AbstainGapTracker(tdp / "novus_gap_buffer.jsonl"),
                loop_breaker=EvolutionLoopBreaker(tdp / "novus_loop_breaker.json"),
                receipts_path=tdp / "novus_sleep_receipts.jsonl",
            )
            rep = cycle.run(
                bot,
                n_practice=n_practice,
                n_eval=n_eval,
                seed=seed,
                synth_backend=synth_backend,
                enable_gap_synthesis=enable_gap_synthesis,
            )
            rep["dry_run"] = True
            return rep


def main() -> None:
    parser = argparse.ArgumentParser(description="Novus Phase 7 Unified Wake/Sleep RSI Cycle")
    parser.add_argument("--dry-run", action="store_true", help="Run isolated temp-copy sleep cycle (zero live mutation)")
    parser.add_argument("--logs-dir", default="logs")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-practice", type=int, default=8)
    parser.add_argument("--no-gap-synthesis", action="store_true")
    args = parser.parse_args()

    if args.dry_run:
        rep = NovusSleepCycle.run_dry_copy(
            args.logs_dir,
            device=args.device,
            seed=args.seed,
            n_practice=args.n_practice,
            enable_gap_synthesis=(not args.no_gap_synthesis),
        )
        print(json.dumps(rep, indent=2))
        return

    raise SystemExit("Pass --dry-run for safe CLI execution; live sleep runs via #helion-lab !sleep.")


if __name__ == "__main__":
    main()
