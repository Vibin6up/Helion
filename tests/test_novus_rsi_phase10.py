"""Phase 10 proof tests: Autonomous Spec-Free Gap-to-Induction During !sleep.

All tests run strictly inside tempfile.TemporaryDirectory(); live logs/novus_gen_1..9.pt
and live logs/ are NEVER mutated.
"""

from __future__ import annotations

import json
import os
import shutil
import stat
import tempfile
import unittest
from pathlib import Path
from typing import Any

import torch

from discord_lab import CommandHandler, DualBackendLabBot, LiveBotConfig
from helion.novus_auto_induction import (
    AnchorEvidenceGate,
    AutoInductionEngine,
    DimensionalHypothesisSynthesizer,
    InductionQueueStore,
    UnitSignatureExtractor,
)
from helion.novus_cross_anchor import (
    CompositionalAnchorProver,
    recertify_legacy_skills,
)
from helion.novus_gap_discovery import AbstainGapTracker
from helion.novus_skill_induction import (
    formula_to_compute_source,
    load_induced_skills,
)
from helion.novus_skill_modules import build_default_skill_registry
from helion.novus_skill_synth import load_synthesized_skills
from helion.novus_supervisor import NovusSupervisor, SupervisorPolicy


def _sha12_state(path: Path) -> str:
    d = torch.load(path, map_location="cpu", weights_only=False)
    return str(d["state_sha256"])[:12]


class _MockPhase10Bot:
    def __init__(self, queue_path: Path) -> None:
        self.backend = "path_b"
        self.key_encoder_name = "neural_rsi"
        self.current_gen = 9
        self.induction_queue_path = queue_path
        self.recert_calls = 0

    def anchor_proposal(self, proposal_id: str, operands: dict[str, float], expected: float, added_by: str = "") -> dict[str, Any]:
        return InductionQueueStore(self.induction_queue_path).add_teacher_anchor(
            proposal_id, operands, expected, added_by=added_by
        )

    def recertify_skills(self) -> dict[str, Any]:
        self.recert_calls += 1
        return {
            "upgraded": [
                {
                    "skill_id": "skill_kinetic_energy",
                    "mutants_killed": 10,
                    "mutants_total": 10,
                    "dual_mode_replay_hash": "a" * 64,
                }
            ],
            "skipped": ["skill_heat_capacity"],
            "failed": [],
            "weight_drift": 0.0,
        }

    def gaps_summary(self) -> str:
        pending = InductionQueueStore(self.induction_queue_path).list_pending()
        q_labels = ", ".join(
            f"{p['proposal_id']}({p['signature_key']}, {len(p.get('anchors', []))}/2, {p['status']})"
            for p in pending
        )
        return f"Gaps: unresolved=`3` | clusters=`1` (outside_cone=`1`) | queue=[{q_labels}]"


class TestNovusRSIPhase10(unittest.TestCase):
    def _make_temp_gen9_bot(self, td_p: Path) -> DualBackendLabBot:
        src_gen9 = Path("logs/novus_gen_9.pt")
        if not src_gen9.exists():
            self.skipTest("live logs/novus_gen_9.pt not present")
        for name in (
            "helion_lab_state.pt",
            "helion_lab_corrections.jsonl",
            "novus_evolution.jsonl",
            "novus_gen_9.pt",
            "novus_synthesized_skills.json",
            "novus_induced_skills.json",
            "novus_aci_state.json",
            "novus_salience.json",
            "novus_practice_buffer.jsonl",
        ):
            src = Path("logs") / name
            if src.exists():
                shutil.copy2(src, td_p / name)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        bot = DualBackendLabBot(
            backend="path_b",
            key_encoder="neural_rsi",
            device=device,
            gen_dir=td_p,
            corrections_log_path=td_p / "helion_lab_corrections.jsonl",
            evolution_log_path=td_p / "novus_evolution.jsonl",
            practice_buffer_path=td_p / "novus_practice_buffer.jsonl",
            salience_path=td_p / "novus_salience.json",
            synthesized_skills_path=td_p / "novus_synthesized_skills.json",
        )
        bot.load_snapshot(td_p / "helion_lab_state.pt")
        return bot

    def test_01_auto_induction_quarantine_and_wrong_prefactor_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            q_path = Path(td) / "novus_induction_queue.json"
            eng = AutoInductionEngine(queue_store=InductionQueueStore(q_path))

            # 1. Unanchored ambiguous cluster (kg, m/s -> J) quarantines cleanly as AWAITING_ANCHOR (0.0 drift)
            ke_queries = [
                "What is the energy in joules of a 2 kg mass moving at 3 m/s?",
                "What is the energy in joules of a 4 kg object moving at 5 m/s?",
                "Calculate the energy in J of a 6 kg body moving at 2 m/s?",
            ]
            res_q = eng.run_on_cluster(ke_queries, cluster_coherence=0.91, task_signatures=("s1", "s2", "s3"))
            self.assertEqual(res_q["decision"], "AWAITING_ANCHOR", msg=str(res_q))
            self.assertEqual(res_q["classification"], "UNANCHORED")
            self.assertEqual(res_q["weight_drift"], 0.0)
            self.assertIsNone(res_q["module"])
            self.assertTrue(q_path.exists())
            self.assertEqual(oct(stat.S_IMODE(os.stat(q_path).st_mode)), "0o600")
            stored = InductionQueueStore(q_path).list_pending()
            self.assertEqual(len(stored), 1)
            self.assertEqual(stored[0]["status"], "AWAITING_ANCHOR")

            # 2. Inconsistent unit cluster is rejected before synthesis
            mixed_queries = [
                "What is the energy in joules of a 2 kg mass moving at 3 m/s?",
                "What is the pressure in Pa of a 10 N force over 2 m^2?",
                "What is the current in amperes for 12 V across 4 ohm?",
            ]
            res_bad_u = eng.run_on_cluster(mixed_queries, cluster_coherence=0.90)
            self.assertEqual(res_bad_u["decision"], "REJECTED")
            self.assertIn("INCONSISTENT_UNIT_CLUSTER", res_bad_u["fail_reasons"])

            # 3. Wrong-prefactor formula (m * v**2 vs 0.5 * m * v**2) is rejected 100% against teacher anchors
            wrong_src = formula_to_compute_source("m * v ** 2", ["m", "v"])
            true_anchors = [
                {"operands": {"m": 2.0, "v": 3.0}, "expected": 9.0},
                {"operands": {"m": 4.0, "v": 5.0}, "expected": 50.0},
            ]
            ag_wrong = AnchorEvidenceGate().verify(wrong_src, true_anchors, anchor_source="TEACHER_ANCHORED")
            self.assertFalse(ag_wrong.passed)
            self.assertEqual(ag_wrong.classification, "ANCHOR_MISMATCH")

            # 4. Exact dimensional monomial solver emits exact m * g * h and (v**2 / r) * t / 1000
            ext = UnitSignatureExtractor()
            sig_gpe, st_gpe = ext.extract_from_cluster(
                [
                    "What is the gravitational potential energy in joules of a 2 kg mass at 5 m height with 10 m/s^2?",
                    "Find gravitational potential energy in joules for a 4 kg object raised 3 m under 9.8 m/s^2.",
                    "Calculate gravitational potential energy in J for a 5 kg mass at 8 m elevation with 9.8 m/s^2.",
                ],
                cluster_coherence=0.94,
            )
            self.assertEqual(st_gpe, "ok")
            assert sig_gpe is not None
            hyps = DimensionalHypothesisSynthesizer().synthesize(sig_gpe)
            self.assertTrue(any(h.formula == "m * g * h" for h in hyps), msg=str(hyps))

    def test_02_compositional_self_anchoring_ohmic_energy(self) -> None:
        src_synth = Path("logs/novus_synthesized_skills.json")
        if not src_synth.exists():
            self.skipTest("live logs/novus_synthesized_skills.json not present")

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            syn_copy = tdp / "novus_synthesized_skills.json"
            shutil.copy2(src_synth, syn_copy)
            reg = build_default_skill_registry()
            reg.load_synthesized(syn_copy, require_ood_pass=True)

            # Re-certify skill_ohm_power inside temp copy so only certified skills act as anchors
            rc = recertify_legacy_skills(reg, synth_store_path=syn_copy, seed=42)
            self.assertEqual(rc["weight_drift"], 0.0)
            self.assertTrue(any(u["skill_id"] == "skill_ohm_power" for u in rc["upgraded"]), msg=str(rc))

            # Derive independent numerical anchors for skill_ohmic_energy directly from skill_ohm_power -> skill_power_energy
            oe_src = formula_to_compute_source("(v ** 2 / r) * t / 1000.0", ["v", "r", "t"])
            prover = CompositionalAnchorProver(reg, require_audit_cert=True, rtol=1e-9)
            comp = prover.derive_anchors(
                "skill_ohmic_energy",
                {"v": "V", "r": "ohm", "t": "h"},
                "kWh",
                candidate_source=oe_src,
                n_probes=3,
                seed=42,
            )
            self.assertTrue(comp.passed, msg=str(comp.to_dict()))
            self.assertEqual(comp.source, "COMPOSITIONALLY_ANCHORED")
            self.assertEqual(comp.chain_skill_ids, ("skill_ohm_power", "skill_power_energy"))
            self.assertGreaterEqual(len(comp.anchors), 3)
            self.assertLessEqual(comp.max_rel_err, 1e-9)

            # Full 6-gate autonomous induction using compositionally derived anchors
            q_path = tdp / "novus_induction_queue.json"
            res = AutoInductionEngine(queue_store=InductionQueueStore(q_path)).run_on_cluster(
                [
                    "What is the ohmic energy in kWh for 24 V across 6 ohm for 5 h?",
                    "Compute energy in kWh for 12 V across 4 ohm for 2 h.",
                    "Calculate energy in kWh for 30 V across 10 ohm for 3 h.",
                ],
                cluster_coherence=0.92,
                skill_registry=reg,
                seed=42,
            )
            self.assertEqual(res["decision"], "CERTIFIED", msg=str(res))
            self.assertEqual(res["anchor_source"], "COMPOSITIONALLY_ANCHORED")
            self.assertEqual(res["mutation_kill_rate"], 1.0)
            self.assertEqual(res["mutants_killed"], 10)
            self.assertEqual(len(res["dual_mode_replay_hash"]), 64)

    def test_03_recertify_legacy_skills_zero_drift(self) -> None:
        live_ind = Path("logs/novus_induced_skills.json")
        live_syn = Path("logs/novus_synthesized_skills.json")
        if not live_ind.exists() or not live_syn.exists():
            self.skipTest("live skill stores not present")
        sha_ind_before = live_ind.read_bytes()
        sha_syn_before = live_syn.read_bytes()

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            ind_copy = tdp / "novus_induced_skills.json"
            syn_copy = tdp / "novus_synthesized_skills.json"
            shutil.copy2(live_ind, ind_copy)
            shutil.copy2(live_syn, syn_copy)

            reg = build_default_skill_registry()
            reg.load_synthesized(syn_copy, require_ood_pass=True)
            reg.load_induced(ind_copy, require_ood_pass=True, require_audit_cert=True)

            rep = recertify_legacy_skills(reg, synth_store_path=syn_copy, induced_store_path=ind_copy, seed=42)
            self.assertEqual(rep["weight_drift"], 0.0)
            self.assertEqual(rep["failed"], [], msg=str(rep))
            up_ids = {u["skill_id"] for u in rep["upgraded"]}
            self.assertIn("skill_kinetic_energy", up_ids, msg=str(rep))

            # Verify persisted 0o600 upgraded certificates reload cleanly with live 10/10 + 64-hex hash
            self.assertEqual(oct(stat.S_IMODE(os.stat(ind_copy).st_mode)), "0o600")
            self.assertEqual(oct(stat.S_IMODE(os.stat(syn_copy).st_mode)), "0o600")
            reloaded_ind = load_induced_skills(ind_copy, require_audit_cert=True)
            ke_mod = next(m for m in reloaded_ind if m.fact_id == "skill_kinetic_energy")
            cert = ke_mod.audit_certificate
            assert cert is not None
            self.assertEqual(cert["mutants_killed"], 10)
            self.assertEqual(cert["mutants_total"], 10)
            self.assertEqual(cert["mutation_kill_rate"], 1.0)
            self.assertEqual(len(cert["dual_mode_replay_hash"]), 64)
            self.assertTrue(all(m.audit_certificate is not None for m in load_synthesized_skills(syn_copy, require_audit_cert=True)))

            # Re-running recertify_legacy_skills is strictly idempotent
            rep2 = recertify_legacy_skills(reg, synth_store_path=syn_copy, induced_store_path=ind_copy, seed=42)
            self.assertEqual(rep2["upgraded"], [])
            self.assertIn("skill_kinetic_energy", rep2["skipped"])

        self.assertEqual(live_ind.read_bytes(), sha_ind_before)
        self.assertEqual(live_syn.read_bytes(), sha_syn_before)

    def test_04_end_to_end_sleep_autonomous_gap_to_induction_gen9_to_gen10(self) -> None:
        live_gen9 = Path("logs/novus_gen_9.pt")
        if not live_gen9.exists():
            self.skipTest("live logs/novus_gen_9.pt not present")
        sha_before = _sha12_state(live_gen9)

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            bot = self._make_temp_gen9_bot(tdp)
            self.assertEqual(bot.current_gen, 9)
            assert bot.neural_projector is not None
            s9 = bot.neural_projector.state_sha256()

            # 1. Record 3 coherent uncataloged gravitational potential energy gaps (sanitized SI metadata only!)
            tracker = AbstainGapTracker(bot.gap_buffer_path)
            gap_qs = [
                "What is the gravitational potential energy in joules of a 2 kg mass at 5 m height with 10 m/s^2?",
                "Find the gravitational potential energy in joules for a 4 kg object raised 3 m under 9.8 m/s^2.",
                "Calculate gravitational potential energy in J for a 5 kg mass at 8 m elevation with 9.8 m/s^2.",
            ]
            dev = next(bot.neural_projector.parameters()).device
            with torch.no_grad():
                for q in gap_qs:
                    qv = bot.neural_projector(bot._encode_base_key_tensor(q).to(dev, dtype=torch.float32).unsqueeze(0))[0]
                    tracker.record_gap(q, qv, domain="live_ask", nearest_slot_id="skill_heat_capacity", nearest_slot_cos=0.58)

            # Verify zero raw private words stored in gap buffer
            raw_gap = bot.gap_buffer_path.read_text(encoding="utf-8").lower()
            self.assertNotIn("gravitational", raw_gap)
            self.assertNotIn("elevation", raw_gap)

            # 2. First !sleep MUST quarantine as AWAITING_ANCHOR with exact 0.0 weight drift
            rep_q = bot.run_sleep_cycle(dry_run=False, seed=42, n_practice=8)
            self.assertEqual(rep_q["decision"], "AWAITING_ANCHOR", msg=str(rep_q))
            self.assertEqual(bot.current_gen, 9)
            self.assertEqual(bot.neural_projector.state_sha256(), s9)
            self.assertEqual(rep_q["candidate_metrics"]["base_nll_drift"], 0.0)
            self.assertTrue(bot.induction_queue_path.exists())
            self.assertEqual(oct(stat.S_IMODE(os.stat(bot.induction_queue_path).st_mode)), "0o600")
            q_items = InductionQueueStore(bot.induction_queue_path).list_pending()
            self.assertEqual(len(q_items), 1)
            pid = q_items[0]["proposal_id"]

            # 3. Teacher supplies 2 independent anchors -> READY_FOR_SLEEP
            e1 = bot.anchor_proposal(pid, {"m": 2.0, "g": 10.0, "h": 5.0}, 100.0, added_by="owner")
            self.assertEqual(e1["status"], "AWAITING_ANCHOR")
            e2 = bot.anchor_proposal(pid, {"m": 3.0, "g": 9.8, "h": 4.0}, 117.6, added_by="owner")
            self.assertEqual(e2["status"], "READY_FOR_SLEEP")

            # 4. Second !sleep autonomously induces, certifies (10/10 mutants, 64-hex dual_O_hash), and promotes gen_9 -> gen_10
            rep_p = bot.run_sleep_cycle(dry_run=False, seed=42, n_practice=8)
            self.assertEqual(rep_p["decision"], "PROMOTED", msg=str(rep_p))
            self.assertEqual(rep_p["from_gen"], 9)
            self.assertEqual(rep_p["to_gen"], 10)
            self.assertEqual(rep_p["verifiable_pass_rate"]["cand"], 1.0, msg=str(rep_p))
            self.assertEqual(rep_p["ood_scale_pass_rate"], 1.0, msg=str(rep_p))
            self.assertEqual(rep_p["human_metrics"]["cand"]["heldout_top1"], 1.0, msg=str(rep_p))
            self.assertGreaterEqual(rep_p["candidate_metrics"]["distractor_abstain_rate"], 0.92, msg=str(rep_p))
            self.assertEqual(rep_p["candidate_metrics"]["base_nll_drift"], 0.0)
            cert = rep_p["audit_certificate"]
            assert cert is not None
            self.assertEqual(cert["mutants_killed"], 10)
            self.assertEqual(cert["mutants_total"], 10)
            self.assertEqual(len(cert["dual_mode_replay_hash"]), 64)
            self.assertTrue((tdp / "novus_gen_10.pt").exists())
            self.assertEqual(oct(stat.S_IMODE(os.stat(tdp / "novus_gen_10.pt").st_mode)), "0o600")

            # 5. Conversational natural-language query routes purely via neural_rsi -> 294 J; OOD fails closed
            q_conv = "What is the gravitational potential energy in joules of a 3 kg mass at 10 m height with 9.8 m/s^2?"
            ans = bot.query(q_conv)
            self.assertEqual(ans["action"], "answered", msg=str(ans))
            self.assertEqual(ans["fact_id"], "skill_gravitational_pe", msg=str(ans))
            self.assertEqual(ans["reply"], "294 J", msg=str(ans))

            ans_ood = bot.query("What is the gravitational potential energy of a 3 kg mass at 300 K?")
            self.assertEqual(ans_ood["action"], "abstain_ood", msg=str(ans_ood))

        # 6. Rollback sub-check on fresh temp copy of live gen_9: corrupted labels -> exact 0.0 SHA drift
        with tempfile.TemporaryDirectory() as td_rb:
            tdp_rb = Path(td_rb)
            bot_rb = self._make_temp_gen9_bot(tdp_rb)
            assert bot_rb.neural_projector is not None
            s9_rb = bot_rb.neural_projector.state_sha256()
            qs_rb = InductionQueueStore(bot_rb.induction_queue_path)
            qs_rb.upsert_proposal(
                proposal_id="skill_gravitational_pe",
                spec_id="skill_gravitational_pe",
                formula="m * g * h",
                input_units={"m": "kg", "g": "m/s^2", "h": "m"},
                output_unit="J",
                signature_key="(kg,m,m/s^2)->J",
                display_label="gravitational potential energy",
            )
            bot_rb.anchor_proposal("skill_gravitational_pe", {"m": 2.0, "g": 10.0, "h": 5.0}, 100.0, added_by="owner")
            bot_rb.anchor_proposal("skill_gravitational_pe", {"m": 3.0, "g": 9.8, "h": 4.0}, 117.6, added_by="owner")
            bad_pairs = [
                ("dummy alpha", bot_rb._encode_base_key_tensor("dummy alpha"), "skill_clock_modulo"),
                ("dummy beta", bot_rb._encode_base_key_tensor("dummy beta"), "skill_binary_storage"),
            ]
            from helion.novus_sleep_cycle import NovusSleepCycle

            rep_rb = NovusSleepCycle(receipts_path=bot_rb.sleep_receipts_path).run(
                bot_rb,
                n_practice=8,
                n_eval=8,
                seed=42,
                extra_train_pairs=bad_pairs,
            )
            self.assertEqual(rep_rb["decision"], "ROLLED_BACK", msg=str(rep_rb))
            self.assertEqual(bot_rb.current_gen, 9)
            self.assertEqual(bot_rb.neural_projector.state_sha256(), s9_rb)
            self.assertFalse((tdp_rb / "novus_gen_10.pt").exists())
            self.assertIsNone(bot_rb.skill_registry.lookup("skill_gravitational_pe"))

        self.assertEqual(_sha12_state(live_gen9), sha_before)

    def test_05_supervisor_detects_induction_queue_tamper(self) -> None:
        live_gen9 = Path("logs/novus_gen_9.pt")
        if not live_gen9.exists():
            self.skipTest("live logs/novus_gen_9.pt not present")

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            shutil.copy2(live_gen9, tdp / "novus_gen_9.pt")
            q_path = tdp / "novus_induction_queue.json"
            store = InductionQueueStore(q_path)
            store.upsert_proposal(
                proposal_id="skill_gravitational_pe",
                spec_id="skill_gravitational_pe",
                formula="m * g * h",
                input_units={"m": "kg", "g": "m/s^2", "h": "m"},
                output_unit="J",
                signature_key="(kg,m,m/s^2)->J",
            )

            class _FakeBot:
                gen_dir = tdp
                synthesized_skills_path = tdp / "novus_synthesized_skills.json"
                induced_skills_path = tdp / "novus_induced_skills.json"
                induction_queue_path = q_path

            policy = SupervisorPolicy(require_restart_reverify=True)
            rp = tdp / "novus_supervisor_receipt.json"
            lp = tdp / ".novus_supervisor.lock"
            sha0 = _sha12_state(tdp / "novus_gen_9.pt")

            # Seed baseline receipt hashes cleanly
            sup1 = NovusSupervisor(policy=policy, receipt_path=rp, lock_path=lp)
            r_ok = sup1.run_cycle(_FakeBot(), None, cycle_fn=lambda: {"decision": "PROMOTED"})
            self.assertEqual(r_ok["supervisor_status"], "HEALTHY")

            # Externally tamper induction queue JSON -> restart re-verify halts with TAMPER_DETECTED
            d = json.loads(q_path.read_text(encoding="utf-8"))
            d["proposals"][0]["formula"] = "999.0 * m * g * h"
            q_path.write_text(json.dumps(d), encoding="utf-8")

            sup2 = NovusSupervisor(policy=policy, receipt_path=rp, lock_path=lp)
            r_tamper = sup2.run_cycle(_FakeBot(), None, cycle_fn=lambda: {"decision": "PROMOTED"})
            self.assertEqual(r_tamper["supervisor_status"], "TAMPER_DETECTED")
            self.assertTrue(r_tamper["halted"])
            self.assertTrue(any("novus_induction_queue.json" in x for x in r_tamper["tamper_reasons"]))
            self.assertEqual(_sha12_state(tdp / "novus_gen_9.pt"), sha0)

    def test_06_discord_anchor_recertify_gaps_guards(self) -> None:
        cfg = LiveBotConfig(
            token="placeholder-tok",
            channel_id=42,
            owner_user_id=1,
            trusted_teacher_ids=frozenset({2}),
        )
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            qp = tdp / "novus_induction_queue.json"
            InductionQueueStore(qp).upsert_proposal(
                proposal_id="skill_gravitational_pe",
                spec_id="skill_gravitational_pe",
                formula="m * g * h",
                input_units={"m": "kg", "g": "m/s^2", "h": "m"},
                output_unit="J",
                signature_key="(kg,m,m/s^2)->J",
            )
            mock_bot = _MockPhase10Bot(qp)
            handler = CommandHandler(mock_bot, cfg, snapshot_path=tdp / "snap.pt", session_log_path=tdp / "sess.jsonl")

            # PUBLIC denied on !anchor & !recertify
            self.assertIn("Denied", handler.handle_message(42, 999, "!anchor skill_gravitational_pe | m=2,g=10,h=5 => 100") or "")
            self.assertIn("Denied", handler.handle_message(42, 999, "!recertify") or "")
            # TRUSTED_TEACHER denied on OWNER-only !recertify, allowed on !anchor & !gaps
            self.assertIn("OWNER-only", handler.handle_message(42, 2, "!recertify") or "")
            ra1 = handler.handle_message(42, 2, "!anchor skill_gravitational_pe | m=2,g=10,h=5 => 100") or ""
            self.assertIn("anchors=`1/2`", ra1)
            self.assertIn("AWAITING_ANCHOR", ra1)
            rg = handler.handle_message(42, 2, "!gaps") or ""
            self.assertIn("skill_gravitational_pe", rg)
            self.assertIn("1/2", rg)

            ra2 = handler.handle_message(42, 1, "!anchor skill_gravitational_pe | m=3,g=10,h=4 => 120") or ""
            self.assertIn("anchors=`2/2`", ra2)
            self.assertIn("READY_FOR_SLEEP", ra2)

            rr = handler.handle_message(42, 1, "!recertify") or ""
            self.assertIn("upgraded=`1`", rr)
            self.assertIn("skill_kinetic_energy", rr)
            self.assertIn("mut=`10/10`", rr)
            self.assertIn("drift=`0.00e+00`", rr)
            self.assertEqual(mock_bot.recert_calls, 1)


if __name__ == "__main__":
    unittest.main()
