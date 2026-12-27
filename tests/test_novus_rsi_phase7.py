"""Phase 7 proof tests: Geometric Gap Discovery, Fresh-Context Adversarial Audit,
EvolutionLoopBreaker, and Unified Wake/Sleep RSI Cycles.

All tests run strictly inside tempfile.TemporaryDirectory(); live logs/novus_gen_6.pt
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

import numpy as np
import torch

from discord_lab import CommandHandler, DualBackendLabBot, LiveBotConfig
from helion.control_plane import TrustTier
from helion.novus_adversarial_audit import (
    EvolutionLoopBreaker,
    IndependentSkillAuditor,
    verify_certificate_integrity,
)
from helion.novus_gap_discovery import (
    AbstainGapTracker,
    AutonomousCurriculumEngine,
    FrontierSkillCatalog,
    GeometricGapClusterer,
)
from helion.novus_skill_modules import build_default_skill_registry
from helion.novus_skill_synth import (
    MockSynthesizerBackend,
    SynthesizedSkillModule,
    SynthesisVerifiableDomain,
    get_skill_spec,
    load_synthesized_skills,
    save_synthesized_skills,
)
from helion.novus_sleep_cycle import NovusSleepCycle


def _sha12_state(path: Path) -> str:
    d = torch.load(path, map_location="cpu", weights_only=False)
    return str(d["state_sha256"])[:12]


class _MockPhase7Bot:
    def __init__(self) -> None:
        self.backend = "path_b"
        self.key_encoder_name = "neural_rsi"
        self.current_gen = 6
        self.live_sleep_calls = 0
        self.dry_sleep_calls = 0
        self.should_rollback = False

    def gaps_summary(self) -> str:
        return "Gaps: unresolved=`3` | clusters=`1` (outside_cone=`1`) | unmastered=`4` | next_proposal=`skill_heat_capacity` (cluster=3, coh=0.92, cos=0.71)"

    def run_sleep_cycle(self, *, dry_run: bool = False, **_: Any) -> dict[str, Any]:
        if dry_run:
            self.dry_sleep_calls += 1
            return {
                "decision": "PROMOTED",
                "from_gen": 6,
                "to_gen": 7,
                "gap_proposal": "skill_heat_capacity",
                "synth_status": "promoted",
                "verifiable_pass_rate": {"base": 0.92, "cand": 1.0},
                "baseline_metrics": {"heldout_top1": 0.92},
                "candidate_metrics": {"heldout_top1": 1.0, "distractor_abstain_rate": 1.0, "base_nll_drift": 0.0},
                "ood_scale_pass_rate": 1.0,
                "loop_breaker": {"status": "CONTINUE"},
            }
        self.live_sleep_calls += 1
        if self.should_rollback:
            return {
                "decision": "ROLLED_BACK",
                "from_gen": 6,
                "to_gen": 6,
                "gap_proposal": "skill_heat_capacity",
                "synth_status": "audit_rejected:cone_collision",
                "fail_reasons": ["ver_regressed"],
                "loop_breaker": {"status": "RESET_SEED"},
            }
        return {
            "decision": "PROMOTED",
            "from_gen": 6,
            "to_gen": 7,
            "gap_proposal": "skill_heat_capacity",
            "synth_status": "promoted",
            "verifiable_pass_rate": {"base": 0.92, "cand": 1.0},
            "baseline_metrics": {"heldout_top1": 0.92},
            "candidate_metrics": {"heldout_top1": 1.0, "distractor_abstain_rate": 1.0, "base_nll_drift": 0.0},
            "ood_scale_pass_rate": 1.0,
            "loop_breaker": {"status": "CONTINUE"},
        }


class TestNovusRSIPhase7(unittest.TestCase):
    def _make_temp_gen6_bot(self, td_p: Path) -> DualBackendLabBot:
        src_gen6 = Path("logs/novus_gen_6.pt")
        if not src_gen6.exists():
            self.skipTest("live logs/novus_gen_6.pt not present")
        for name in (
            "helion_lab_state.pt",
            "helion_lab_corrections.jsonl",
            "novus_evolution.jsonl",
            "novus_gen_6.pt",
            "novus_synthesized_skills.json",
            "novus_salience.json",
            "novus_practice_buffer.jsonl",
        ):
            src = Path("logs") / name
            if src.exists():
                shutil.copy2(src, td_p / name)
        # Isolate temp gen_6 state to pre-gen_7 (before skill_heat_capacity was promoted live)
        syn_tmp = td_p / "novus_synthesized_skills.json"
        if syn_tmp.exists():
            syn_d = json.loads(syn_tmp.read_text(encoding="utf-8"))
            syn_d["skills"] = [s for s in syn_d.get("skills", []) if s.get("spec_id") != "skill_heat_capacity"]
            syn_tmp.write_text(json.dumps(syn_d, indent=2) + "\n", encoding="utf-8")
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
        for post_fid in ("skill_heat_capacity", "skill_kinetic_energy"):
            if post_fid in bot._records:
                bot.forget(post_fid)
                bot._base_keys.pop(post_fid, None)
        bot._recalibrate_neural_threshold()
        bot.snapshot(td_p / "helion_lab_state.pt")
        return bot

    def test_01_geometric_gap_discovery_and_curriculum(self) -> None:
        # 1. Verify all 5 frontier specs (incl. skill_rc_time_constant & skill_heat_capacity) have disjoint templates
        cat = FrontierSkillCatalog()
        specs = cat.all_specs()
        for sid in ("skill_compound_growth", "skill_ohm_power", "skill_bandwidth_transfer", "skill_rc_time_constant", "skill_heat_capacity"):
            self.assertIn(sid, specs)
        SynthesisVerifiableDomain(list(specs.keys()))  # asserts 0 train/eval template overlap

        # 2. Bounded 0o600 ring buffer + sanitized task signatures (never raw query text)
        with tempfile.TemporaryDirectory() as td:
            gp = Path(td) / "novus_gap_buffer.jsonl"
            tracker = AbstainGapTracker(gp, max_entries=6)
            rng = np.random.default_rng(7)
            for i in range(10):
                v = np.zeros(64, dtype=np.float64)
                v[0] = 1.0
                v[1] = 0.05 * i
                tracker.record_gap(f"private_sample_query_{i}", v, domain="verifiable", nearest_slot_id="slot_a", nearest_slot_cos=0.30)
            self.assertEqual(oct(stat.S_IMODE(os.stat(gp).st_mode)), "0o600")
            self.assertEqual(tracker.count(), 6)  # ring-buffer cap enforced
            raw_text = gp.read_text(encoding="utf-8")
            self.assertNotIn("private_sample_query", raw_text)

            # 3. Pure spinor clustering: 0 false proposals on already-mastered cone, detects outside cone
            cl_engine = GeometricGapClusterer(min_cluster_size=2, coherence_threshold=0.70, mastered_cone_threshold=0.72)
            events = tracker.load_events()
            mastered_anchor = {"skill_existing": np.eye(64)[0]}
            c_inside = cl_engine.cluster(events, existing_skill_anchors=mastered_anchor)
            self.assertTrue(len(c_inside) == 1 and not c_inside[0].outside_existing_cones)

            far_anchor = {"skill_existing": np.eye(64)[10]}
            c_outside = cl_engine.cluster(events, existing_skill_anchors=far_anchor)
            self.assertTrue(len(c_outside) == 1 and c_outside[0].outside_existing_cones)
            self.assertGreaterEqual(c_outside[0].coherence, 0.70)

            # 4. AutonomousCurriculumEngine caps at 1 proposal/cycle via pure spinor cosine matching
            class _ToyBot:
                def __init__(self) -> None:
                    self.skill_registry = build_default_skill_registry()
                    self.neural_projector = None
                    self._records: dict[str, Any] = {}
                    self._base_keys: dict[str, Any] = {}
                    self._map = {
                        "skill_heat_capacity": torch.tensor(np.eye(64)[20], dtype=torch.float32),
                        "skill_rc_time_constant": torch.tensor(np.eye(64)[30], dtype=torch.float32),
                    }

                def _encode_base_key_tensor(self, txt: str) -> torch.Tensor:
                    low = txt.lower()
                    if "heat" in low or "joules" in low or "specific heat" in low:
                        return self._map["skill_heat_capacity"]
                    if "rc" in low or "capacitor" in low:
                        return self._map["skill_rc_time_constant"]
                    return torch.tensor(rng.normal(size=64), dtype=torch.float32)

            gp2 = Path(td) / "gap2.jsonl"
            tr2 = AbstainGapTracker(gp2, max_entries=64)
            base_h = np.eye(64)[20]
            for i in range(3):
                noisy = base_h + 0.05 * rng.normal(size=64)
                tr2.record_gap(f"q_{i}", noisy, domain="verifiable", nearest_slot_id="skill_other", nearest_slot_cos=0.20)
            curr = AutonomousCurriculumEngine(clusterer=cl_engine, match_threshold=0.35)
            prop = curr.propose_next_skill(_ToyBot(), tr2, existing_skill_anchors=far_anchor)
            self.assertIsNotNone(prop)
            assert prop is not None
            self.assertEqual(prop.spec_id, "skill_heat_capacity")
            self.assertEqual(curr.max_proposals_per_cycle, 1)

    def test_02_fresh_context_adversarial_auditor_and_hash_lock(self) -> None:
        auditor = IndependentSkillAuditor(max_allowed_anchor_cos=0.80)
        spec_heat = get_skill_spec("skill_heat_capacity")
        spec_rc = get_skill_spec("skill_rc_time_constant")

        # Clean valid skills certify cleanly in < 1s
        clean_heat = MockSynthesizerBackend("valid")._VALID_SRC["skill_heat_capacity"]
        cert_ok = auditor.audit(spec_heat, clean_heat, existing_anchors={"skill_other": np.eye(64)[0]}, candidate_anchor=np.eye(64)[5], seed=42)
        self.assertTrue(cert_ok.passed, msg=str(cert_ok))
        self.assertEqual(cert_ok.ood_5x_pass, 1.0)
        self.assertLess(cert_ok.elapsed_ms, 1000.0)
        ok_int, _ = verify_certificate_integrity(clean_heat, cert_ok)
        self.assertTrue(ok_int)

        clean_rc = MockSynthesizerBackend("valid")._VALID_SRC["skill_rc_time_constant"]
        cert_rc = auditor.audit(spec_rc, clean_rc, existing_anchors={"skill_other": np.eye(64)[0]}, candidate_anchor=np.eye(64)[6], seed=42)
        self.assertTrue(cert_rc.passed, msg=str(cert_rc))
        self.assertEqual(cert_rc.ood_5x_pass, 1.0)
        self.assertLess(cert_rc.elapsed_ms, 1000.0)

        # Defect 1: Edge-case NaN/non-finite crash on singular denominator
        nan_rc = (
            "import math\n"
            "def compute(operands):\n"
            "    if operands['r'] == 0 or operands['c'] == 0:\n"
            "        return float('nan')\n"
            "    return float(operands['v0'] * (1.0 - math.exp(-operands['t'] / (operands['r'] * operands['c']))))\n"
        )
        c_nan = auditor.audit(spec_rc, nan_rc, seed=42)
        self.assertFalse(c_nan.passed)
        self.assertTrue(any("singular_" in r for r in c_nan.failure_reasons), msg=str(c_nan))

        # Defect 2: Memorized lookup table covering only 1x-4x train cases (fails 5x-10x prime-seeded OOD)
        tr_ex = spec_heat.sample_cases("train", n=4, seed=42, scale=1)
        mem_src = MockSynthesizerBackend("memorized").propose(spec_heat, tr_ex)
        c_mem = auditor.audit(spec_heat, mem_src, seed=42)
        self.assertFalse(c_mem.passed)
        self.assertLess(c_mem.ood_5x_pass, 1.0)

        # Defect 3: Post-audit SHA-256 source tampering rejected on both verify and registry reload
        tampered_src = clean_heat + "# tampered\n"
        ok_t, reason_t = verify_certificate_integrity(tampered_src, cert_ok)
        self.assertFalse(ok_t)
        self.assertIn("source_sha256_mismatch", reason_t)
        with tempfile.TemporaryDirectory() as td:
            sp = Path(td) / "synth.json"
            mod_ok = SynthesizedSkillModule(spec=spec_heat, source_code=clean_heat, audit_certificate=cert_ok.to_dict())
            save_synthesized_skills(sp, [mod_ok])
            loaded = load_synthesized_skills(sp, require_audit_cert=True)
            self.assertEqual(len(loaded), 1)
            # Tamper stored source code on disk while keeping old certificate
            data = json.loads(sp.read_text(encoding="utf-8"))
            data["skills"][0]["source_code"] = tampered_src
            sp.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_synthesized_skills(sp, require_audit_cert=True)

        # Defect 4: Cone-colliding anchor rejected pre-promotion
        coll_vec = np.eye(64)[0] + 0.05 * np.eye(64)[1]
        c_col = auditor.audit(spec_heat, clean_heat, existing_anchors={"skill_power_energy": np.eye(64)[0]}, candidate_anchor=coll_vec, seed=42)
        self.assertFalse(c_col.passed)
        self.assertTrue(any("cone_collision" in r for r in c_col.failure_reasons), msg=str(c_col))

    def test_03_evolution_loop_breaker(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            lb_path = Path(td) / "novus_loop_breaker.json"
            lb = EvolutionLoopBreaker(lb_path, max_repeats=2, max_resets=1)
            a1 = lb.record_outcome("ROLLED_BACK", ["ver_regressed (top1 0.9->0.8)"], margin_score=0.20, current_seed=42)
            self.assertEqual(a1.status, "CONTINUE")
            a2 = lb.record_outcome("ROLLED_BACK", ["ver_regressed (top1 0.9->0.7)"], margin_score=0.18, current_seed=42)
            self.assertEqual(a2.status, "RESET_SEED")
            self.assertTrue(a2.clear_hypotheses)
            self.assertNotEqual(a2.next_seed, 42)
            # Same failure repeating after reset -> STALLED_NEEDS_HUMAN
            a3 = lb.record_outcome("ROLLED_BACK", ["ver_regressed (top1 0.9->0.7)"], margin_score=0.17, current_seed=a2.next_seed)
            self.assertEqual(a3.status, "STALLED_NEEDS_HUMAN")
            # Promotion resets cleanly
            a4 = lb.record_outcome("PROMOTED", [], margin_score=0.45, current_seed=a2.next_seed)
            self.assertEqual(a4.status, "CONTINUE")
            self.assertEqual(a4.consecutive_repeats, 0)
            self.assertEqual(oct(stat.S_IMODE(os.stat(lb_path).st_mode)), "0o600")

    def test_04_gen6_to_gen7_sleep_cycle_temp_copy_of_live(self) -> None:
        live_gen6 = Path("logs/novus_gen_6.pt")
        if not live_gen6.exists():
            self.skipTest("live logs/novus_gen_6.pt not present")
        sha_before = _sha12_state(live_gen6)

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            bot = self._make_temp_gen6_bot(tdp)
            self.assertEqual(bot.current_gen, 6)

            # Seed an unpinned low-salience transient slot to verify surgical hygiene check
            bot.teach("transient_note_x", "Temporary lab scratch note alpha-17.", trust_tier=TrustTier.OWNER, is_correction=False)
            slot = bot.salience_ledger.get_slot("transient_note_x")
            assert slot is not None
            slot.salience = 0.20
            slot.pinned = False
            bot.salience_ledger.save()

            # Record recurring spinor-space gaps for skill_heat_capacity (zero regex/keywords!)
            tracker = AbstainGapTracker(bot.gap_buffer_path, max_entries=256)
            spec_hc = get_skill_spec("skill_heat_capacity")
            dev = next(bot.neural_projector.parameters()).device
            for ex in spec_hc.sample_cases("train", n=3, seed=7, scale=1):
                with torch.no_grad():
                    qv = bot.neural_projector(
                        bot._encode_base_key_tensor(ex["question"]).to(device=dev, dtype=torch.float32).unsqueeze(0)
                    )[0]
                tracker.record_gap(ex["question"], qv, domain="verifiable", nearest_slot_id="skill_power_energy", nearest_slot_cos=0.58)

            cycle = NovusSleepCycle(
                gap_tracker=tracker,
                loop_breaker=EvolutionLoopBreaker(bot.loop_breaker_path),
                receipts_path=bot.sleep_receipts_path,
            )
            rep = cycle.run(
                bot,
                n_practice=8,
                seed=42,
                synth_backend=MockSynthesizerBackend("valid"),
                enable_gap_synthesis=True,
                optimizer_mode="metric_polar",
            )
            self.assertEqual(rep["decision"], "PROMOTED", msg=str(rep))
            self.assertEqual(rep["from_gen"], 6)
            self.assertEqual(rep["to_gen"], 7)
            self.assertEqual(rep["gap_proposal"], "skill_heat_capacity", msg=str(rep))
            self.assertEqual(rep["synth_status"], "promoted", msg=str(rep))
            self.assertIsNotNone(rep["audit_certificate"])
            self.assertTrue(rep["audit_certificate"]["passed"])
            self.assertTrue(rep["audit_certificate"]["integrity_verified"])
            self.assertEqual(rep["salience"]["pinned_mutations"], 0)
            self.assertLessEqual(rep["salience"]["max_keep_drift"], 1e-12)
            self.assertNotIn("transient_note_x", bot._records)
            self.assertEqual(rep["verifiable_pass_rate"]["cand"], 1.0, msg=str(rep))
            self.assertEqual(rep["ood_scale_pass_rate"], 1.0, msg=str(rep))
            self.assertEqual(rep["human_metrics"]["cand"]["heldout_top1"], 1.0, msg=str(rep))
            self.assertGreaterEqual(rep["candidate_metrics"]["distractor_abstain_rate"], 0.92, msg=str(rep))
            self.assertEqual(rep["candidate_metrics"]["base_nll_drift"], 0.0)
            self.assertEqual(oct(stat.S_IMODE(os.stat(bot.sleep_receipts_path).st_mode)), "0o600")
            gen7 = tdp / "novus_gen_7.pt"
            self.assertTrue(gen7.exists())
            self.assertEqual(oct(stat.S_IMODE(os.stat(gen7).st_mode)), "0o600")
            # Persisted skill store reloads cleanly with mandatory audit certificate check
            reloaded = load_synthesized_skills(bot.synthesized_skills_path, require_audit_cert=False)
            hc_mod = [m for m in reloaded if m.fact_id == "skill_heat_capacity"]
            self.assertEqual(len(hc_mod), 1)
            self.assertIsNotNone(hc_mod[0].audit_certificate)

        self.assertEqual(_sha12_state(live_gen6), sha_before)

    def test_05_sleep_cycle_anti_reward_hacking_rollback(self) -> None:
        live_gen6 = Path("logs/novus_gen_6.pt")
        if not live_gen6.exists():
            self.skipTest("live logs/novus_gen_6.pt not present")
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            bot = self._make_temp_gen6_bot(tdp)
            assert bot.neural_projector is not None
            sha_before = bot.neural_projector.state_sha256()

            # Register recurring gaps for skill_heat_capacity but feed a memorized lookup synthesizer
            tracker = AbstainGapTracker(bot.gap_buffer_path)
            spec_hc = get_skill_spec("skill_heat_capacity")
            dev = next(bot.neural_projector.parameters()).device
            for ex in spec_hc.sample_cases("train", n=3, seed=11, scale=1):
                with torch.no_grad():
                    qv = bot.neural_projector(
                        bot._encode_base_key_tensor(ex["question"]).to(device=dev, dtype=torch.float32).unsqueeze(0)
                    )[0]
                tracker.record_gap(ex["question"], qv, domain="verifiable", nearest_slot_id="skill_power_energy", nearest_slot_cos=0.58)

            # Force poisoned evolution labels so Gate 4 also rolls back with exact 0.0 SHA drift
            bad_pairs = [
                ("unrelated dummy question alpha", bot._encode_base_key_tensor("unrelated dummy question alpha"), "skill_clock_modulo"),
                ("unrelated dummy question beta", bot._encode_base_key_tensor("unrelated dummy question beta"), "skill_binary_storage"),
            ]
            cycle = NovusSleepCycle(
                gap_tracker=tracker,
                loop_breaker=EvolutionLoopBreaker(bot.loop_breaker_path),
                receipts_path=bot.sleep_receipts_path,
            )
            rep = cycle.run(
                bot,
                n_practice=8,
                seed=42,
                synth_backend=MockSynthesizerBackend("memorized"),
                enable_gap_synthesis=True,
                extra_train_pairs=bad_pairs,
            )
            # Memorized skill MUST be rejected before registration/persistence
            self.assertEqual(rep["synth_status"], "synthesis_failed", msg=str(rep))
            self.assertIsNone(bot.skill_registry.lookup("skill_heat_capacity"))
            # Corrupted evolution MUST roll back with exact 0.0 SHA drift
            self.assertEqual(rep["decision"], "ROLLED_BACK", msg=str(rep))
            self.assertEqual(bot.current_gen, 6)
            self.assertEqual(bot.neural_projector.state_sha256(), sha_before)
            self.assertFalse((tdp / "novus_gen_7.pt").exists())

    def test_06_discord_gaps_and_sleep_guards_and_dry_run(self) -> None:
        cfg = LiveBotConfig(
            token="placeholder-tok",
            channel_id=42,
            owner_user_id=1,
            trusted_teacher_ids=frozenset({2}),
        )
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            mock_bot = _MockPhase7Bot()
            handler = CommandHandler(mock_bot, cfg, snapshot_path=tdp / "snap.pt", session_log_path=tdp / "sess.jsonl")

            # PUBLIC denied for !gaps, !sleep dry, and !sleep
            self.assertIn("Denied", handler.handle_message(42, 999, "!gaps") or "")
            self.assertIn("Denied", handler.handle_message(42, 999, "!sleep dry") or "")
            self.assertIn("Denied", handler.handle_message(42, 999, "!sleep") or "")

            # TRUSTED_TEACHER allowed !gaps & !sleep dry, denied live !sleep
            rg = handler.handle_message(42, 2, "!gaps") or ""
            self.assertIn("skill_heat_capacity", rg)
            rd = handler.handle_message(42, 2, "!sleep dry") or ""
            self.assertIn("DRY-RUN Sleep", rd)
            self.assertIn("live checkpoint untouched", rd)
            self.assertEqual(mock_bot.dry_sleep_calls, 1)
            self.assertEqual(mock_bot.live_sleep_calls, 0)
            self.assertIn("OWNER-only", handler.handle_message(42, 2, "!sleep") or "")

            # OWNER live !sleep promotes & reports loop-breaker status
            rs = handler.handle_message(42, 1, "!sleep") or ""
            self.assertIn("PROMOTED `gen_6 -> gen_7`", rs)
            self.assertIn("skill_heat_capacity", rs)
            self.assertEqual(mock_bot.live_sleep_calls, 1)
            mock_bot.should_rollback = True
            rb = handler.handle_message(42, 1, "!sleep") or ""
            self.assertIn("ROLLED BACK", rb)
            self.assertIn("RESET_SEED", rb)

    def test_07_power_energy_dimensional_unit_guard_fail_closed(self) -> None:
        from helion.novus_skill_modules import PowerEnergyModule

        mod = PowerEnergyModule()
        # Reject thermal / bare-number / electrical / circuit units (never emit 4.5 kWh!)
        bad_queries = [
            "Calculate the thermal energy in joules to heat 5 kg of aluminum (specific heat 900 J/(kg*K)) by 25 K.",
            "What is 5 and 900?",
            "Compute power for 12 V across 4 ohms.",
            "An RC circuit with 100 ohms and 0.02 F at 2 s.",
            "Raise temperature by 25 K over 2 hours.",
            "Heat 3 kilograms with 400 joules.",
        ]
        for bq in bad_queries:
            self.assertIsNone(mod.extract_operands(bq), msg=f"Should reject: {bq}")
            self.assertIsNone(mod.run(bq), msg=f"Should return None: {bq}")

        # Accept explicit power (W / kW) + duration (h / min / s)
        r_wh = mod.run("250 W for 4 hours")
        self.assertIsNotNone(r_wh)
        assert r_wh is not None
        self.assertAlmostEqual(r_wh.value, 1.0, places=6)

        r_kwm = mod.run("2 kW for 30 min")
        self.assertIsNotNone(r_kwm)
        assert r_kwm is not None
        self.assertAlmostEqual(r_kwm.value, 1.0, places=6)

        r_ws = mod.run("3600 W for 1800 s")
        self.assertIsNotNone(r_ws)
        assert r_ws is not None
        self.assertAlmostEqual(r_ws.value, 1.8, places=6)

        # End-to-end temp copy of live gen_6 fails closed to abstain_ood
        live_gen6 = Path("logs/novus_gen_6.pt")
        if live_gen6.exists():
            with tempfile.TemporaryDirectory() as td:
                bot = self._make_temp_gen6_bot(Path(td))
                q_al = "Calculate the thermal energy in joules to heat 5 kg of aluminum (specific heat 900 J/(kg*K)) by 25 K."
                res = bot.query(q_al)
                self.assertEqual(res["action"], "abstain_ood", msg=str(res))
                self.assertNotIn("4.5 kWh", str(res.get("reply", "")))

    def test_08_live_ask_plan_abstain_records_gap_and_triggers_sleep_dry(self) -> None:
        live_gen6 = Path("logs/novus_gen_6.pt")
        if not live_gen6.exists():
            self.skipTest("live logs/novus_gen_6.pt not present")
        sha_before = _sha12_state(live_gen6)

        cfg = LiveBotConfig(
            token="placeholder-tok",
            channel_id=42,
            owner_user_id=1,
            trusted_teacher_ids=frozenset({2}),
        )
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            bot = self._make_temp_gen6_bot(tdp)
            handler = CommandHandler(bot, cfg, snapshot_path=tdp / "helion_lab_state.pt", session_log_path=tdp / "sess.jsonl")

            # 1. Two live !ask queries for heat capacity must abstain (never 4.5 kWh) and log sanitized gaps
            r1 = handler.handle_message(
                42, 1,
                "!ask Calculate the thermal energy in joules to heat 5 kg of aluminum (specific heat 900 J/(kg*K)) by 25 K.",
            ) or ""
            r2 = handler.handle_message(
                42, 1,
                "!ask Compute thermal energy Q in J to heat 3 kg of copper with specific heat 400 J/(kg*K) by 20 K.",
            ) or ""
            self.assertIn("I don't know yet.", r1)
            self.assertNotIn("4.5 kWh", r1)
            self.assertIn("I don't know yet.", r2)

            self.assertTrue(bot.gap_buffer_path.exists())
            self.assertEqual(oct(stat.S_IMODE(os.stat(bot.gap_buffer_path).st_mode)), "0o600")
            raw_gap = bot.gap_buffer_path.read_text(encoding="utf-8").lower()
            self.assertNotIn("aluminum", raw_gap)
            self.assertNotIn("copper", raw_gap)
            tracker = AbstainGapTracker(bot.gap_buffer_path)
            self.assertGreaterEqual(tracker.count(), 2)

            # 2. Abstained !plan also records sanitized gap to the exact same tracker path
            cnt_before_plan = tracker.count()
            rp = handler.handle_message(42, 1, "!plan If Orion-9 runs for 4 hours across 30 days, how many kWh?") or ""
            self.assertIn("I don't know yet.", rp)
            self.assertEqual(tracker.count(), cnt_before_plan + 1)

            # 3. !gaps detects outside_cone cluster and proposes skill_heat_capacity
            rg = handler.handle_message(42, 1, "!gaps") or ""
            self.assertIn("outside_cone=`1`", rg, msg=rg)
            self.assertIn("skill_heat_capacity", rg, msg=rg)

            # 4. !sleep dry triggers autonomous synthesis + adversarial audit without touching live gen_6
            rd = handler.handle_message(42, 1, "!sleep dry") or ""
            self.assertIn("DRY-RUN Sleep", rd, msg=rd)
            self.assertIn("gap=`skill_heat_capacity`", rd, msg=rd)
            self.assertIn("PROMOTED", rd, msg=rd)
            self.assertIn("live checkpoint untouched", rd, msg=rd)

        self.assertEqual(_sha12_state(live_gen6), sha_before)


if __name__ == "__main__":
    unittest.main()
