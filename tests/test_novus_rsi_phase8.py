"""Phase 8 proof tests: Spec-Free Skill Induction, Online ACI Calibration & Dynamic Composition.

All tests run strictly inside tempfile.TemporaryDirectory(); live logs/novus_gen_1..7.pt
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
from helion.novus_aci_calibration import (
    AdaptiveConformalCalibrator,
    run_distribution_shift_benchmark,
)
from helion.novus_dynamic_compose import DynamicSkillGraph
from helion.novus_skill_induction import (
    DimensionalVerifier,
    MetamorphicOracle,
    SkillInductionEngine,
    formula_to_compute_source,
    load_induced_skills,
    save_induced_skills,
)
from helion.novus_skill_modules import build_default_skill_registry


def _sha12_state(path: Path) -> str:
    d = torch.load(path, map_location="cpu", weights_only=False)
    return str(d["state_sha256"])[:12]


class _MockPhase8Bot:
    def __init__(self) -> None:
        self.backend = "path_b"
        self.key_encoder_name = "neural_rsi"
        self.current_gen = 7
        self.induce_calls = 0

    def gaps_summary(self) -> str:
        return (
            "Gaps: unresolved=`2` | clusters=`1` (outside_cone=`1`) | unmastered=`3` | "
            "next_proposal=`PENDING_INDUCTION` (uncataloged outside_cone cluster; use `!induce`)"
        )

    def cal_summary(self) -> str:
        return (
            "ACI cal: alpha_t=`0.0500` (target=`0.05`) | miss=`0.048` | bound=`0.120` | "
            "delta_tau=`+0.0000` (eff=`0.4800`, floor=`0.44`) | aud=`32/256` | drift=`0.00e+00`"
        )

    def induce_skill(self, **kwargs: Any) -> dict[str, Any]:
        self.induce_calls += 1
        return {
            "decision": "PROMOTED",
            "from_gen": 7,
            "to_gen": 8,
            "spec_id": kwargs["spec_id"],
            "module_id": "mod_ind_kinetic_energy_v1",
            "ood_scale_pass_rate": 1.0,
            "candidate_metrics": {"distractor_abstain_rate": 1.0, "base_nll_drift": 0.0},
        }


class TestNovusRSIPhase8(unittest.TestCase):
    def _make_temp_gen7_bot(self, td_p: Path) -> DualBackendLabBot:
        src_gen7 = Path("logs/novus_gen_7.pt")
        if not src_gen7.exists():
            self.skipTest("live logs/novus_gen_7.pt not present")
        for name in (
            "helion_lab_state.pt",
            "helion_lab_corrections.jsonl",
            "novus_evolution.jsonl",
            "novus_gen_7.pt",
            "novus_synthesized_skills.json",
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
        if "skill_kinetic_energy" in bot._records:
            bot.forget("skill_kinetic_energy")
            bot._base_keys.pop("skill_kinetic_energy", None)
        bot._recalibrate_neural_threshold()
        return bot

    def test_01_dimensional_and_metamorphic_induction_gates(self) -> None:
        dv = DimensionalVerifier()
        mo = MetamorphicOracle()

        # 1. Certify kinetic energy E_k = 0.5 * m * v**2 (kg, m/s -> J)
        ok_ke = dv.verify_expression("0.5 * m * v ** 2", {"m": "kg", "v": "m/s"}, "J")
        self.assertTrue(ok_ke.passed, msg=str(ok_ke))
        src_ke = formula_to_compute_source("0.5 * m * v ** 2", ["m", "v"])
        mo_ke = mo.verify("0.5 * m * v ** 2", src_ke, ["m", "v"], [{"operands": {"m": 2.0, "v": 3.0}, "expected": 9.0}])
        self.assertTrue(mo_ke.passed, msg=str(mo_ke))
        self.assertEqual(mo_ke.checks_passed, mo_ke.checks_run)

        # 2. Reject dimensionally invalid candidates (100%)
        bad_dim_cases = [
            ("0.5 * m * v", {"m": "kg", "v": "m/s"}, "J"),        # momentum claimed as energy
            ("m + v", {"m": "kg", "v": "m/s"}, "J"),              # add mismatch
            ("m", {"m": "kg"}, "kg"),                              # identity passthrough tautology
            ("42.0", {"m": "kg", "v": "m/s"}, "J"),               # constant tautology
            ("m * v ** 2", {"m": "kg"}, "J"),                     # unknown symbol
        ]
        for expr, iu, ou in bad_dim_cases:
            res = dv.verify_expression(expr, iu, ou)
            self.assertFalse(res.passed, msg=f"Should reject invalid dim/tautology: {expr} -> {res}")

        # 3. Reject wrong prefactor & constant tautology in MetamorphicOracle
        bad_prefactor = formula_to_compute_source("m * v ** 2", ["m", "v"])
        m_bad_p = mo.verify("0.5 * m * v ** 2", bad_prefactor, ["m", "v"], [{"operands": {"m": 2.0, "v": 3.0}, "expected": 9.0}])
        self.assertFalse(m_bad_p.passed)

        const_src = "def compute(operands):\n    return 9.0\n"
        m_const = mo.verify("0.5 * m * v ** 2", const_src, ["m", "v"], [{"operands": {"m": 2.0, "v": 3.0}, "expected": 9.0}])
        self.assertFalse(m_const.passed)

    def test_02_spec_free_induction_auditor_and_0o600_reload(self) -> None:
        eng = SkillInductionEngine()
        res = eng.induce(
            spec_id="skill_kinetic_energy",
            formula="0.5 * m * v ** 2",
            input_units={"m": "kg", "v": "m/s"},
            output_unit="J",
            reference_anchors=[{"operands": {"m": 2.0, "v": 3.0}, "expected": 9.0}],
            existing_anchors={"skill_power_energy": np.eye(64)[0]},
            candidate_anchor=np.eye(64)[15],
            seed=42,
        )
        self.assertEqual(res["decision"], "CERTIFIED", msg=str(res))
        self.assertEqual(res["origin"], "induced")
        cert = res["audit_certificate"]
        self.assertTrue(cert["passed"])
        self.assertEqual(cert["ood_5x_pass"], 1.0)
        self.assertLess(cert["elapsed_ms"], 1000.0)
        mod = res["module"]
        assert mod is not None

        with tempfile.TemporaryDirectory() as td:
            sp = Path(td) / "novus_induced_skills.json"
            _, mode = save_induced_skills(sp, [mod])
            self.assertEqual(mode, "0o600")
            self.assertEqual(oct(stat.S_IMODE(os.stat(sp).st_mode)), "0o600")

            # Fresh registry reload enforces [INDUCED] tag + SHA-256 AuditCertificate lock
            reg = build_default_skill_registry()
            loaded = reg.load_induced(sp, require_ood_pass=True, require_audit_cert=True)
            self.assertEqual(loaded, ["skill_kinetic_energy"])
            self.assertIn("[INDUCED]", reg.format_skills_summary())
            ke_run = reg.lookup("skill_kinetic_energy").run("Compute kinetic energy for 4 kg at 5 m/s")
            self.assertIsNotNone(ke_run)
            assert ke_run is not None
            self.assertAlmostEqual(ke_run.value, 50.0, places=6)

            # Tampered source hash MUST raise on reload
            d = json.loads(sp.read_text(encoding="utf-8"))
            d["skills"][0]["source_code"] += "# tamper\n"
            sp.write_text(json.dumps(d), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_induced_skills(sp, require_audit_cert=True)

    def test_03_online_aci_calibration_convergence_and_safety(self) -> None:
        bench = run_distribution_shift_benchmark(seed=42, steps=2000, alpha_target=0.05, base_tau=0.50)
        self.assertTrue(bench["within_envelope"], msg=str(bench))
        self.assertEqual(bench["weight_drift"], 0.0)
        self.assertGreaterEqual(bench["min_abstain_rate"], 0.92, msg=str(bench))
        self.assertGreaterEqual(bench["effective_tau_final"], bench["min_safety_tau"])

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "novus_aci_state.json"
            cal = AdaptiveConformalCalibrator(path=p, min_safety_tau=0.44, max_delta_tau=0.05)
            for _ in range(100):
                cal.update(True, audited=True)
            self.assertEqual(oct(stat.S_IMODE(os.stat(p).st_mode)), "0o600")
            # Hard floor never breached even under extreme miss streak
            self.assertGreaterEqual(cal.effective_threshold(0.45), 0.44)
            reloaded = AdaptiveConformalCalibrator(path=p)
            self.assertEqual(reloaded.audited_misses, cal.audited_misses)
            self.assertAlmostEqual(reloaded.alpha_t, cal.alpha_t, places=8)

    def test_04_dynamic_multihop_over_synth_skills(self) -> None:
        live_gen7 = Path("logs/novus_gen_7.pt")
        if not live_gen7.exists():
            self.skipTest("live logs/novus_gen_7.pt not present")
        sha_before = _sha12_state(live_gen7)

        with tempfile.TemporaryDirectory() as td:
            bot = self._make_temp_gen7_bot(Path(td))
            assert bot.skill_registry is not None

            # Verify dynamic unit-typed edge auto-discovery across [SYNTH] -> [BUILTIN]
            graph = DynamicSkillGraph(bot.skill_registry)
            edge_pairs = {(e.producer_id, e.consumer_id) for e in graph.edges()}
            self.assertIn(("skill_ohm_power", "skill_power_energy"), edge_pairs)

            # Teach facts feeding [SYNTH] skills
            bot.teach("Bench_Heater", "Bench_Heater runs at 24 V across a 6 ohm resistor.", trust_tier=TrustTier.OWNER)
            bot.teach("Coolant_Tank", "Coolant_Tank holds 10 kg of water with specific heat 4186 J/(kg*K).", trust_tier=TrustTier.OWNER)

            # 3-hop Fact -> [SYNTH] -> [BUILTIN]: Bench_Heater (24 V, 6 ohm -> 96 W) -> 5 h = 0.48 kWh
            q3 = "If Bench_Heater runs for 5 hours, how many kWh does it consume?"
            r3 = bot.plan_query(q3)
            self.assertEqual(r3["action"], "answered", msg=str(r3))
            self.assertEqual(r3["hops"], 3, msg=str(r3))
            self.assertEqual(r3["chain"], ["Bench_Heater", "skill_ohm_power", "skill_power_energy"])
            self.assertAlmostEqual(float(r3["reply"].split()[0]), 0.48, places=4)
            self.assertAlmostEqual(float(r3["working_memory_trace"]["context_norm"]), 1.0, places=6)

            # 2-hop Fact -> [SYNTH]: Coolant_Tank (10 kg, 4186 J/(kg*K)) -> 20 K = 837200 J
            q2 = "How many joules to heat Coolant_Tank by 20 K?"
            r2 = bot.plan_query(q2)
            self.assertEqual(r2["action"], "answered", msg=str(r2))
            self.assertEqual(r2["hops"], 2, msg=str(r2))
            self.assertEqual(r2["chain"], ["Coolant_Tank", "skill_heat_capacity"])
            self.assertAlmostEqual(float(r2["reply"].split()[0]), 837200.0, places=2)
            self.assertAlmostEqual(float(r2["working_memory_trace"]["context_norm"]), 1.0, places=6)

            # Unseen entity MUST fail closed (never borrow Bench_Heater!)
            r_unseen = bot.plan_query("If Orion_Heater runs for 5 hours, how many kWh does it consume?")
            self.assertEqual(r_unseen["action"], "abstain_ood", msg=str(r_unseen))

            # Forget Hop-1 anchor -> strict fail-closed abstain_ood
            self.assertEqual(bot.forget("Bench_Heater")["action"], "forgotten")
            self.assertEqual(bot.plan_query(q3)["action"], "abstain_ood")

        self.assertEqual(_sha12_state(live_gen7), sha_before)

    def test_05_gen7_to_gen8_induced_promotion_and_rollback_temp_copy(self) -> None:
        live_gen7 = Path("logs/novus_gen_7.pt")
        if not live_gen7.exists():
            self.skipTest("live logs/novus_gen_7.pt not present")
        sha_before = _sha12_state(live_gen7)

        # 1. Promotion path: live gen_7 temp copy -> induces skill_kinetic_energy -> gen_8
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            bot = self._make_temp_gen7_bot(tdp)
            self.assertEqual(bot.current_gen, 7)
            eng = SkillInductionEngine()
            rep = eng.induce_and_promote(
                bot,
                spec_id="skill_kinetic_energy",
                formula="0.5 * m * v ** 2",
                input_units={"m": "kg", "v": "m/s"},
                output_unit="J",
                reference_anchors=[{"operands": {"m": 2.0, "v": 3.0}, "expected": 9.0}],
                seed=42,
                n_eval=8,
            )
            self.assertEqual(rep["decision"], "PROMOTED", msg=str(rep))
            self.assertEqual(rep["from_gen"], 7)
            self.assertEqual(rep["to_gen"], 8)
            self.assertEqual(rep["verifiable_pass_rate"]["cand"], 1.0, msg=str(rep))
            self.assertEqual(rep["ood_scale_pass_rate"], 1.0, msg=str(rep))
            self.assertEqual(rep["human_metrics"]["cand"]["heldout_top1"], 1.0, msg=str(rep))
            self.assertGreaterEqual(rep["candidate_metrics"]["distractor_abstain_rate"], 0.92, msg=str(rep))
            self.assertEqual(rep["candidate_metrics"]["base_nll_drift"], 0.0)
            self.assertEqual(rep["salience_prune"]["evicted_count"], 0)
            self.assertTrue((tdp / "novus_gen_8.pt").exists())
            self.assertEqual(oct(stat.S_IMODE(os.stat(tdp / "novus_gen_8.pt").st_mode)), "0o600")
            self.assertEqual(oct(stat.S_IMODE(os.stat(bot.induced_skills_path).st_mode)), "0o600")

        # 2. Rollback path: corrupted evolution training labels preserve exact 0.0 SHA drift
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            bot = self._make_temp_gen7_bot(tdp)
            assert bot.neural_projector is not None
            s0 = bot.neural_projector.state_sha256()
            bad_pairs = [
                ("dummy alpha", bot._encode_base_key_tensor("dummy alpha"), "skill_clock_modulo"),
                ("dummy beta", bot._encode_base_key_tensor("dummy beta"), "skill_binary_storage"),
            ]
            rep_rb = SkillInductionEngine().induce_and_promote(
                bot,
                spec_id="skill_kinetic_energy",
                formula="0.5 * m * v ** 2",
                input_units={"m": "kg", "v": "m/s"},
                output_unit="J",
                reference_anchors=[{"operands": {"m": 2.0, "v": 3.0}, "expected": 9.0}],
                seed=42,
                extra_train_pairs=bad_pairs,
            )
            self.assertEqual(rep_rb["decision"], "ROLLED_BACK", msg=str(rep_rb))
            self.assertEqual(bot.current_gen, 7)
            self.assertEqual(bot.neural_projector.state_sha256(), s0)
            self.assertFalse((tdp / "novus_gen_8.pt").exists())
            self.assertIsNone(bot.skill_registry.lookup("skill_kinetic_energy"))

        self.assertEqual(_sha12_state(live_gen7), sha_before)

    def test_06_discord_induce_cal_guards_and_dynamic_footer(self) -> None:
        cfg = LiveBotConfig(
            token="placeholder-tok",
            channel_id=42,
            owner_user_id=1,
            trusted_teacher_ids=frozenset({2}),
        )
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            mock_bot = _MockPhase8Bot()
            handler = CommandHandler(mock_bot, cfg, snapshot_path=tdp / "snap.pt", session_log_path=tdp / "sess.jsonl")

            # Permission guards
            self.assertIn("Denied", handler.handle_message(42, 999, "!cal") or "")
            self.assertIn("Denied", handler.handle_message(42, 999, "!induce skill_kinetic_energy | 0.5*m*v**2 | m:kg, v:m/s -> J | m=2,v=3=>9") or "")
            self.assertIn("OWNER-only", handler.handle_message(42, 2, "!induce skill_kinetic_energy | 0.5*m*v**2 | m:kg, v:m/s -> J | m=2,v=3=>9") or "")

            # TRUSTED_TEACHER allowed !cal & !gaps (PENDING_INDUCTION)
            rcal = handler.handle_message(42, 2, "!cal") or ""
            self.assertIn("alpha_t=`0.0500`", rcal)
            self.assertIn("drift=`0.00e+00`", rcal)
            rgap = handler.handle_message(42, 2, "!gaps") or ""
            self.assertIn("PENDING_INDUCTION", rgap)

            # OWNER allowed !induce
            ri = handler.handle_message(42, 1, "!induce skill_kinetic_energy | 0.5*m*v**2 | m:kg, v:m/s -> J | m=2,v=3=>9") or ""
            self.assertIn("INDUCED & PROMOTED `skill_kinetic_energy`", ri)
            self.assertEqual(mock_bot.induce_calls, 1)

            # Verify dynamic [SYNTH] 3-hop chain footer formatting via !plan
            class _DynPlanBot(_MockPhase8Bot):
                def plan_query(self, text: str) -> dict[str, Any]:
                    return {
                        "action": "answered",
                        "hops": 3,
                        "tree_nodes": 4,
                        "chain": ["Bench_Heater", "skill_ohm_power", "skill_power_energy"],
                        "module_id": "mod_synth_ohm_power_v1->mod_power_energy_v1",
                        "reply": "0.48 kWh",
                        "latency_ms": 41.2,
                    }

            h2 = CommandHandler(_DynPlanBot(), cfg, snapshot_path=tdp / "snap.pt", session_log_path=tdp / "sess.jsonl")
            rp = h2.handle_message(42, 2, "!plan If Bench_Heater runs for 5 hours, how many kWh does it consume?") or ""
            self.assertIn("0.48 kWh", rp)
            self.assertIn("chain=Bench_Heater->skill_ohm_power->skill_power_energy", rp)
            self.assertIn("mod=mod_synth_ohm_power_v1->mod_power_energy_v1", rp)


if __name__ == "__main__":
    unittest.main()
