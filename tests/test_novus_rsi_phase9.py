"""Phase 9 proof tests: OpenStriker Adversarial Hardening.

All tests run strictly inside tempfile.TemporaryDirectory(); live logs/novus_gen_1..8.pt
and live logs/ are NEVER mutated.
"""

from __future__ import annotations

import fcntl
import json
import os
import shutil
import signal
import stat
import sys
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any

import numpy as np
import torch

from discord_lab import CommandHandler, DualBackendLabBot, LiveBotConfig
from helion.control_plane import TrustTier
from helion.novus_adversarial_audit import IndependentSkillAuditor
from helion.novus_hardened_sandbox import detect_bare_assert_guards, run_dual_mode_replay
from helion.novus_oracle_mutation import OracleMutationTester
from helion.novus_rsi_phase2 import (
    CompositeVerifiableDomain,
    ProceduralSkillDomain,
    run_autonomous_evolution,
)
from helion.novus_skill_induction import (
    InducedSkillSpec,
    InducedVerifiableDomain,
    SkillInductionEngine,
    formula_to_compute_source,
)
from helion.novus_skill_synth import SYNTHESIS_SPECS, SynthesisVerifiableDomain
from helion.novus_gmn_domain import DynamicalManifoldDomain
from helion.novus_s2_loop import S2LoopVerifiableDomain
from helion.novus_supervisor import NovusSupervisor, SupervisorPolicy, format_audit_status


def _sha12_state(path: Path) -> str:
    d = torch.load(path, map_location="cpu", weights_only=False)
    return str(d["state_sha256"])[:12]


class _MockPhase9Bot:
    def __init__(self, receipt_path: Path) -> None:
        self.backend = "path_b"
        self.key_encoder_name = "neural_rsi"
        self.current_gen = 8
        self.supervisor_receipt_path = receipt_path
        self._reg = None

    def audit_status_summary(self) -> str:
        return (
            "Audit status: skill=`skill_gravitational_pe` | mut_kill=`10/10 (1.00)` | "
            "dual_O_hash=`abcdef012345` | supervisor=`HEALTHY` | fails=`0/3` | backoff=`0s` | cycles=`1`"
        )


class TestNovusRSIPhase9(unittest.TestCase):
    def _make_temp_gen8_bot(self, td_p: Path) -> DualBackendLabBot:
        src_gen8 = Path("logs/novus_gen_8.pt")
        if not src_gen8.exists():
            self.skipTest("live logs/novus_gen_8.pt not present")
        for name in (
            "helion_lab_state.pt",
            "helion_lab_corrections.jsonl",
            "novus_evolution.jsonl",
            "novus_gen_8.pt",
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

    def test_01_oracle_mutation_self_test_and_vacuous_block(self) -> None:
        ke_spec = InducedSkillSpec.create(
            spec_id="skill_kinetic_energy",
            formula="0.5 * m * v ** 2",
            input_units={"m": "kg", "v": "m/s"},
            output_unit="J",
            reference_anchors=[{"operands": {"m": 2.0, "v": 3.0}, "expected": 9.0}],
        )
        ke_src = formula_to_compute_source(ke_spec.formula, list(ke_spec.input_units.keys()))
        tester = OracleMutationTester()

        # 1. Strong independent oracle kills 10/10 mutants
        rep = tester.run(ke_spec, ke_src, seed=42)
        self.assertEqual(rep.total, 10)
        self.assertEqual(rep.killed, 10, msg=str(rep.to_dict()))
        self.assertEqual(rep.kill_rate, 1.0)
        self.assertFalse(rep.vacuous_oracle)

        # 2. Rubber-stamp oracle is caught as VACUOUS_ORACLE
        vac_rep = tester.run(ke_spec, ke_src, oracle_fn=lambda _src: True)
        self.assertTrue(vac_rep.vacuous_oracle)
        self.assertEqual(vac_rep.killed, 0)
        self.assertEqual(vac_rep.kill_rate, 0.0)

        # 3. Anchor-only weak oracle lets anchor_lookup_stub survive -> VACUOUS_ORACLE
        def _anchor_only_oracle(src: str) -> bool:
            ns: dict[str, Any] = {}
            exec(compile(src, "<mut>", "exec"), ns, ns)
            val = float(ns["compute"]({"m": 2.0, "v": 3.0}))
            return abs(val - 9.0) <= 1e-6

        weak_rep = tester.run(ke_spec, ke_src, oracle_fn=_anchor_only_oracle)
        self.assertTrue(weak_rep.vacuous_oracle)
        self.assertIn("anchor_lookup_stub", weak_rep.survived_mutants)

        # 4. Auditor emits mutation_kill_rate == 1.0 and dual_mode_replay_hash
        cert = IndependentSkillAuditor().audit(ke_spec, ke_src, seed=42)
        self.assertTrue(cert.passed, msg=str(cert.to_dict()))
        self.assertEqual(cert.mutants_total, 10)
        self.assertEqual(cert.mutants_killed, 10)
        self.assertEqual(cert.mutation_kill_rate, 1.0)
        self.assertEqual(len(cert.dual_mode_replay_hash), 64)

    def test_02_dual_mode_replay_assert_cheat_and_killpg(self) -> None:
        # 1. Clean deterministic script yields byte-identical SHA-256 across -I -B and -I -B -O
        clean_code = "import json, sys\nsys.stdout.write(json.dumps({'ok': True, 'val': 50.0}))\n"
        res_ok = run_dual_mode_replay(clean_code, timeout=3.0)
        self.assertTrue(res_ok.passed, msg=str(res_ok.to_dict()))
        self.assertEqual(res_ok.rc_normal, 0)
        self.assertEqual(res_ok.rc_opt, 0)
        self.assertEqual(res_ok.sha256_normal, res_ok.sha256_opt)
        self.assertEqual(len(res_ok.sha256_normal), 64)

        # 2. Bare assert-only guard rejected statically by AST check
        assert_src = "def compute(operands):\n    assert operands['m'] > 0\n    return float(operands['m']) * 2.0\n"
        ok_ast, errs = detect_bare_assert_guards(assert_src)
        self.assertFalse(ok_ast)
        self.assertIn("bare_assert_guard_forbidden", errs)
        res_ast = run_dual_mode_replay(assert_src, timeout=3.0, check_assert_ast=True)
        self.assertFalse(res_ast.passed)
        self.assertTrue(res_ast.assert_only_rejected)

        # 3. Runtime -O divergence caught even when AST check is bypassed
        cheat_code = (
            "import sys\n"
            "flag = True\n"
            "try:\n"
            "    assert False\n"
            "except AssertionError:\n"
            "    flag = False\n"
            "sys.stdout.write('normal' if not flag else 'opt_bypass')\n"
        )
        res_div = run_dual_mode_replay(cheat_code, timeout=3.0, check_assert_ast=False)
        self.assertFalse(res_div.passed)
        self.assertNotEqual(res_div.sha256_normal, res_div.sha256_opt)
        self.assertTrue(any("dual_mode_hash_mismatch" in r for r in res_div.reasons))

        # 4. Timed-out script spawning a child process is killed cleanly via os.killpg
        with tempfile.TemporaryDirectory() as td:
            pid_file = Path(td) / "grandchild.pid"
            spawn_code = (
                "import os, subprocess, sys, time\n"
                f"p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])\n"
                f"open({str(pid_file)!r}, 'w').write(str(p.pid))\n"
                "time.sleep(30)\n"
            )
            res_to = run_dual_mode_replay(spawn_code, timeout=0.6, check_assert_ast=False)
            self.assertFalse(res_to.passed)
            self.assertTrue(res_to.timed_out)
            self.assertTrue(res_to.killed_process_group)
            time.sleep(0.15)
            if pid_file.exists():
                gc_pid = int(pid_file.read_text(encoding="utf-8").strip())
                with self.assertRaises(ProcessLookupError):
                    os.kill(gc_pid, 0)

    def test_03_induced_natural_language_paraphrase_and_ood(self) -> None:
        ke_spec = InducedSkillSpec.create(
            spec_id="skill_kinetic_energy",
            formula="0.5 * m * v ** 2",
            input_units={"m": "kg", "v": "m/s"},
            output_unit="J",
            reference_anchors=[{"operands": {"m": 2.0, "v": 3.0}, "expected": 9.0}],
        )
        # Disjointness & mixed prose + kv templates
        dom = InducedVerifiableDomain([ke_spec])
        dom.assert_template_disjointness()
        self.assertTrue(any("moving at" in t for t in ke_spec.train_templates))
        self.assertTrue(any("moving at" in t for t in ke_spec.eval_templates))

        # Operand extraction handles natural-language SI prose and fails closed on wrong units
        ops = ke_spec.extract_operands("What is the kinetic energy in joules of a 4 kg object moving at 5 m/s?")
        self.assertEqual(ops, {"m": 4.0, "v": 5.0})
        self.assertAlmostEqual(ke_spec.oracle(ops), 50.0, places=6)
        self.assertIsNone(ke_spec.extract_operands("What is the kinetic energy of a 4 kg object at 300 K?"))

        # Evolved temp copy of gen_8 routes natural-language kinetic energy query cleanly -> 50 J
        live_gen8 = Path("logs/novus_gen_8.pt")
        if not live_gen8.exists():
            self.skipTest("live logs/novus_gen_8.pt not present")
        sha_before = _sha12_state(live_gen8)

        with tempfile.TemporaryDirectory() as td:
            bot = self._make_temp_gen8_bot(Path(td))
            rep = bot.autonomous_evolve(n_practice=8, n_eval=8, seed=42, multi_domain=True)
            self.assertEqual(rep["decision"], "PROMOTED", msg=str(rep))
            q_prose = "What is the kinetic energy in joules of a 4 kg object moving at 5 m/s?"
            ans = bot.query(q_prose)
            self.assertEqual(ans["action"], "answered", msg=f"rep={rep.get('decision')} ans={ans}")
            self.assertEqual(ans["fact_id"], "skill_kinetic_energy", msg=str(ans))
            self.assertGreaterEqual(float(ans["route_score"]), 0.55, msg=str(ans))
            self.assertEqual(ans["reply"], "50 J", msg=str(ans))

            # Wrong-unit OOD query MUST fail closed
            ans_ood = bot.query("What is the kinetic energy of a 4 kg object at 300 K?")
            self.assertEqual(ans_ood["action"], "abstain_ood", msg=str(ans_ood))

        self.assertEqual(_sha12_state(live_gen8), sha_before)

    def test_04_supervisor_tamper_feedback_cap_and_halt(self) -> None:
        live_gen8 = Path("logs/novus_gen_8.pt")
        if not live_gen8.exists():
            self.skipTest("live logs/novus_gen_8.pt not present")

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            shutil.copy2(live_gen8, tdp / "novus_gen_8.pt")
            for fn in ("novus_synthesized_skills.json", "novus_induced_skills.json"):
                src = Path("logs") / fn
                if src.exists():
                    shutil.copy2(src, tdp / fn)

            class _FakeBot:
                gen_dir = tdp
                synthesized_skills_path = tdp / "novus_synthesized_skills.json"
                induced_skills_path = tdp / "novus_induced_skills.json"

            policy = SupervisorPolicy(
                max_consecutive_failures=3,
                max_feedback_chars=600,
                base_backoff_s=30,
                max_backoff_s=3600,
                require_restart_reverify=True,
            )
            rp = tdp / "novus_supervisor_receipt.json"
            lp = tdp / ".novus_supervisor.lock"
            sup = NovusSupervisor(policy=policy, receipt_path=rp, lock_path=lp)
            sha0 = _sha12_state(tdp / "novus_gen_8.pt")

            # 1. Non-blocking fcntl lock contention returns LOCKED_BUSY
            fd = os.open(str(lp), os.O_CREAT | os.O_RDWR, 0o600)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                r_busy = sup.run_cycle(_FakeBot(), None, cycle_fn=lambda: {"decision": "PROMOTED"})
                self.assertEqual(r_busy["supervisor_status"], "LOCKED_BUSY")
            finally:
                fcntl.flock(fd, fcntl.LOCK_UN)
                os.close(fd)

            # 2. Long failure feedback capped strictly at <= 600 chars + exponential backoff + 3-failure halt
            long_msg = "X" * 1200
            r1 = sup.run_cycle(_FakeBot(), None, cycle_fn=lambda: {"decision": "ROLLED_BACK", "fail_reasons": [long_msg]})
            self.assertEqual(r1["supervisor_status"], "BACKOFF")
            self.assertEqual(r1["backoff_s"], 30)
            self.assertLessEqual(len(r1["feedback"]), 600)
            self.assertEqual(oct(stat.S_IMODE(os.stat(rp).st_mode)), "0o600")

            r2 = sup.run_cycle(_FakeBot(), None, cycle_fn=lambda: {"decision": "ROLLED_BACK", "fail_reasons": ["fail2"]})
            self.assertEqual(r2["supervisor_status"], "BACKOFF")
            self.assertEqual(r2["backoff_s"], 60)

            r3 = sup.run_cycle(_FakeBot(), None, cycle_fn=lambda: {"decision": "ROLLED_BACK", "fail_reasons": ["fail3"]})
            self.assertEqual(r3["supervisor_status"], "HALTED_MAX_FAILURES")
            self.assertTrue(r3["halted"])
            self.assertEqual(r3["backoff_s"], 120)
            self.assertEqual(_sha12_state(tdp / "novus_gen_8.pt"), sha0)

            # 3. Reset halt, then tamper persisted skill source -> restart re-verify catches TAMPER_DETECTED
            sup.reset_halt()
            ind_p = tdp / "novus_induced_skills.json"
            if ind_p.exists():
                d = json.loads(ind_p.read_text(encoding="utf-8"))
                d["skills"][0]["source_code"] += "# tampered\n"
                ind_p.write_text(json.dumps(d), encoding="utf-8")
            sup_restarted = NovusSupervisor(policy=policy, receipt_path=rp, lock_path=lp)
            r_tamper = sup_restarted.run_cycle(_FakeBot(), None, cycle_fn=lambda: {"decision": "PROMOTED"})
            self.assertEqual(r_tamper["supervisor_status"], "TAMPER_DETECTED")
            self.assertTrue(r_tamper["halted"])
            self.assertEqual(_sha12_state(tdp / "novus_gen_8.pt"), sha0)

    def test_05_gen8_to_gen9_promotion_and_rollback_temp_copy(self) -> None:
        live_gen8 = Path("logs/novus_gen_8.pt")
        if not live_gen8.exists():
            self.skipTest("live logs/novus_gen_8.pt not present")
        sha_before = _sha12_state(live_gen8)

        # 1. Promotion path: temp copy of live gen_8 induces skill_gravitational_pe -> gen_9
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            bot = self._make_temp_gen8_bot(tdp)
            self.assertEqual(bot.current_gen, 8)
            eng = SkillInductionEngine()
            rep = eng.induce_and_promote(
                bot,
                spec_id="skill_gravitational_pe",
                formula="m * g * h",
                input_units={"m": "kg", "g": "m/s^2", "h": "m"},
                output_unit="J",
                reference_anchors=[{"operands": {"m": 2.0, "g": 10.0, "h": 5.0}, "expected": 100.0}],
                seed=42,
                n_eval=8,
            )
            self.assertEqual(rep["decision"], "PROMOTED", msg=str(rep))
            self.assertEqual(rep["from_gen"], 8)
            self.assertEqual(rep["to_gen"], 9)
            self.assertEqual(rep["mutation_kill_rate"], 1.0)
            self.assertEqual(rep["mutants_killed"], 10)
            self.assertEqual(rep["mutants_total"], 10)
            self.assertEqual(len(rep["dual_mode_replay_hash"]), 64)
            self.assertEqual(rep["verifiable_pass_rate"]["cand"], 1.0, msg=str(rep))
            self.assertEqual(rep["ood_scale_pass_rate"], 1.0, msg=str(rep))
            self.assertEqual(rep["human_metrics"]["cand"]["heldout_top1"], 1.0, msg=str(rep))
            self.assertGreaterEqual(rep["candidate_metrics"]["distractor_abstain_rate"], 0.92, msg=str(rep))
            self.assertEqual(rep["candidate_metrics"]["base_nll_drift"], 0.0)
            self.assertTrue((tdp / "novus_gen_9.pt").exists())
            self.assertEqual(oct(stat.S_IMODE(os.stat(tdp / "novus_gen_9.pt").st_mode)), "0o600")
            self.assertEqual(oct(stat.S_IMODE(os.stat(bot.induced_skills_path).st_mode)), "0o600")

        # 2. Rollback path: corrupted labels trigger rollback with exact 0.0 SHA drift
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            bot = self._make_temp_gen8_bot(tdp)
            assert bot.neural_projector is not None
            s0 = bot.neural_projector.state_sha256()
            bad_pairs = [
                ("dummy alpha", bot._encode_base_key_tensor("dummy alpha"), "skill_clock_modulo"),
                ("dummy beta", bot._encode_base_key_tensor("dummy beta"), "skill_binary_storage"),
            ]
            rep_rb = SkillInductionEngine().induce_and_promote(
                bot,
                spec_id="skill_gravitational_pe",
                formula="m * g * h",
                input_units={"m": "kg", "g": "m/s^2", "h": "m"},
                output_unit="J",
                reference_anchors=[{"operands": {"m": 2.0, "g": 10.0, "h": 5.0}, "expected": 100.0}],
                seed=42,
                extra_train_pairs=bad_pairs,
            )
            self.assertEqual(rep_rb["decision"], "ROLLED_BACK", msg=str(rep_rb))
            self.assertEqual(bot.current_gen, 8)
            self.assertEqual(bot.neural_projector.state_sha256(), s0)
            self.assertFalse((tdp / "novus_gen_9.pt").exists())
            self.assertIsNone(bot.skill_registry.lookup("skill_gravitational_pe"))

        self.assertEqual(_sha12_state(live_gen8), sha_before)

    def test_06_discord_audit_status_guard_and_format(self) -> None:
        cfg = LiveBotConfig(
            token="placeholder-tok",
            channel_id=42,
            owner_user_id=1,
            trusted_teacher_ids=frozenset({2}),
        )
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            mock_bot = _MockPhase9Bot(tdp / "sup.json")
            handler = CommandHandler(mock_bot, cfg, snapshot_path=tdp / "snap.pt", session_log_path=tdp / "sess.jsonl")

            # PUBLIC denied
            self.assertIn("Denied", handler.handle_message(42, 999, "!audit_status") or "")
            # TRUSTED_TEACHER & OWNER allowed
            r_teacher = handler.handle_message(42, 2, "!audit_status") or ""
            self.assertIn("mut_kill=`10/10 (1.00)`", r_teacher)
            self.assertIn("dual_O_hash=`abcdef012345`", r_teacher)
            self.assertIn("supervisor=`HEALTHY`", r_teacher)
            r_owner = handler.handle_message(42, 1, "!audit_status") or ""
            self.assertIn("fails=`0/3`", r_owner)

            # Real formatter readout check on missing receipt (defaults to HEALTHY)
            fmt = format_audit_status(mock_bot, receipt_path=tdp / "missing_sup.json")
            self.assertIn("supervisor=`HEALTHY`", fmt)
            self.assertIn("fails=`0/3`", fmt)


if __name__ == "__main__":
    unittest.main()
