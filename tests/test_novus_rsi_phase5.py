"""Phase 5 proof tests (Track 5A: Multi-Hop Fact+Skill + Track 5B: Sandboxed Skill Synthesis).

All tests run strictly inside tempfile.TemporaryDirectory() (read-only temp copies of live
logs/novus_gen_4.pt where needed; live logs/ are NEVER mutated).
"""

from __future__ import annotations

import hashlib
import os
import shutil
import stat
import tempfile
import unittest
from pathlib import Path
from typing import Any

import torch

from discord_lab import CommandHandler, DualBackendLabBot, LiveBotConfig
from helion.control_plane import TrustTier
from helion.novus_gmn_domain import DynamicalManifoldDomain
from helion.novus_multihop import MultiHopVerifiableDomain
from helion.novus_rsi_phase2 import CompositeVerifiableDomain, ProceduralSkillDomain
from helion.novus_skill_modules import build_default_skill_registry
from helion.novus_skill_synth import (
    MockSynthesizerBackend,
    SynthesisVerifiableDomain,
    run_in_sandbox,
    run_skill_synthesis_cycle,
    verify_ast_safety,
)


class _MockPhase5Bot:
    def __init__(self) -> None:
        self.backend = "path_b"
        self.key_encoder_name = "neural_rsi"
        self.current_gen = 4
        self.reg = build_default_skill_registry()

    def query(self, text: str) -> dict[str, Any]:
        return {
            "action": "answered",
            "hops": 2,
            "chain": ["Helion_GPU", "skill_power_energy"],
            "source_fact_id": "Helion_GPU",
            "fact_id": "skill_power_energy",
            "channel_id": 0,
            "route_score": 0.84,
            "module_id": "mod_power_energy_v1",
            "loops": 1,
            "dtype": "float64",
            "reply": "1.1 kWh",
            "latency_ms": 42.1,
        }

    def skills_summary(self) -> str:
        return self.reg.format_skills_summary()

    def synthesize_skill(self, spec_id: str) -> dict[str, Any]:
        return {
            "decision": "PROMOTED",
            "spec_id": spec_id,
            "module_id": f"mod_synth_{spec_id}_v1",
            "from_gen": 4,
            "to_gen": 5,
            "ood_scale_pass_rate": 1.0,
            "candidate_metrics": {"distractor_abstain_rate": 1.0, "base_nll_drift": 0.0},
        }


def _sha12_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


class TestNovusRSIPhase5(unittest.TestCase):
    def _make_temp_gen4_bot(self, td_p: Path) -> DualBackendLabBot:
        src_gen4 = Path("logs/novus_gen_4.pt")
        if not src_gen4.exists():
            self.skipTest("live logs/novus_gen_4.pt not present")
        for name in (
            "helion_lab_state.pt",
            "helion_lab_corrections.jsonl",
            "novus_evolution.jsonl",
            "novus_gen_4.pt",
            "novus_practice_buffer.jsonl",
            "novus_salience.json",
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
        for post_fid in ("skill_s2_loop", "skill_heat_capacity", "skill_kinetic_energy"):
            if post_fid in bot._records:
                bot.forget(post_fid)
                bot._base_keys.pop(post_fid, None)
        bot._recalibrate_neural_threshold()
        if "Helion_GPU" not in bot._records:
            bot.teach("Helion_GPU", "Helion's GPU wattage cap is 275 W.", trust_tier=TrustTier.OWNER)
        return bot

    def test_01_multihop_fact_skill_chaining_and_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            bot = self._make_temp_gen4_bot(Path(td))
            self.assertEqual(bot.current_gen, 4)

            q = "If Helion's GPU runs at its wattage cap for 4 hours, how many kWh does it consume?"
            res = bot.query(q)
            self.assertEqual(res["action"], "answered", msg=str(res))
            self.assertEqual(res.get("hops"), 2, msg=str(res))
            self.assertEqual(res.get("chain"), ["Helion_GPU", "skill_power_energy"])
            self.assertEqual(res.get("source_fact_id"), "Helion_GPU")
            self.assertAlmostEqual(float(res["reply"].split()[0]), 1.1, places=4)
            trace = res.get("working_memory_trace", {})
            self.assertAlmostEqual(float(trace.get("context_norm", 0.0)), 1.0, places=6)
            self.assertEqual(len(trace.get("hops", [])), 2)

            # Unseen entity MUST fail closed (never borrow Helion_GPU's 275 W!)
            q_unseen = "If Orion-9's GPU runs at its wattage cap for 4 hours, how many kWh does it consume?"
            r_unseen = bot.query(q_unseen)
            self.assertEqual(r_unseen["action"], "abstain_ood", msg=str(r_unseen))
            self.assertEqual(r_unseen["reply"], "I don't know yet.")

            # Forget Hop 1 anchor -> strict fail-closed abstain_ood
            fg = bot.forget("Helion_GPU")
            self.assertEqual(fg["action"], "forgotten")
            r_after = bot.query(q)
            self.assertEqual(r_after["action"], "abstain_ood", msg=str(r_after))
            self.assertEqual(r_after["reply"], "I don't know yet.")

    def test_02_sandbox_ast_and_subprocess_security_negative_controls(self) -> None:
        bad_sources = [
            ("import_os", "import os\ndef compute(operands):\n    return 1.0\n"),
            ("open_call", "def compute(operands):\n    open('/etc/hostname').read()\n    return 1.0\n"),
            ("eval_call", "def compute(operands):\n    return float(eval('1+1'))\n"),
            ("exec_call", "def compute(operands):\n    exec('x=1')\n    return 1.0\n"),
            ("dunder_import", "def compute(operands):\n    return float(__import__('os').getpid())\n"),
            ("dunder_escape", "def compute(operands):\n    _ = ().__class__.__bases__\n    return 1.0\n"),
        ]
        for label, src in bad_sources:
            ok_ast, viol = verify_ast_safety(src)
            self.assertFalse(ok_ast, msg=f"{label} unexpectedly passed AST check")
            self.assertTrue(len(viol) > 0)
            sb = run_in_sandbox(src, [{}])
            self.assertFalse(sb["ok"], msg=f"{label} unexpectedly passed sandbox")

        # Infinite loop killed by CPU/wall timeout
        loop_src = "def compute(operands):\n    while True:\n        pass\n"
        sb_loop = run_in_sandbox(loop_src, [{}], cpu_limit_s=2, timeout_s=3.5)
        self.assertFalse(sb_loop["ok"], msg=f"Infinite loop escaped sandbox: {sb_loop}")

        # Memory bomb killed by RLIMIT_AS=512 MiB
        mem_src = "def compute(operands):\n    x = bytearray(600 * 1024 * 1024)\n    return float(len(x))\n"
        sb_mem = run_in_sandbox(mem_src, [{}], memory_limit_bytes=512 * 1024 * 1024, timeout_s=5.0)
        self.assertFalse(sb_mem["ok"], msg=f"Memory bomb escaped sandbox: {sb_mem}")

        # Safe math + numpy float64 succeed cleanly
        ok_math = "import math\ndef compute(operands):\n    return math.sqrt(float(operands['x']))\n"
        r_m = run_in_sandbox(ok_math, [{"x": 16.0}])
        self.assertTrue(r_m["ok"], msg=str(r_m))
        self.assertAlmostEqual(r_m["results"][0], 4.0, places=9)

        ok_np = "import numpy as np\ndef compute(operands):\n    return float(np.float64(operands['x']) ** 2)\n"
        r_np = run_in_sandbox(ok_np, [{"x": 12.0}])
        self.assertTrue(r_np["ok"], msg=str(r_np))
        self.assertAlmostEqual(r_np["results"][0], 144.0, places=9)

    def test_03_autonomous_skill_synthesis_ood_and_0o600_reload(self) -> None:
        class _MiniHost:
            def __init__(self, reg: Any, store: Path) -> None:
                self.skill_registry = reg
                self.synthesized_skills_path = store
                self.neural_projector = None
                self.current_gen = 4

        with tempfile.TemporaryDirectory() as td:
            store = Path(td) / "novus_synthesized_skills.json"
            reg = build_default_skill_registry()
            host = _MiniHost(reg, store)
            backend = MockSynthesizerBackend(mode="valid")

            for spec_id in ("skill_compound_growth", "skill_ohm_power", "skill_bandwidth_transfer"):
                rep = run_skill_synthesis_cycle(
                    host,
                    spec_id,
                    backend=backend,
                    synth_store_path=store,
                    run_shadow_gate=False,
                    seed=42,
                )
                self.assertEqual(rep["decision"], "SYNTHESIZED", msg=str(rep))
                self.assertEqual(rep["ood_scale_pass_rate"], 1.0)

            self.assertEqual(oct(stat.S_IMODE(os.stat(store).st_mode)), "0o600")
            summary = reg.format_skills_summary()
            self.assertIn("[BUILTIN]", summary)
            self.assertIn("[SYNTH]", summary)
            self.assertEqual(len(reg.list_modules()), 10)  # 7 builtins + 3 synthesized

            # Reload into fresh registry enforcing AST + 2x-4x OOD pass
            reg2 = build_default_skill_registry()
            loaded = reg2.load_synthesized(store, require_ood_pass=True)
            self.assertEqual(len(loaded), 3)
            ohm = reg2.lookup("skill_ohm_power")
            self.assertIsNotNone(ohm)
            assert ohm is not None
            r_ohm = ohm.run("What power in W results from 24 V connected to 6 ohms?")
            self.assertIsNotNone(r_ohm)
            assert r_ohm is not None
            self.assertAlmostEqual(r_ohm.value, 96.0, places=6)

    def test_04_gen4_to_gen5_promotion_temp_copy_of_live(self) -> None:
        live_gen4 = Path("logs/novus_gen_4.pt")
        if not live_gen4.exists():
            self.skipTest("live logs/novus_gen_4.pt not present")
        live_sha_before = _sha12_file(live_gen4)

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            bot = self._make_temp_gen4_bot(td_p)
            self.assertEqual(bot.current_gen, 4)

            # First verify & register skill_ohm_power via sandboxed synthesis (without bumping gen yet)
            rep_s = bot.synthesize_skill(
                "skill_ohm_power",
                backend=MockSynthesizerBackend(mode="valid"),
                run_shadow_gate=False,
                seed=42,
            )
            self.assertEqual(rep_s["decision"], "SYNTHESIZED", msg=str(rep_s))

            # Evolve gen_4 -> gen_5 across all domains including MultiHop + synthesized skill_ohm_power
            comp_dom = CompositeVerifiableDomain(
                [
                    ProceduralSkillDomain(),
                    DynamicalManifoldDomain(),
                    MultiHopVerifiableDomain(),
                    SynthesisVerifiableDomain(["skill_ohm_power"]),
                ]
            )
            rep = bot.autonomous_evolve(n_practice=16, n_eval=16, seed=42, domain=comp_dom)
            self.assertEqual(rep["decision"], "PROMOTED", msg=str(rep))
            self.assertEqual(rep["from_gen"], 4)
            self.assertEqual(rep["to_gen"], 5)
            self.assertEqual(rep["verifiable_pass_rate"]["cand"], 1.0, msg=str(rep))
            self.assertEqual(rep["ood_scale_pass_rate"], 1.0, msg=str(rep))
            self.assertEqual(rep["human_metrics"]["cand"]["heldout_top1"], 1.0, msg=str(rep))
            self.assertGreaterEqual(rep["candidate_metrics"]["distractor_abstain_rate"], 0.90)
            self.assertEqual(rep["candidate_metrics"]["base_nll_drift"], 0.0)
            gen5 = td_p / "novus_gen_5.pt"
            self.assertTrue(gen5.exists())
            self.assertEqual(oct(stat.S_IMODE(os.stat(gen5).st_mode)), "0o600")

        # Confirm live gen_4 artifact is untouched
        self.assertEqual(_sha12_file(live_gen4), live_sha_before)

    def test_05_anti_reward_hacking_synthesized_skill_rollback(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            bot = self._make_temp_gen4_bot(td_p)
            assert bot.neural_projector is not None and bot.skill_registry is not None
            sha_before = bot.neural_projector.state_sha256()

            for mode in ("corrupted", "memorized"):
                rep = bot.synthesize_skill(
                    "skill_compound_growth",
                    backend=MockSynthesizerBackend(mode=mode),
                    run_shadow_gate=True,
                    seed=42,
                )
                self.assertEqual(rep["decision"], "ROLLED_BACK", msg=f"{mode}: {rep}")
                self.assertEqual(bot.current_gen, 4)
                self.assertEqual(bot.neural_projector.state_sha256(), sha_before)
                self.assertIsNone(bot.skill_registry.lookup("skill_compound_growth"))
                self.assertFalse((td_p / "novus_gen_5.pt").exists())

    def test_06_discord_synthesize_guard_and_multihop_footer(self) -> None:
        cfg = LiveBotConfig(
            token="placeholder-tok",
            channel_id=42,
            owner_user_id=1,
            trusted_teacher_ids=frozenset({2}),
        )
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            mock_bot = _MockPhase5Bot()
            handler = CommandHandler(
                mock_bot,
                cfg,
                snapshot_path=td_p / "snap.pt",
                session_log_path=td_p / "sess.jsonl",
            )
            # PUBLIC user (999) denied
            self.assertIn("Denied", handler.handle_message(42, 999, "!synthesize skill_ohm_power") or "")

            # TRUSTED_TEACHER allowed
            r_syn = handler.handle_message(42, 2, "!synthesize skill_ohm_power") or ""
            self.assertIn("PROMOTED `skill_ohm_power`", r_syn)
            self.assertIn("gen_4 -> gen_5", r_syn)

            # Usage & unknown spec validation
            self.assertIn("Usage: `!synthesize", handler.handle_message(42, 1, "!synthesize") or "")
            self.assertIn("Unknown spec", handler.handle_message(42, 1, "!synthesize bogus_spec") or "")

            # !skills shows [BUILTIN]
            r_sk = handler.handle_message(42, 1, "!skills") or ""
            self.assertIn("[BUILTIN]", r_sk)

            # Multi-hop footer formatting
            r_ask = handler.handle_message(42, 1, "!ask Helion GPU wattage for 4 hours?") or ""
            self.assertIn(
                "`[path_b | neural_rsi | hops=2 | chain=Helion_GPU->skill_power_energy | "
                "mod=mod_power_energy_v1 | loops=1 | route=0.840 | 42.1 ms]`",
                r_ask,
            )


if __name__ == "__main__":
    unittest.main()
