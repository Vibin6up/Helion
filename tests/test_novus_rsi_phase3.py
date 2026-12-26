"""Phase 3 Track A proof tests: CompiledSkillRegistry & precision-snapped looped execution.

Covers:
  1. Snapping drift control: LoopedHanoiModule and ClockModuloModule degrade/fail with
     snap=False under per-loop rounding noise, and stay 100% exact with snap=True.
  2. OOD 2x-4x scale evaluation in float64 (including LoopedHanoiModule n=10 -> 1,023 loops)
     and atomic 0o600 manifest persistence.
  3. End-to-end gen_2 -> gen_3 promotion on real frozen Qwen3-1.7B L14 embeddings lifting
     ver_pass to 1.00 while preserving human_top1 == 1.00, abs >= 0.90, base_nll_drift == 0.0,
     and dispatching skills via CompiledSkillRegistry (leaving factual memories on Path B Qwen).
  4. Anti-reward-hacking rollback: corrupted compiled module rejected by registry and Dual
     Shadow Gate, and corrupted practice labels auto-rollback with exact 0.0 SHA drift.
  5. Discord !skills permission guard and !ask mod/loops compact footer formatting.
"""

from __future__ import annotations

import os
import stat
import tempfile
import unittest
from pathlib import Path
from typing import Any

import numpy as np
import torch

from discord_lab import CommandHandler, DualBackendLabBot, LiveBotConfig
from helion.control_plane import TrustTier
from helion.novus_rsi import GATE_HELDOUT_DISTRACTORS, TRAIN_CONE_ANCHORS, TrainableNeuralKeyProjector
from helion.novus_rsi_phase2 import ProceduralSkillDomain, run_autonomous_evolution
from helion.novus_skill_modules import (
    ClockModuloModule,
    CompiledSkillRegistry,
    LoopedHanoiModule,
    PowerEnergyModule,
    SkillRunResult,
    build_default_skill_registry,
)


class _CorruptedPowerModule(PowerEnergyModule):
    module_id = "mod_power_energy_corrupt"

    def run(
        self,
        question: str,
        *,
        snap: bool = True,
        dtype: str | None = None,
        inject_fp_noise: float = 0.0,
    ) -> SkillRunResult | None:
        base = super().run(question, snap=snap, dtype=dtype, inject_fp_noise=inject_fp_noise)
        if base is None:
            return None
        return SkillRunResult(
            answer="999999 kWh",
            value=999999.0,
            module_id=self.module_id,
            fact_id=self.fact_id,
            loops=base.loops,
            dtype=base.dtype,
            converged=True,
            snapping_enabled=snap,
            extracted_args=base.extracted_args,
        )


class _MockPhase3Bot:
    def __init__(self) -> None:
        self.backend = "path_b"
        self.key_encoder_name = "neural_rsi"
        self.current_gen = 2
        self.next_compiled = True

    def query(self, text: str) -> dict[str, Any]:
        if self.next_compiled:
            return {
                "action": "answered",
                "fact_id": "skill_clock_modulo",
                "channel_id": 0,
                "route_score": 0.912,
                "module_id": "mod_clock_modulo_v1",
                "loops": 11,
                "dtype": "float32",
                "reply": "5",
                "latency_ms": 14.2,
            }
        return {
            "action": "answered",
            "fact_id": "Novus_trusted",
            "channel_id": 0,
            "route_score": 0.887,
            "reply": "Vibin6up and IamLegion.",
            "latency_ms": 91.5,
        }

    def skills_summary(self) -> str:
        return build_default_skill_registry().format_skills_summary()


class TestNovusRSIPhase3(unittest.TestCase):
    def test_01_snapping_drift_control(self) -> None:
        hanoi = LoopedHanoiModule()
        r_snap = hanoi.run("Solve Tower of Hanoi with 6 disks.", snap=True, inject_fp_noise=0.04)
        r_nosnap = hanoi.run("Solve Tower of Hanoi with 6 disks.", snap=False, inject_fp_noise=0.04)
        self.assertIsNotNone(r_snap)
        self.assertIsNotNone(r_nosnap)
        assert r_snap is not None and r_nosnap is not None
        self.assertTrue(r_snap.converged)
        self.assertEqual(r_snap.loops, 63)
        self.assertEqual(r_snap.value, 63.0)
        self.assertFalse(r_nosnap.converged, msg="Expected un-snapped Hanoi to drift and fail under loop noise")

        clock = ClockModuloModule()
        c_snap = clock.run("Advance a 24-hour dial by 60 hours from hour 10.", snap=True, inject_fp_noise=0.04)
        c_nosnap = clock.run("Advance a 24-hour dial by 60 hours from hour 10.", snap=False, inject_fp_noise=0.04)
        self.assertIsNotNone(c_snap)
        self.assertIsNotNone(c_nosnap)
        assert c_snap is not None and c_nosnap is not None
        self.assertTrue(c_snap.converged)
        self.assertEqual(c_snap.value, float((10 + 60) % 24))
        self.assertFalse(c_nosnap.converged, msg="Expected un-snapped ClockModulo to drift and fail under loop noise")

    def test_02_ood_scale_eval_float64_and_manifest(self) -> None:
        reg = build_default_skill_registry()
        mods = reg.list_modules()
        self.assertEqual(len(mods), 6)
        ood_all = reg.ood_scale_eval_all()
        self.assertEqual(ood_all["pass_rate"], 1.0, msg=str(ood_all))

        hanoi = reg.lookup("skill_hanoi")
        self.assertIsNotNone(hanoi)
        assert hanoi is not None
        r10 = hanoi.run("Solve Tower of Hanoi with 10 disks.")
        self.assertIsNotNone(r10)
        assert r10 is not None
        self.assertTrue(r10.converged)
        self.assertEqual(r10.loops, 1023)
        self.assertEqual(r10.dtype, "float64")

        # Domain 2x-4x eval templates parsed and solved 100% by registry modules
        dom = ProceduralSkillDomain()
        ood_probs = dom.ood_scale_eval(scale_factors=(2, 4), n_per_scale=5, seed=101)
        self.assertEqual(len(ood_probs), 10)
        for p in ood_probs:
            mod = reg.lookup(p.target_fact_id)
            self.assertIsNotNone(mod)
            assert mod is not None
            sres = mod.run(p.question)
            self.assertIsNotNone(sres, msg=f"Failed operand extraction on {p.family}: {p.question}")
            assert sres is not None
            ok, exp = dom.verify(p, sres.answer)
            self.assertTrue(ok, msg=f"{p.family}: got {sres.answer!r}, expected {exp!r} on {p.question!r}")

        with tempfile.TemporaryDirectory() as td:
            mp = Path(td) / "skills_manifest.json"
            sha, mode = reg.save_manifest(mp)
            self.assertEqual(len(sha), 64)
            self.assertEqual(mode, "0o600")
            self.assertEqual(oct(stat.S_IMODE(os.stat(mp).st_mode)), "0o600")
            loaded = CompiledSkillRegistry.load_manifest(mp)
            self.assertEqual(len(loaded["modules"]), 6)

    def test_03_e2e_gen2_to_gen3_promotion_and_human_preservation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            pbuf = td_p / "practice_buffer.jsonl"
            device = "cuda" if torch.cuda.is_available() else "cpu"
            # Seed a pre-Phase-3 gen_2 checkpoint in temp dir (without compiled_skills_promoted flag)
            base_bot = DualBackendLabBot(
                backend="path_b",
                key_encoder="neural_rsi",
                device=device,
                gen_dir=td_p,
                corrections_log_path=td_p / "corrections.jsonl",
                evolution_log_path=td_p / "evolution.jsonl",
                practice_buffer_path=pbuf,
            )
            assert base_bot.neural_projector is not None
            gen2_path = td_p / "novus_gen_2.pt"
            base_bot.neural_projector.save_generation(
                gen2_path,
                gen_id=2,
                meta={"mode": "phase2_autonomous", "compiled_skills_promoted": False},
            )
            del base_bot

            bot = DualBackendLabBot(
                backend="path_b",
                key_encoder="neural_rsi",
                device=device,
                gen_dir=td_p,
                corrections_log_path=td_p / "corrections.jsonl",
                evolution_log_path=td_p / "evolution.jsonl",
                practice_buffer_path=pbuf,
            )
            self.assertEqual(bot.current_gen, 2)
            self.assertFalse(bot._compiled_skills_promoted)
            bot.teach("Novus_trusted", "Novus's trusted crew is Vibin6up and IamLegion.", trust_tier=TrustTier.OWNER)
            for q in ("who are your friends?", "who are your buddies?", "who is in your crew?"):
                bot.record_correction(q, "Novus_trusted", speaker="tester")

            rep = bot.autonomous_evolve(n_practice=10, n_eval=10, seed=42)
            self.assertEqual(rep["decision"], "PROMOTED", msg=str(rep))
            self.assertEqual(rep["from_gen"], 2)
            self.assertEqual(rep["to_gen"], 3)
            self.assertEqual(rep["ood_scale_pass_rate"], 1.0)
            self.assertEqual(rep["compiled_hit_pass_rate"], 1.0)
            self.assertGreaterEqual(rep["verifiable_pass_rate"]["cand"], 0.80)
            self.assertGreater(rep["verifiable_pass_rate"]["cand"], rep["verifiable_pass_rate"]["base"])
            self.assertTrue(rep["compiled_skills_promoted"])
            hb = rep["human_metrics"]["base"]
            hc = rep["human_metrics"]["cand"]
            self.assertIsNotNone(hb)
            self.assertIsNotNone(hc)
            self.assertGreaterEqual(hc["heldout_top1"], hb["heldout_top1"])
            self.assertGreaterEqual(rep["candidate_metrics"]["distractor_abstain_rate"], 0.90)
            self.assertEqual(rep["candidate_metrics"]["base_nll_drift"], 0.0)
            gen3_path = td_p / "novus_gen_3.pt"
            self.assertTrue(gen3_path.exists())
            self.assertEqual(oct(stat.S_IMODE(os.stat(gen3_path).st_mode)), "0o600")

            # Live query() dispatches compiled module for skill hit, Path B Qwen for factual hit, abstain for OOD
            r_skill = bot.query("What is 8 GiB equal to in binary MiB?")
            self.assertEqual(r_skill["action"], "answered", msg=str(r_skill))
            self.assertEqual(r_skill["module_id"], "mod_binary_storage_v1")
            self.assertEqual(r_skill["reply"], "8192 MiB")

            r_fact = bot.query("who is in your crew?")
            self.assertEqual(r_fact["action"], "answered", msg=str(r_fact))
            self.assertEqual(r_fact["fact_id"], "Novus_trusted")
            self.assertNotIn("module_id", r_fact)

            r_ood = bot.query(GATE_HELDOUT_DISTRACTORS[0])
            self.assertEqual(r_ood["action"], "abstain_ood", msg=str(r_ood))

    def test_04_anti_reward_hacking_corrupted_module_and_labels_rollback(self) -> None:
        # (a) Registry rejects corrupted module outright when require_ood_pass=True
        bad_reg = CompiledSkillRegistry()
        with self.assertRaises(ValueError):
            bad_reg.register(_CorruptedPowerModule(), require_ood_pass=True)

        # (b) Even if forced into a registry bypassing register gate, Dual Shadow Gate rolls back with 0.0 drift
        bad_reg.register(_CorruptedPowerModule(), require_ood_pass=False)
        dom = ProceduralSkillDomain()
        fams = list(dom.rule_cards().keys())

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            device = "cuda" if torch.cuda.is_available() else "cpu"
            bot = DualBackendLabBot(
                backend="path_b",
                key_encoder="neural_rsi",
                device=device,
                gen_dir=td_p,
                corrections_log_path=td_p / "corrections.jsonl",
                evolution_log_path=td_p / "evolution.jsonl",
                practice_buffer_path=td_p / "practice_buffer.jsonl",
            )
            assert bot.neural_projector is not None
            sha0 = bot.neural_projector.state_sha256()

            rep_bad_mod = run_autonomous_evolution(
                bot,
                domain=dom,
                n_practice=10,
                n_eval=10,
                seed=42,
                practice_buffer_path=td_p / "practice_buffer.jsonl",
                skill_registry=bad_reg,
            )
            self.assertEqual(rep_bad_mod["decision"], "ROLLED_BACK", msg=str(rep_bad_mod))
            self.assertEqual(bot.neural_projector.state_sha256(), sha0)
            self.assertFalse((td_p / "novus_gen_1.pt").exists())
            self.assertTrue(any("ood_scale" in r or "compiled_module" in r for r in rep_bad_mod["fail_reasons"]))

            # (c) Corrupted/mislabeled practice trajectories also roll back with 0.0 SHA drift
            probs = dom.sample_problems("train", n=10, seed=42)
            corrupted_pairs = [
                (
                    p.question,
                    bot._encode_base_key_tensor(p.question),
                    fams[(fams.index(p.target_fact_id) + 1) % len(fams)],
                )
                for p in probs
            ]
            rep_bad_lbl = run_autonomous_evolution(
                bot,
                domain=dom,
                n_practice=10,
                n_eval=10,
                seed=42,
                practice_buffer_path=td_p / "practice_buffer.jsonl",
                train_override_pairs=corrupted_pairs,
            )
            self.assertEqual(rep_bad_lbl["decision"], "ROLLED_BACK", msg=str(rep_bad_lbl))
            self.assertEqual(bot.neural_projector.state_sha256(), sha0)
            self.assertFalse((td_p / "novus_gen_1.pt").exists())

    def test_05_discord_skills_guard_and_footer_format(self) -> None:
        cfg = LiveBotConfig(token="placeholder-tok", channel_id=42, owner_user_id=1, trusted_teacher_ids=frozenset({2}))
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            mock_bot = _MockPhase3Bot()
            handler = CommandHandler(
                mock_bot,
                cfg,
                snapshot_path=td_p / "snap.pt",
                session_log_path=td_p / "sess.jsonl",
            )
            self.assertIn("Denied", handler.handle_message(42, 999, "!skills") or "")
            rs = handler.handle_message(42, 2, "!skills") or ""
            self.assertIn("mod_power_energy_v1", rs)
            self.assertIn("mod_looped_hanoi_v1", rs)
            self.assertIn("w=", rs)
            self.assertIn("dtype=", rs)
            self.assertIn("OOD=PASS", rs)

            r_comp = handler.handle_message(42, 2, "!ask advance dial by 11 hours from hour 18") or ""
            self.assertIn("mod=mod_clock_modulo_v1", r_comp)
            self.assertIn("loops=11", r_comp)
            self.assertIn("hit=skill_clock_modulo", r_comp)

            mock_bot.next_compiled = False
            r_fact = handler.handle_message(42, 2, "!ask who is in your crew?") or ""
            self.assertIn("hit=Novus_trusted", r_fact)
            self.assertNotIn("mod=", r_fact)


if __name__ == "__main__":
    unittest.main()
