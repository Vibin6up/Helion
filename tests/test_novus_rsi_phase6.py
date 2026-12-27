"""Phase 6 proof tests (clean-room Metric-Polar+WSD, 128-loop dyadic S^2, INT8/Q1.15, UnifiedSearchTree).

All tests run strictly inside tempfile.TemporaryDirectory(); live logs/novus_gen_4.pt is NEVER mutated.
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

import numpy as np
import torch

from discord_lab import CommandHandler, DualBackendLabBot, LiveBotConfig
from helion.control_plane import TrustTier
from helion.novus_gmn_domain import DynamicalManifoldDomain
from helion.novus_polar_opt import (
    SWAAccumulator,
    WSDCooldownScheduler,
    benchmark_polar_vs_adamw_looped_s2,
    benchmark_polar_vs_adamw_neural_rsi,
)
from helion.novus_rsi_phase2 import CompositeVerifiableDomain, ProceduralSkillDomain
from helion.novus_s2_loop import (
    GenericLyapunovHalter,
    LoopedS2PathModule,
    S2LoopVerifiableDomain,
    verify_s2_unitarity,
)
from helion.novus_skill_modules import build_default_skill_registry, register_phase6_skills
from helion.novus_tree_planner import TreePlanVerifiableDomain, UnifiedSearchTree


class _MockPhase6Bot:
    def __init__(self) -> None:
        self.backend = "path_b"
        self.key_encoder_name = "neural_rsi"
        self.current_gen = 4

    def plan_query(self, text: str) -> dict[str, Any]:
        return {
            "action": "answered",
            "hops": 3,
            "tree_nodes": 5,
            "chain": ["Helion_GPU", "skill_power_energy", "skill_linear_scaling"],
            "source_fact_id": "Helion_GPU",
            "fact_id": "skill_linear_scaling",
            "channel_id": 1,
            "route_score": 0.72,
            "module_id": "mod_power_energy_v1->mod_linear_scaling_v1",
            "loops": 2,
            "dtype": "float64",
            "reply": "33 kWh",
            "latency_ms": 58.4,
        }

    def opt_bench(self) -> dict[str, Any]:
        return {
            "looped_s2": {"adamw_loss": 0.0123, "polar_loss": 0.0041},
            "neural_rsi": {
                "skipped": False,
                "adamw": {"distractor_max_cos": 0.450, "heldout_top1": 1.0},
                "metric_polar": {"distractor_max_cos": 0.410, "heldout_top1": 1.0},
            },
        }


def _sha12_state(path: Path) -> str:
    d = torch.load(path, map_location="cpu", weights_only=False)
    return str(d["state_sha256"])[:12]


class TestNovusRSIPhase6(unittest.TestCase):
    def _make_temp_gen4_bot(self, td_p: Path) -> DualBackendLabBot:
        src_gen4 = Path("logs/novus_gen_4.pt")
        if not src_gen4.exists():
            self.skipTest("live logs/novus_gen_4.pt not present")
        for name in (
            "helion_lab_state.pt",
            "helion_lab_corrections.jsonl",
            "novus_evolution.jsonl",
            "novus_gen_4.pt",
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
        for post_fid in ("skill_heat_capacity", "skill_kinetic_energy"):
            if post_fid in bot._records:
                bot.forget(post_fid)
                bot._base_keys.pop(post_fid, None)
        bot._recalibrate_neural_threshold()
        if "Helion_GPU" not in bot._records:
            bot.teach("Helion_GPU", "Helion's GPU wattage cap is 275 W.", trust_tier=TrustTier.OWNER)
        return bot

    def test_01_dyadic_s2_unitarity_generic_halting_and_quant_parity(self) -> None:
        # 1. 128-loop dyadic S^2 unitarity in float64
        u = verify_s2_unitarity(loops=128, seed=42, dtype="float64")
        self.assertTrue(u["passed"], msg=str(u))
        self.assertLessEqual(u["max_norm_err"], 1e-12)

        # 2. Critically damped GENERIC Lyapunov energy halting (monotonic non-increasing)
        halter = GenericLyapunovHalter(stiffness=1.0, dt=0.25, tol=1e-7)
        s0 = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        sg = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        rel = halter.run_damped_s2_relaxation(s0, sg, max_loops=128)
        self.assertTrue(rel["converged"], msg=str(rel))
        self.assertTrue(rel["monotonic_non_increasing"], msg=str(rel))
        self.assertLess(rel["halted_at"], 128)
        self.assertLessEqual(rel["max_norm_err"], 1e-12)
        self.assertLess(rel["final_energy"], rel["initial_energy"] * 1e-3)

        # 3. LoopedS2PathModule OOD 2x-4x exactness + INT8 & Q1.15 parity (<= 0.5% delta)
        mod = LoopedS2PathModule()
        r_fp64 = mod.ood_scale_eval(scale_factors=(2, 4), seed=101, quant_mode="none")
        r_int8 = mod.ood_scale_eval(scale_factors=(2, 4), seed=101, quant_mode="int8")
        r_q15 = mod.ood_scale_eval(scale_factors=(2, 4), seed=101, quant_mode="q15")
        self.assertEqual(r_fp64["pass_rate"], 1.0, msg=str(r_fp64))
        self.assertLessEqual(r_fp64["max_norm_err"], 1e-12)
        self.assertLessEqual(abs(r_fp64["pass_rate"] - r_int8["pass_rate"]), 0.005, msg=str(r_int8))
        self.assertLessEqual(abs(r_fp64["pass_rate"] - r_q15["pass_rate"]), 0.005, msg=str(r_q15))

        # 4. Registry extension does not alter 7-module Phase 3 default
        reg_def = build_default_skill_registry()
        self.assertEqual(len(reg_def.list_modules()), 7)
        register_phase6_skills(reg_def)
        self.assertEqual(len(reg_def.list_modules()), 8)

    def test_02_metric_polar_wsd_vs_adamw_head_to_head(self) -> None:
        # 1. WSD cooldown curve sanity: stable 1.0 -> cool 1 - sqrt(q) -> min_lr_ratio
        p = torch.nn.Parameter(torch.zeros(4, 4))
        opt = torch.optim.SGD([p], lr=1.0)
        wsd = WSDCooldownScheduler(opt, total_steps=100, cooldown_frac=0.30, min_lr_ratio=0.10)
        self.assertAlmostEqual(wsd.lr_scale(70), 1.0, places=6)
        self.assertLess(wsd.lr_scale(85), 0.70)
        self.assertAlmostEqual(wsd.lr_scale(100), 0.10, places=6)

        # 2. Compact looped-S^2 anisotropic benchmark (polar matches or beats AdamW, 0.0 drift)
        s2_bench = benchmark_polar_vs_adamw_looped_s2(seed=42, steps=90)
        self.assertEqual(s2_bench["base_nll_drift"], 0.0)
        self.assertTrue(s2_bench["polar_wins_or_ties"], msg=str(s2_bench))

        # 3. Read-only neural_rsi shadow cone-margin probe (live gen_4 untouched)
        with tempfile.TemporaryDirectory() as td:
            bot = self._make_temp_gen4_bot(Path(td))
            assert bot.neural_projector is not None
            sha0 = bot.neural_projector.state_sha256()
            rsi_bench = benchmark_polar_vs_adamw_neural_rsi(bot, seed=42)
            self.assertFalse(rsi_bench.get("skipped", False), msg=str(rsi_bench))
            self.assertEqual(rsi_bench["base_nll_drift"], 0.0)
            self.assertTrue(rsi_bench["live_projector_untouched"])
            self.assertEqual(bot.neural_projector.state_sha256(), sha0)

    def test_03_unified_tree_3hop_chaining_fail_closed_and_cache(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            bot = self._make_temp_gen4_bot(Path(td))
            q3 = "If Helion's GPU runs at its wattage cap for 4 hours, how many kWh does it consume across 30 days?"
            res = bot.plan_query(q3)
            self.assertEqual(res["action"], "answered", msg=str(res))
            self.assertEqual(res.get("hops"), 3, msg=str(res))
            self.assertEqual(res.get("chain"), ["Helion_GPU", "skill_power_energy", "skill_linear_scaling"])
            self.assertGreaterEqual(int(res.get("tree_nodes", 0)), 3)
            self.assertAlmostEqual(float(res["reply"].split()[0]), 33.0, places=4)
            trace = res.get("working_memory_trace", {})
            self.assertAlmostEqual(float(trace.get("context_norm", 0.0)), 1.0, places=6)
            self.assertEqual(len(trace.get("hops", [])), 3)

            # Transposition cache efficiency vs uncached split rollouts
            cmp = UnifiedSearchTree.compare_unified_vs_split_rollouts(
                bot,
                [
                    q3,
                    "If Helion's GPU runs at its wattage cap for 4 hours, how many kWh does it consume across 30 days?",
                    "If Helion's GPU runs at its wattage cap for 4 hours, how many kWh does it consume across 10 days?",
                ],
            )
            self.assertGreater(cmp["unified_cache_hits"], 0, msg=str(cmp))
            self.assertLess(cmp["unified_nodes_expanded"], cmp["split_nodes_expanded"], msg=str(cmp))

            # Unseen entity MUST fail closed
            q_unseen = "If Orion-9's GPU runs at its wattage cap for 4 hours, how many kWh does it consume across 30 days?"
            self.assertEqual(bot.plan_query(q_unseen)["action"], "abstain_ood")

            # Forget Hop 1 anchor -> strict fail-closed abstain_ood
            self.assertEqual(bot.forget("Helion_GPU")["action"], "forgotten")
            self.assertEqual(bot.plan_query(q3)["action"], "abstain_ood")

    def test_04_gen4_to_gen5_phase6_promotion_temp_copy_of_live(self) -> None:
        live_gen4 = Path("logs/novus_gen_4.pt")
        if not live_gen4.exists():
            self.skipTest("live logs/novus_gen_4.pt not present")
        sha_before = _sha12_state(live_gen4)

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            bot = self._make_temp_gen4_bot(td_p)
            comp = CompositeVerifiableDomain(
                [
                    ProceduralSkillDomain(),
                    DynamicalManifoldDomain(),
                    S2LoopVerifiableDomain(),
                ]
            )
            rep = bot.autonomous_evolve(n_practice=12, n_eval=12, seed=42, domain=comp)
            self.assertEqual(rep["decision"], "PROMOTED", msg=str(rep))
            self.assertEqual(rep["from_gen"], 4)
            self.assertEqual(rep["to_gen"], 5)
            self.assertEqual(rep["candidate_metrics"]["heldout_top1"], 1.0, msg=str(rep))
            self.assertGreaterEqual(rep["verifiable_pass_rate"]["cand"], 0.91, msg=str(rep))
            self.assertEqual(rep["ood_scale_pass_rate"], 1.0, msg=str(rep))
            self.assertEqual(rep["human_metrics"]["cand"]["heldout_top1"], 1.0, msg=str(rep))
            self.assertGreaterEqual(rep["candidate_metrics"]["distractor_abstain_rate"], 0.92, msg=str(rep))
            self.assertEqual(rep["candidate_metrics"]["base_nll_drift"], 0.0)
            gen5 = td_p / "novus_gen_5.pt"
            self.assertTrue(gen5.exists())
            self.assertEqual(oct(stat.S_IMODE(os.stat(gen5).st_mode)), "0o600")

            # Verify promoted gen_5 bot also executes a live 3-hop Fact->Skill->Skill plan cleanly
            p3 = bot.plan_query(
                "If Helion's GPU runs at its wattage cap for 4 hours, how many kWh does it consume across 30 days?"
            )
            self.assertEqual(p3["action"], "answered", msg=str(p3))
            self.assertEqual(p3.get("hops"), 3, msg=str(p3))
            self.assertAlmostEqual(float(p3["reply"].split()[0]), 33.0, places=4)

        self.assertEqual(_sha12_state(live_gen4), sha_before)

    def test_05_anti_reward_hacking_phase6_rollback(self) -> None:
        from helion.novus_rsi_phase2 import run_autonomous_evolution

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            bot = self._make_temp_gen4_bot(td_p)
            assert bot.neural_projector is not None
            sha_before = bot.neural_projector.state_sha256()
            comp = CompositeVerifiableDomain(
                [
                    ProceduralSkillDomain(),
                    DynamicalManifoldDomain(),
                    S2LoopVerifiableDomain(),
                    TreePlanVerifiableDomain(),
                ]
            )
            fams = list(comp.rule_cards().keys())
            probs = comp.sample_problems("train", n=12, seed=42)
            corrupted = [
                (
                    p.question,
                    bot._encode_base_key_tensor(p.question),
                    fams[(fams.index(p.target_fact_id) + 1) % len(fams)],
                )
                for p in probs
            ]
            rep = run_autonomous_evolution(
                bot,
                domain=comp,
                n_practice=12,
                n_eval=12,
                seed=42,
                practice_buffer_path=td_p / "practice.jsonl",
                train_override_pairs=corrupted,
            )
            self.assertEqual(rep["decision"], "ROLLED_BACK", msg=str(rep))
            self.assertEqual(bot.current_gen, 4)
            self.assertEqual(bot.neural_projector.state_sha256(), sha_before)
            self.assertFalse((td_p / "novus_gen_5.pt").exists())

    def test_06_discord_plan_guard_and_3hop_footer(self) -> None:
        cfg = LiveBotConfig(
            token="placeholder-tok",
            channel_id=42,
            owner_user_id=1,
            trusted_teacher_ids=frozenset({2}),
        )
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            handler = CommandHandler(
                _MockPhase6Bot(),
                cfg,
                snapshot_path=td_p / "snap.pt",
                session_log_path=td_p / "sess.jsonl",
            )
            # PUBLIC user (999) denied
            self.assertIn("Denied", handler.handle_message(42, 999, "!plan Helion GPU 4h across 30 days") or "")
            self.assertIn("Denied", handler.handle_message(42, 999, "!opt_bench") or "")

            # TRUSTED_TEACHER allowed with exact 3-hop footer
            rp = handler.handle_message(42, 2, "!plan Helion GPU 4h across 30 days") or ""
            self.assertIn("33 kWh", rp)
            self.assertIn(
                "`[path_b | neural_rsi | hops=3 | tree_nodes=5 | "
                "chain=Helion_GPU->skill_power_energy->skill_linear_scaling | "
                "mod=mod_power_energy_v1->mod_linear_scaling_v1 | 58.4 ms]`",
                rp,
            )

            ro = handler.handle_message(42, 1, "!opt_bench") or ""
            self.assertIn("metric_polar+WSD", ro)
            self.assertIn("drift=`0.00e+00`", ro)

    def test_07_gen5_to_gen6_live_multidomain_evolve_temp_copy(self) -> None:
        live_gen5 = Path("logs/novus_gen_5.pt")
        if not live_gen5.exists():
            self.skipTest("live logs/novus_gen_5.pt not present")
        sha_before = _sha12_state(live_gen5)

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            for name in (
                "helion_lab_state.pt",
                "helion_lab_corrections.jsonl",
                "novus_evolution.jsonl",
                "novus_gen_5.pt",
                "novus_synthesized_skills.json",
                "novus_salience.json",
                "novus_practice_buffer.jsonl",
            ):
                src = Path("logs") / name
                if src.exists():
                    shutil.copy2(src, td_p / name)
            syn_tmp = td_p / "novus_synthesized_skills.json"
            if syn_tmp.exists():
                import json as _json
                _d = _json.loads(syn_tmp.read_text(encoding="utf-8"))
                _d["skills"] = [s for s in _d.get("skills", []) if s.get("spec_id") != "skill_heat_capacity"]
                syn_tmp.write_text(_json.dumps(_d, indent=2) + "\n", encoding="utf-8")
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
            self.assertEqual(bot.current_gen, 5)

            rep = bot.autonomous_evolve(n_practice=8, n_eval=8, seed=42, multi_domain=True)
            self.assertIn("skill_s2_loop", bot._records)
            self.assertIn("s2_loop_dynamics", rep["domain"])
            self.assertEqual(rep["decision"], "PROMOTED", msg=str(rep))
            self.assertEqual(rep["from_gen"], 5)
            self.assertEqual(rep["to_gen"], 6)
            self.assertEqual(rep["verifiable_pass_rate"]["cand"], 1.0, msg=str(rep))
            self.assertEqual(rep["ood_scale_pass_rate"], 1.0, msg=str(rep))
            self.assertEqual(rep["human_metrics"]["cand"]["heldout_top1"], 1.0, msg=str(rep))
            self.assertGreaterEqual(rep["candidate_metrics"]["distractor_abstain_rate"], 0.92, msg=str(rep))
            self.assertEqual(rep["candidate_metrics"]["base_nll_drift"], 0.0)
            gen6 = td_p / "novus_gen_6.pt"
            self.assertTrue(gen6.exists())
            self.assertEqual(oct(stat.S_IMODE(os.stat(gen6).st_mode)), "0o600")

        self.assertEqual(_sha12_state(live_gen5), sha_before)


if __name__ == "__main__":
    unittest.main()
