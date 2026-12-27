"""Phase 4 proof tests: Observable GMN, Sleep salience aging, gen_3->gen_4 evolution & guards.

Covers:
  1. GMN CCM causal graph discovery (Lorenz '63 + uncoupled distractor), Sugihara simplex
     open-loop forecast & closed-loop generative rollout, 2x-4x OOD scale eval in float64,
     and DynamicalManifoldDomain disjoint templates + deterministic RK4 oracle.
  2. 40-cycle Wake/Sleep salience aging control on SolisAutoMitosisBank (D=64): 100% pinned
     core retention, >= 90% active working retention, >= 75% transient noise surgically evicted
     via exact oblique-nullspace forget, and ~0.0 collateral drift on surviving slots.
  3. Read-only dry-test on a temp copy of live logs/novus_gen_3.pt (2e22317d12a2) promoting
     gen_3 -> gen_4 across ProceduralSkillDomain + DynamicalManifoldDomain (ver_pass -> 1.00,
     ood == 1.00, human_top1 == 1.00, abs >= 0.92, drift == 0.0).
  4. Anti-reward-hacking rollback (corrupted multi-domain labels -> ROLLED_BACK, 0.0 SHA drift).
  5. Discord !memories / !pin / !unpin permission guards & salience tag formatting.
"""

from __future__ import annotations

import os
import shutil
import stat
import tempfile
import unittest
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from discord_lab import CommandHandler, DualBackendLabBot, LiveBotConfig
from helion.novus_gmn_domain import (
    DynamicalManifoldDomain,
    GMNSimplexModule,
    discover_gmn_graph,
    integrate_lorenz63,
)
from helion.novus_rsi_phase2 import CompositeVerifiableDomain, ProceduralSkillDomain, run_autonomous_evolution
from helion.novus_salience import SalienceLedger
from helion.solis_bank import SolisAutoMitosisBank


class _MockPhase4Bot:
    def __init__(self) -> None:
        self.backend = "path_b"
        self.key_encoder_name = "neural_rsi"
        self._pinned = {"Novus_trusted": True, "ep_1": False}

    def list_memories(self) -> dict[str, Any]:
        return {
            "count": 2,
            "snapshot_sha_prefix": "2e22317d12a2",
            "items": [
                {"fact_id": "Novus_trusted", "version": 1, "channel_id": 0, "text": "Vibin6up and IamLegion.", "pinned": True, "salience": 1.0, "hits": 5},
                {"fact_id": "ep_1", "version": 1, "channel_id": 0, "text": "Temporary note.", "pinned": self._pinned["ep_1"], "salience": 0.72, "hits": 1},
            ],
        }

    def pin_memory(self, fact_id: str) -> bool:
        if fact_id not in self._pinned:
            return False
        self._pinned[fact_id] = True
        return True

    def unpin_memory(self, fact_id: str) -> bool:
        if fact_id not in self._pinned:
            return False
        self._pinned[fact_id] = False
        return True


class TestNovusRSIPhase4(unittest.TestCase):
    def test_01_gmn_ccm_graph_simplex_and_ood(self) -> None:
        # 1. CCM causal graph recovery on Lorenz '63 + uncoupled sine/noise channel
        full = integrate_lorenz63([1.0, 1.0, 1.0], 3500, dt=0.01)[500:]
        rng = np.random.default_rng(7)
        t_ax = np.arange(full.shape[0], dtype=np.float64) * 0.01
        w_unc = np.sin(1.7 * t_ax) + 0.5 * np.cos(4.3 * t_ax) + 0.05 * rng.normal(size=full.shape[0])
        obs4 = np.column_stack([full, w_unc])
        graph = discover_gmn_graph(obs4, dim=5, tau=2, top_k=2, min_skill=0.50, n_eval=200)
        ccm = graph["ccm_matrix"]
        self.assertGreater(float(ccm[0, 1]), 0.90)
        self.assertGreater(float(ccm[1, 0]), 0.90)
        self.assertGreater(float(ccm[2, 0]), 0.90)
        self.assertLess(float(ccm[0, 3]), 0.40)
        self.assertLess(float(ccm[3, 0]), 0.40)

        # 2. GMNSimplexModule forecast + generative modes + 2x-4x OOD scale eval
        mod = GMNSimplexModule()
        ood = mod.ood_scale_eval(scale_factors=(2, 4), seed=101)
        self.assertEqual(ood["pass_rate"], 1.0, msg=str(ood))
        self.assertEqual(ood["dtype"], "float64")
        self.assertEqual(ood["max_loops_used"], 20)

        # 3. DynamicalManifoldDomain disjoint templates + deterministic RK4 oracle
        dom = DynamicalManifoldDomain()
        dom.assert_template_disjointness()
        tr_p = dom.sample_problems("train", n=4, seed=11)
        ev_p = dom.sample_problems("eval", n=4, seed=29)
        self.assertTrue({p.question for p in tr_p}.isdisjoint({p.question for p in ev_p}))
        for p in ev_p:
            sres = mod.run(p.question)
            self.assertIsNotNone(sres, msg=p.question)
            assert sres is not None
            ok, _ = dom.verify(p, sres.answer)
            self.assertTrue(ok, msg=f"{p.question} -> got {sres.answer}, exp {p.expected_text}")
            self.assertFalse(dom.verify(p, "I don't know yet.")[0])
            self.assertFalse(dom.verify(p, str(p.expected_value + 15.0))[0])

    def test_02_salience_40_cycle_aging_and_surgical_forgetting(self) -> None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        torch.manual_seed(17)
        q_mat, _ = torch.linalg.qr(torch.randn(64, 50, dtype=torch.float32, device=device))
        bank = SolisAutoMitosisBank(max_channels=16, key_dim=64, out_dim=8, device=device)
        bank.spawn_channel(torch.ones(64, device=device) / 8.0, reason="salience_test")

        core_ids = [f"core_{i}" for i in range(10)]
        active_ids = [f"active_{i}" for i in range(10)]
        noise_ids = [f"noise_{i}" for i in range(30)]
        all_ids = core_ids + active_ids + noise_ids
        keys = {fid: F.normalize(q_mat[:, idx], dim=0) for idx, fid in enumerate(all_ids)}
        labels = {fid: idx % 8 for idx, fid in enumerate(all_ids)}

        # Populate channel 0 with exact FP64 Woodbury solve
        ks_all = torch.stack([keys[f] for f in all_ids], dim=0)
        vs_all = F.one_hot(torch.tensor([labels[f] for f in all_ids], device=device), 8).float()
        bank.write_batch_woodbury(0, ks_all, vs_all)
        live_ids = set(all_ids)

        def _forget_slot(fid: str) -> dict[str, Any]:
            if fid not in live_ids:
                return {"action": "not_found"}
            live_ids.remove(fid)
            keep_ks = torch.stack([keys[f] for f in sorted(live_ids)], dim=0)
            stats = bank.rectify_oblique_nullspace(0, keys[fid], torch.zeros(8, device=device), keep_ks)
            return {
                "action": "forgotten",
                "fact_id": fid,
                "target_norm_after": float(stats["target_err_after_fp64"]),
                "keep_drift_fp64_max": float(stats["keep_drift_fp64_max"]),
            }

        with tempfile.TemporaryDirectory() as td:
            sal_path = Path(td) / "novus_salience.json"
            ledger = SalienceLedger(path=sal_path, gamma=0.95, evict_threshold=0.35, wake_boost=0.35, initial_salience=0.85)
            for fid in core_ids:
                ledger.register_slot(fid, pinned=True, save_now=False)
            for fid in active_ids:
                ledger.register_slot(fid, pinned=False, save_now=False)
            for fid in noise_ids:
                ledger.register_slot(fid, pinned=False, save_now=False)
            ledger.save()

            max_drift = 0.0
            for _ in range(40):
                # Wake phase: active slots get periodically recalled; noise slots stay unvisited
                for fid in active_ids:
                    ledger.record_wake_hit(fid, save_now=False)
                summary = ledger.sleep_prune(forget_fn=_forget_slot, active_fact_ids=list(live_ids))
                max_drift = max(max_drift, float(summary["max_keep_drift"]))

            core_kept = sum(1 for f in core_ids if f in live_ids)
            active_kept = sum(1 for f in active_ids if f in live_ids)
            noise_evicted = sum(1 for f in noise_ids if f not in live_ids)

            self.assertEqual(core_kept, len(core_ids))
            self.assertGreaterEqual(active_kept / len(active_ids), 0.90)
            self.assertGreaterEqual(noise_evicted / len(noise_ids), 0.75)
            self.assertLess(max_drift, 1e-5)
            self.assertEqual(oct(stat.S_IMODE(os.stat(sal_path).st_mode)), "0o600")

    def test_03_gen3_to_gen4_promotion_temp_copy_of_live(self) -> None:
        if not Path("logs/novus_gen_3.pt").exists():
            self.skipTest("live logs/novus_gen_3.pt not present")
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            for name in (
                "helion_lab_state.pt",
                "helion_lab_corrections.jsonl",
                "novus_evolution.jsonl",
                "novus_gen_3.pt",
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
            )
            bot.load_snapshot(td_p / "helion_lab_state.pt")
            for post_fid in ("skill_s2_loop", "skill_heat_capacity", "skill_kinetic_energy"):
                if post_fid in bot._records:
                    bot.forget(post_fid)
                    bot._base_keys.pop(post_fid, None)
            bot._recalibrate_neural_threshold()
            self.assertEqual(bot.current_gen, 3)

            rep = bot.autonomous_evolve(n_practice=12, n_eval=12, seed=42, multi_domain=True)
            self.assertEqual(rep["decision"], "PROMOTED", msg=str(rep))
            self.assertEqual(rep["from_gen"], 3)
            self.assertEqual(rep["to_gen"], 4)
            self.assertEqual(rep["verifiable_pass_rate"]["cand"], 1.0)
            self.assertEqual(rep["ood_scale_pass_rate"], 1.0)
            self.assertEqual(rep["human_metrics"]["cand"]["heldout_top1"], 1.0)
            self.assertGreaterEqual(rep["candidate_metrics"]["distractor_abstain_rate"], 0.92)
            self.assertEqual(rep["candidate_metrics"]["base_nll_drift"], 0.0)
            gen4_path = td_p / "novus_gen_4.pt"
            self.assertTrue(gen4_path.exists())
            self.assertEqual(oct(stat.S_IMODE(os.stat(gen4_path).st_mode)), "0o600")

    def test_04_anti_reward_hacking_corrupted_rollback(self) -> None:
        if not Path("logs/novus_gen_3.pt").exists():
            self.skipTest("live logs/novus_gen_3.pt not present")
        comp_dom = CompositeVerifiableDomain([ProceduralSkillDomain(), DynamicalManifoldDomain()])
        fams = list(comp_dom.rule_cards().keys())
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            for name in ("helion_lab_state.pt", "helion_lab_corrections.jsonl", "novus_evolution.jsonl", "novus_gen_3.pt"):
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
                practice_buffer_path=td_p / "practice.jsonl",
                salience_path=td_p / "novus_salience.json",
            )
            bot.load_snapshot(td_p / "helion_lab_state.pt")
            assert bot.neural_projector is not None
            sha3 = bot.neural_projector.state_sha256()

            probs = comp_dom.sample_problems("train", n=12, seed=42)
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
                domain=comp_dom,
                n_practice=12,
                n_eval=12,
                seed=42,
                practice_buffer_path=td_p / "practice.jsonl",
                train_override_pairs=corrupted,
            )
            self.assertEqual(rep["decision"], "ROLLED_BACK", msg=str(rep))
            self.assertEqual(rep["to_gen"], 3)
            self.assertEqual(bot.neural_projector.state_sha256(), sha3)
            self.assertFalse((td_p / "novus_gen_4.pt").exists())

    def test_05_discord_memories_pin_unpin_guards(self) -> None:
        cfg = LiveBotConfig(token="placeholder-tok", channel_id=42, owner_user_id=1, trusted_teacher_ids=frozenset({2}))
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            handler = CommandHandler(
                _MockPhase4Bot(),
                cfg,
                snapshot_path=td_p / "snap.pt",
                session_log_path=td_p / "sess.jsonl",
            )
            # PUBLIC user (999) denied on !memories, !pin, !unpin
            for cmd in ("!memories", "!pin ep_1", "!unpin ep_1"):
                self.assertIn("Denied", handler.handle_message(42, 999, cmd) or "")

            rm = handler.handle_message(42, 2, "!memories") or ""
            self.assertIn("count=2", rm)
            self.assertIn("[PIN]", rm)
            self.assertIn("[sal=0.72]", rm)

            rp = handler.handle_message(42, 2, "!pin ep_1") or ""
            self.assertIn("Pinned `ep_1`", rp)
            rm2 = handler.handle_message(42, 1, "!memories") or ""
            self.assertNotIn("[sal=0.72]", rm2)

            ru = handler.handle_message(42, 1, "!unpin ep_1") or ""
            self.assertIn("Unpinned `ep_1`", ru)
            self.assertIn("Record not found", handler.handle_message(42, 1, "!pin nonexistent") or "")


if __name__ == "__main__":
    unittest.main()
