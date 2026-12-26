"""Phase 2 Autonomous Verifiable-Domain RSI proof tests for Novus.

Covers:
  1. Zero overlap between train and eval phrasing templates across all 5 skill families
     + safe deterministic verifier (no eval(), no LLM-as-a-judge).
  2. End-to-end autonomous evolution (gen_0 -> gen_1) on real frozen Qwen3-1.7B L14 embeddings
     with unseen procedural phrasings/numbers while preserving a human-taught memory
     (Novus_trusted) and >= 90% unseen distractor abstention.
  3. Anti-reward-hacking negative control: corrupted/mislabeled practice trajectories trigger
     automatic rollback with exact 0.0 SHA drift.
  4. Discord command guards & compact formatting (!practice, !evolve, !lineage).
"""

from __future__ import annotations

import os
import stat
import tempfile
import unittest
from pathlib import Path
from typing import Any

import torch

from discord_lab import CommandHandler, DualBackendLabBot, LiveBotConfig
from helion.control_plane import TrustTier
from helion.novus_rsi_phase2 import (
    ProceduralSkillDomain,
    run_autonomous_evolution,
)


class _MockPhase2Bot:
    def __init__(self) -> None:
        self.backend = "path_b"
        self.key_encoder_name = "neural_rsi"
        self.current_gen = 1
        self.last_practice_n = 0
        self.should_rollback = False

    def practice_round(self, n_tasks: int = 8, seed: int | None = None) -> dict[str, Any]:
        self.last_practice_n = int(n_tasks)
        return {
            "action": "practice_complete",
            "passed": 6,
            "total": int(n_tasks),
            "misses_logged": max(0, int(n_tasks) - 6),
            "buffer_total": 12,
            "elapsed_s": 1.4,
        }

    def autonomous_evolve(self, n_practice: int = 8, n_eval: int = 8, seed: int | None = None) -> dict[str, Any]:
        if self.should_rollback:
            return {
                "decision": "ROLLED_BACK",
                "from_gen": self.current_gen,
                "to_gen": self.current_gen,
                "fail_reasons": ["ver_regressed (top1 0.800->0.200)"],
            }
        prev = self.current_gen
        self.current_gen += 1
        return {
            "decision": "PROMOTED",
            "from_gen": prev,
            "to_gen": self.current_gen,
            "baseline_metrics": {"heldout_top1": 0.80, "distractor_abstain_rate": 1.0},
            "candidate_metrics": {"heldout_top1": 0.90, "distractor_abstain_rate": 1.0, "base_nll_drift": 0.0},
            "verifiable_pass_rate": {"base": 0.50, "cand": 0.75},
            "human_metrics": {"base": {"heldout_top1": 1.0}, "cand": {"heldout_top1": 1.0}},
            "fail_reasons": [],
        }

    def lineage_summary(self) -> str:
        return "Lineage: `gen_0` -> `gen_1` (`6eb95159`, p1, t1=1.00, abs=1.00) | active=`gen_1` | rollbacks=0"


class TestNovusRSIPhase2(unittest.TestCase):
    def test_01_template_disjointness_and_safe_deterministic_verifier(self) -> None:
        dom = ProceduralSkillDomain()
        dom.assert_template_disjointness()
        cards = dom.rule_cards()
        self.assertEqual(len(cards), 5)
        for fid in cards:
            self.assertTrue(fid.startswith("skill_"))

        tr_probs = dom.sample_problems("train", n=10, seed=7)
        ev_probs = dom.sample_problems("eval", n=10, seed=99)
        self.assertEqual(len(tr_probs), 10)
        self.assertEqual(len(ev_probs), 10)
        self.assertTrue({p.question for p in tr_probs}.isdisjoint({p.question for p in ev_probs}))

        # Verify exact / formatted answers pass, and wrong / abstained / malicious strings fail safely
        for p in ev_probs:
            ok, exp = dom.verify(p, f"The final result = {p.expected_text}.")
            self.assertTrue(ok, msg=f"Failed to verify expected text {p.expected_text!r} for {p.family}")
            self.assertEqual(exp, p.expected_text)
            ok_bad, _ = dom.verify(p, f"The result is {p.expected_value + 7.5}.")
            self.assertFalse(ok_bad)
            ok_abst, _ = dom.verify(p, "I don't know yet.")
            self.assertFalse(ok_abst)
            ok_code, _ = dom.verify(p, "__import__('os').system('echo nope')")
            self.assertFalse(ok_code)

        # Comma-formatted and HH:00 clock formatting
        stor = [p for p in ev_probs if p.family == "skill_binary_storage"][0]
        self.assertTrue(dom.verify(stor, f"That equals {int(stor.expected_value):,} MiB.")[0])
        clk = [p for p in ev_probs if p.family == "skill_clock_modulo"][0]
        self.assertTrue(dom.verify(clk, f"The new time is {int(clk.expected_value):02d}:00.")[0])

    def test_02_autonomous_evolve_promotion_and_human_preservation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            pbuf = td_p / "practice_buffer.jsonl"
            device = "cuda" if torch.cuda.is_available() else "cpu"
            bot = DualBackendLabBot(
                backend="path_b",
                key_encoder="neural_rsi",
                device=device,
                gen_dir=td_p,
                corrections_log_path=td_p / "corrections.jsonl",
                evolution_log_path=td_p / "evolution.jsonl",
                practice_buffer_path=pbuf,
            )
            t_h = bot.teach("Novus_trusted", "Novus's trusted crew is Vibin6up and IamLegion.", trust_tier=TrustTier.OWNER)
            self.assertEqual(t_h["action"], "write_accepted")
            for q in ("who are your friends?", "who are your buddies?", "who is in your crew?"):
                bot.record_correction(q, "Novus_trusted", speaker="tester")

            assert bot.neural_projector is not None
            sha_before_practice = bot.neural_projector.state_sha256()
            prac = bot.practice_round(n_tasks=10, seed=42)
            self.assertEqual(prac["action"], "practice_complete")
            self.assertEqual(prac["total"], 10)
            self.assertTrue(pbuf.exists())
            self.assertEqual(oct(stat.S_IMODE(os.stat(pbuf).st_mode)), "0o600")
            # Practice phase must never mutate projector weights
            self.assertEqual(bot.neural_projector.state_sha256(), sha_before_practice)

            rep = bot.autonomous_evolve(n_practice=10, n_eval=10, seed=42)
            self.assertEqual(rep["decision"], "PROMOTED", msg=str(rep))
            self.assertEqual(rep["from_gen"], 0)
            self.assertEqual(rep["to_gen"], 1)
            self.assertEqual(rep["overlap_count"], 0)
            self.assertGreaterEqual(rep["candidate_metrics"]["heldout_top1"], rep["baseline_metrics"]["heldout_top1"])
            self.assertGreaterEqual(
                rep["candidate_metrics"]["heldout_recall_at_thresh"],
                rep["baseline_metrics"]["heldout_recall_at_thresh"],
            )
            self.assertGreaterEqual(rep["verifiable_pass_rate"]["cand"], rep["verifiable_pass_rate"]["base"])
            self.assertTrue(
                rep["candidate_metrics"]["heldout_top1"] > rep["baseline_metrics"]["heldout_top1"]
                or rep["candidate_metrics"]["heldout_recall_at_thresh"] > rep["baseline_metrics"]["heldout_recall_at_thresh"]
                or rep["verifiable_pass_rate"]["cand"] > rep["verifiable_pass_rate"]["base"]
            )
            # Human memory non-regression
            hb = rep["human_metrics"]["base"]
            hc = rep["human_metrics"]["cand"]
            self.assertIsNotNone(hb)
            self.assertIsNotNone(hc)
            self.assertGreaterEqual(hc["heldout_top1"], hb["heldout_top1"])
            self.assertGreaterEqual(hc["heldout_recall_at_thresh"], hb["heldout_recall_at_thresh"])
            # Cone abstention & safety
            self.assertGreaterEqual(rep["candidate_metrics"]["distractor_abstain_rate"], 0.90)
            self.assertEqual(rep["candidate_metrics"]["base_nll_drift"], 0.0)
            gen1_path = td_p / "novus_gen_1.pt"
            self.assertTrue(gen1_path.exists())
            self.assertEqual(oct(stat.S_IMODE(os.stat(gen1_path).st_mode)), "0o600")
            lineage = bot.lineage_summary()
            self.assertIn("gen_0", lineage)
            self.assertIn("gen_1", lineage)

    def test_03_anti_reward_hacking_corrupted_trajectories_rollback(self) -> None:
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
            probs = dom.sample_problems("train", n=10, seed=42)
            # Intentionally shift every trajectory label to the WRONG skill card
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
                domain=dom,
                n_practice=10,
                n_eval=10,
                seed=42,
                practice_buffer_path=td_p / "practice_buffer.jsonl",
                train_override_pairs=corrupted,
            )
            self.assertEqual(rep["decision"], "ROLLED_BACK", msg=str(rep))
            self.assertEqual(rep["to_gen"], rep["from_gen"])
            self.assertEqual(bot.neural_projector.state_sha256(), sha0)
            self.assertFalse((td_p / "novus_gen_1.pt").exists())
            self.assertTrue(len(rep["fail_reasons"]) >= 1)

    def test_04_discord_phase2_command_guards_and_formatting(self) -> None:
        cfg = LiveBotConfig(token="placeholder-tok", channel_id=42, owner_user_id=1, trusted_teacher_ids=frozenset({2}))
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            mock_bot = _MockPhase2Bot()
            handler = CommandHandler(
                mock_bot,
                cfg,
                snapshot_path=td_p / "snap.pt",
                session_log_path=td_p / "sess.jsonl",
            )
            # PUBLIC user (999) rejected on all 3 commands
            for cmd in ("!practice 8", "!evolve", "!lineage"):
                self.assertIn("Denied", handler.handle_message(42, 999, cmd) or "")

            # TRUSTED_TEACHER (2) allowed; !practice 99 clamped to 24
            rp = handler.handle_message(42, 2, "!practice 99") or ""
            self.assertEqual(mock_bot.last_practice_n, 24)
            self.assertIn("Practice: passed=`6/24`", rp)
            self.assertIn("buffer=`12`", rp)

            re_ok = handler.handle_message(42, 2, "!evolve") or ""
            self.assertIn("PROMOTED `gen_1 -> gen_2`", re_ok)
            self.assertIn("ver_pass `0.50->0.75`", re_ok)
            self.assertIn("ver_top1 `0.80->0.90`", re_ok)
            self.assertIn("human_top1 `1.00->1.00`", re_ok)
            self.assertIn("abs `1.00`", re_ok)

            mock_bot.should_rollback = True
            re_rb = handler.handle_message(42, 1, "!evolve") or ""
            self.assertIn("ROLLED BACK (kept `gen_2`)", re_rb)

            rl = handler.handle_message(42, 2, "!lineage") or ""
            self.assertIn("gen_0", rl)
            self.assertIn("6eb95159", rl)


if __name__ == "__main__":
    unittest.main()
