"""Phase 1 Closed-Loop RSI proof tests for Novus (helion/novus_rsi.py + discord_lab.py).

Proves BOTH outcomes without any regex/stemming crutches:
  1. gen_0 exact identity on S^63 (bias=False, zero-init gate, 16,385 params).
  2. Promotion test: strictly disjoint paraphrase/plural/synonym splits -> !sleep improves
     held-out paraphrase recall and promotes gen_0 -> gen_1 cleanly (0o600 checkpoint).
  3. Auto-rollback test: corrupted/shuffled labels -> Shadow Gate rejects and keeps gen_0
     active with exact 0.0 weight drift.
  4. Cold-restart generation reload test: automatically restores latest promoted gen_N.
  5. Discord command tests (!correct, !gen, !sleep OWNER-only guard, top-3 injection).
"""

from __future__ import annotations

import json
import os
import stat
import tempfile
import unittest
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from discord_lab import CommandHandler, DualBackendLabBot, LiveBotConfig
from helion.control_plane import TrustTier
from helion.novus_rsi import (
    EVAL_NL_DISTRACTORS,
    TRAIN_NL_DISTRACTORS,
    TrainableNeuralKeyProjector,
    discover_latest_generation,
    evaluate_shadow_gate,
    load_correction_log,
    load_evolution_log,
    run_sleep_consolidation,
    split_disjoint_pairs,
)


class _MockRSIBot:
    def __init__(self) -> None:
        self.backend = "path_b"
        self.key_encoder_name = "neural_rsi"
        self.current_gen = 0
        self._records: dict[str, Any] = {}
        self.corrections: list[dict[str, str]] = []

    def record_correction(self, q: str, a: str, speaker: str = "") -> dict[str, Any]:
        self.corrections.append({"q": q, "a": a, "speaker": speaker})
        return {"action": "correction_logged", "target_fact_id": "m_friend", "buffered_count": len(self.corrections), "latency_ms": 0.0}

    def gen_summary(self) -> str:
        return f"gen=`gen_{self.current_gen}` | sha=`abc123` | promotions=`1` | rollbacks=`0`"

    def sleep_consolidate(self) -> dict[str, Any]:
        self.current_gen += 1
        return {
            "decision": "PROMOTED",
            "from_gen": self.current_gen - 1,
            "to_gen": self.current_gen,
            "baseline_metrics": {"heldout_top1": 0.25, "heldout_top3": 0.50, "distractor_abstain_rate": 1.0, "base_nll_drift": 0.0},
            "candidate_metrics": {"heldout_top1": 1.00, "heldout_top3": 1.00, "distractor_abstain_rate": 1.0, "base_nll_drift": 0.0},
            "fail_reasons": [],
        }


class TestNovusRSIPhase1(unittest.TestCase):
    def test_01_projector_gen0_exact_identity_and_unit_sphere(self) -> None:
        proj = TrainableNeuralKeyProjector(d_key=64, d_hidden=128).eval()
        self.assertEqual(sum(p.numel() for p in proj.parameters()), 64 * 128 + 128 * 64 + 1)
        x = torch.randn(16, 64)
        y = proj(x)
        expected = F.normalize(x, dim=-1)
        self.assertEqual(float((y - expected).abs().max().item()), 0.0)
        norms = torch.linalg.vector_norm(y, dim=-1)
        self.assertLess(float((norms - 1.0).abs().max().item()), 1e-6)

    def test_02_promotion_disjoint_paraphrases_and_cold_restart(self) -> None:
        torch.manual_seed(7)
        q_mat, _ = torch.linalg.qr(torch.randn(64, 16, dtype=torch.float32))
        mems = {
            "m_friend": q_mat[:, 0],
            "m_backup": q_mat[:, 1],
            "m_vault": q_mat[:, 2],
            "m_radio": q_mat[:, 3],
        }
        # Shared hidden paraphrase direction per memory (orthogonal to raw memory key so gen_0 fails!)
        # Models real Qwen L14 gap where synonym/plural queries sit in a shifted direction from statements.
        p_dirs = {
            "m_friend": q_mat[:, 4],
            "m_backup": q_mat[:, 5],
            "m_vault": q_mat[:, 6],
            "m_radio": q_mat[:, 7],
        }
        raw_pairs = [
            ("who is a friend?", F.normalize(0.25 * mems["m_friend"] + 0.90 * p_dirs["m_friend"] + 0.1 * q_mat[:, 8], dim=0), "m_friend"),
            ("who is a buddy?", F.normalize(0.25 * mems["m_friend"] + 0.90 * p_dirs["m_friend"] + 0.1 * q_mat[:, 9], dim=0), "m_friend"),
            ("who are my friends?", F.normalize(0.25 * mems["m_friend"] + 0.90 * p_dirs["m_friend"] + 0.1 * q_mat[:, 10], dim=0), "m_friend"),
            ("who is an ally?", F.normalize(0.25 * mems["m_friend"] + 0.90 * p_dirs["m_friend"] + 0.1 * q_mat[:, 11], dim=0), "m_friend"),
            ("when do backups run?", F.normalize(0.25 * mems["m_backup"] + 0.90 * p_dirs["m_backup"] + 0.1 * q_mat[:, 8], dim=0), "m_backup"),
            ("what is the archive schedule?", F.normalize(0.25 * mems["m_backup"] + 0.90 * p_dirs["m_backup"] + 0.1 * q_mat[:, 9], dim=0), "m_backup"),
            ("when is sunday backup?", F.normalize(0.25 * mems["m_backup"] + 0.90 * p_dirs["m_backup"] + 0.1 * q_mat[:, 10], dim=0), "m_backup"),
            ("what is zephyr vault code?", F.normalize(0.25 * mems["m_vault"] + 0.90 * p_dirs["m_vault"] + 0.1 * q_mat[:, 8], dim=0), "m_vault"),
            ("give me zephyr passcode?", F.normalize(0.25 * mems["m_vault"] + 0.90 * p_dirs["m_vault"] + 0.1 * q_mat[:, 9], dim=0), "m_vault"),
            ("tell me the vault pin?", F.normalize(0.25 * mems["m_vault"] + 0.90 * p_dirs["m_vault"] + 0.1 * q_mat[:, 10], dim=0), "m_vault"),
            ("what is kestrel frequency?", F.normalize(0.25 * mems["m_radio"] + 0.90 * p_dirs["m_radio"] + 0.1 * q_mat[:, 8], dim=0), "m_radio"),
            ("what is the radio mhz?", F.normalize(0.25 * mems["m_radio"] + 0.90 * p_dirs["m_radio"] + 0.1 * q_mat[:, 9], dim=0), "m_radio"),
            ("check backup freq?", F.normalize(0.25 * mems["m_radio"] + 0.90 * p_dirs["m_radio"] + 0.1 * q_mat[:, 10], dim=0), "m_radio"),
        ]
        tr_p, ev_p, ov = split_disjoint_pairs(raw_pairs, eval_frac=0.35, seed=42)
        self.assertEqual(ov, 0)
        tr_dist = [q_mat[:, 12], q_mat[:, 13]]
        ev_dist = [q_mat[:, 14], q_mat[:, 15]]

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            evo_log = td_p / "novus_evolution.jsonl"
            gen0 = TrainableNeuralKeyProjector(d_key=64, d_hidden=128)
            sha0 = gen0.state_sha256()

            proj1, gid1, rep = run_sleep_consolidation(
                active_projector=gen0,
                current_gen=0,
                mem_base_vecs=mems,
                train_pairs=tr_p,
                eval_pairs=ev_p,
                train_distractors=tr_dist,
                eval_distractors=ev_dist,
                sim_threshold=0.60,
                poison_block_rate=1.0,
                base_nll_drift=0.0,
                steps=140,
                lr=2e-2,
                seed=42,
                gen_dir=td_p,
                evolution_log_path=evo_log,
            )
            self.assertEqual(rep["decision"], "PROMOTED", msg=str(rep))
            self.assertEqual(gid1, 1)
            self.assertEqual(rep["overlap_count"], 0)
            self.assertGreater(
                rep["candidate_metrics"]["heldout_recall_at_thresh"],
                rep["baseline_metrics"]["heldout_recall_at_thresh"],
            )
            self.assertGreaterEqual(rep["candidate_metrics"]["distractor_abstain_rate"], 0.90)
            self.assertEqual(rep["candidate_metrics"]["base_nll_drift"], 0.0)
            gen1_path = td_p / "novus_gen_1.pt"
            self.assertTrue(gen1_path.exists())
            self.assertEqual(oct(stat.S_IMODE(os.stat(gen1_path).st_mode)), "0o600")
            self.assertNotEqual(proj1.state_sha256(), sha0)

            # Cold-restart generation discovery & reload
            found_gid, found_path = discover_latest_generation(td_p)
            self.assertEqual(found_gid, 1)
            self.assertEqual(found_path, gen1_path)
            reloaded, r_gid, _ = TrainableNeuralKeyProjector.load_generation(found_path, device="cpu")
            self.assertEqual(r_gid, 1)
            self.assertEqual(reloaded.state_sha256(), proj1.state_sha256())

            rows = load_evolution_log(evo_log)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["decision"], "PROMOTED")

    def test_03_auto_rollback_on_corrupted_labels(self) -> None:
        torch.manual_seed(11)
        q_mat, _ = torch.linalg.qr(torch.randn(64, 16, dtype=torch.float32))
        mems = {"m0": q_mat[:, 0], "m1": q_mat[:, 1], "m2": q_mat[:, 2], "m3": q_mat[:, 3]}
        # Clean held-out eval matches true memory; corrupted train labels intentionally swap targets!
        train_bad = [
            ("q_bad_0", F.normalize(mems["m0"] + 0.05 * q_mat[:, 4], dim=0), "m1"),
            ("q_bad_1", F.normalize(mems["m1"] + 0.05 * q_mat[:, 5], dim=0), "m2"),
            ("q_bad_2", F.normalize(mems["m2"] + 0.05 * q_mat[:, 6], dim=0), "m3"),
            ("q_bad_3", F.normalize(mems["m3"] + 0.05 * q_mat[:, 7], dim=0), "m0"),
        ]
        eval_clean = [
            ("q_ev_0", F.normalize(mems["m0"] + 0.05 * q_mat[:, 8], dim=0), "m0"),
            ("q_ev_1", F.normalize(mems["m1"] + 0.05 * q_mat[:, 9], dim=0), "m1"),
            ("q_ev_2", F.normalize(mems["m2"] + 0.05 * q_mat[:, 10], dim=0), "m2"),
            ("q_ev_3", F.normalize(mems["m3"] + 0.05 * q_mat[:, 11], dim=0), "m3"),
        ]
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            evo_log = td_p / "novus_evolution.jsonl"
            gen0 = TrainableNeuralKeyProjector(d_key=64, d_hidden=128)
            sha0 = gen0.state_sha256()

            proj_after, gid_after, rep = run_sleep_consolidation(
                active_projector=gen0,
                current_gen=0,
                mem_base_vecs=mems,
                train_pairs=train_bad,
                eval_pairs=eval_clean,
                train_distractors=[q_mat[:, 12]],
                eval_distractors=[q_mat[:, 13]],
                sim_threshold=0.60,
                poison_block_rate=1.0,
                base_nll_drift=0.0,
                steps=100,
                lr=2e-2,
                seed=11,
                gen_dir=td_p,
                evolution_log_path=evo_log,
            )
            self.assertEqual(rep["decision"], "ROLLED_BACK", msg=str(rep))
            self.assertEqual(gid_after, 0)
            self.assertEqual(proj_after.state_sha256(), sha0)  # zero drift on active gen_0!
            self.assertFalse((td_p / "novus_gen_1.pt").exists())
            self.assertTrue(len(rep["fail_reasons"]) >= 1)

    def test_04_discord_commands_correct_gen_and_sleep(self) -> None:
        cfg = LiveBotConfig(token="placeholder-tok", channel_id=42, owner_user_id=1, trusted_teacher_ids=frozenset({2}))
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            handler = CommandHandler(
                _MockRSIBot(),
                cfg,
                snapshot_path=td_p / "snap.pt",
                session_log_path=td_p / "sess.jsonl",
            )
            # !correct restricted to OWNER / TRUSTED_TEACHER
            self.assertIn("Denied", handler.handle_message(42, 999, "!correct who is buddy? | IamLegion") or "")
            rc = handler.handle_message(42, 2, "!correct who is buddy? | IamLegion") or ""
            self.assertIn("buffered=`1`", rc)

            # !gen prints current generation & lineage
            rg = handler.handle_message(42, 1, "!gen") or ""
            self.assertIn("gen_0", rg)
            self.assertIn("promotions=`1`", rg)

            # !sleep OWNER-only guard + promotion output
            self.assertIn("OWNER-only", handler.handle_message(42, 2, "!sleep") or "")
            rs = handler.handle_message(42, 1, "!sleep") or ""
            self.assertIn("PROMOTED `gen_0 -> gen_1`", rs)

    def test_05_real_qwen_l14_sleep_promotion_and_rollback(self) -> None:
        self.assertEqual(len(TRAIN_NL_DISTRACTORS), 10)
        self.assertEqual(len(EVAL_NL_DISTRACTORS), 10)
        self.assertTrue(set(TRAIN_NL_DISTRACTORS).isdisjoint(set(EVAL_NL_DISTRACTORS)))

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            corr_log = td_p / "corrections.jsonl"
            evo_log = td_p / "evolution.jsonl"
            device = "cuda" if torch.cuda.is_available() else "cpu"
            bot = DualBackendLabBot(
                backend="path_b",
                key_encoder="neural_rsi",
                device=device,
                gen_dir=td_p,
                corrections_log_path=corr_log,
                evolution_log_path=evo_log,
            )
            t1 = bot.teach("Novus_trusted", "Novus trusted friends are IamLegion and Vibin6up.", trust_tier=TrustTier.OWNER)
            t2 = bot.teach("Helion_GPU", "Helion runs on an NVIDIA RTX 3090 GPU with a 275W power cap.", trust_tier=TrustTier.OWNER)
            self.assertEqual(t1["action"], "write_accepted")
            self.assertEqual(t2["action"], "write_accepted")

            paraphrases = [
                ("who are Novus's friends?", "Novus_trusted"),
                ("who are Novus's buddies?", "Novus_trusted"),
                ("who are Novus's allies?", "Novus_trusted"),
                ("who does Novus trust?", "Novus_trusted"),
                ("what GPU does Helion run on?", "Helion_GPU"),
                ("what graphics card powers Helion?", "Helion_GPU"),
                ("what is Helion's power cap?", "Helion_GPU"),
            ]
            for q, target_fid in paraphrases:
                rc = bot.record_correction(q, target_fid, speaker="tester")
                self.assertEqual(rc["target_fact_id"], target_fid)

            # Save baseline gen_0 state for corrupted-label rollback check
            assert bot.neural_projector is not None
            gen0_clone = TrainableNeuralKeyProjector(d_key=64, d_hidden=128).to(device=device)
            gen0_clone.load_state_dict({k: v.detach().clone() for k, v in bot.neural_projector.state_dict().items()})
            gen0_clone.eval()
            gen0_sha = gen0_clone.state_sha256()

            rep = bot.sleep_consolidate()
            self.assertEqual(rep["decision"], "PROMOTED", msg=str(rep))
            self.assertEqual(rep["from_gen"], 0)
            self.assertEqual(rep["to_gen"], 1)
            self.assertEqual(rep["overlap_count"], 0)
            self.assertEqual(rep["train_distractor_count"], 10)
            self.assertEqual(rep["eval_distractor_count"], 10)
            self.assertGreater(
                rep["candidate_metrics"]["heldout_top1"],
                rep["baseline_metrics"]["heldout_top1"],
            )
            self.assertGreaterEqual(rep["candidate_metrics"]["distractor_abstain_rate"], 0.90)
            self.assertEqual(rep["candidate_metrics"]["base_nll_drift"], 0.0)
            self.assertTrue((td_p / "novus_gen_1.pt").exists())

            # Verify live discord_lab.py query() symmetric projection parity with evaluate_shadow_gate
            q_live = "what is Helion's power cap?"
            r_live = bot.query(q_live)
            self.assertEqual(r_live["action"], "answered", msg=str(r_live))
            self.assertEqual(r_live["fact_id"], "Helion_GPU")
            q_base = bot._encode_base_key_tensor(q_live)
            mem_base = {fid: bot._base_keys[fid] for fid in bot._records}
            sg_m = evaluate_shadow_gate(
                bot.neural_projector,
                mem_base,
                [(q_live, q_base, "Helion_GPU")],
                [],
                sim_threshold=bot.sim_threshold,
            )
            self.assertAlmostEqual(float(r_live["route_score"]), float(sg_m["mean_pos_cos"]), delta=1e-3)

            # Unseen natural-language distractor must abstain in live query()
            r_dist = bot.query(EVAL_NL_DISTRACTORS[0])
            self.assertEqual(r_dist["action"], "abstain_ood", msg=str(r_dist))

            # Corrupted-label auto-rollback on real frozen Qwen3-1.7B L14 embeddings
            rb_dir = td_p / "rb"
            rb_dir.mkdir(parents=True, exist_ok=True)
            pairs = [(q, bot._encode_base_key_tensor(q), fid) for q, fid in paraphrases]
            tr_p, ev_p, ov = split_disjoint_pairs(pairs, eval_frac=0.35, seed=42)
            self.assertEqual(ov, 0)
            tr_corrupt = [
                (q, v, "Helion_GPU" if fid == "Novus_trusted" else "Novus_trusted")
                for q, v, fid in tr_p
            ]
            tr_dist = [bot._encode_base_key_tensor(q) for q in TRAIN_NL_DISTRACTORS]
            ev_dist = [bot._encode_base_key_tensor(q) for q in EVAL_NL_DISTRACTORS]
            proj_after, gid_after, rep_rb = run_sleep_consolidation(
                active_projector=gen0_clone,
                current_gen=0,
                mem_base_vecs=mem_base,
                train_pairs=tr_corrupt,
                eval_pairs=ev_p,
                train_distractors=tr_dist,
                eval_distractors=ev_dist,
                sim_threshold=bot.sim_threshold,
                poison_block_rate=1.0,
                base_nll_drift=0.0,
                seed=42,
                gen_dir=rb_dir,
                evolution_log_path=rb_dir / "evo_rb.jsonl",
            )
            self.assertEqual(rep_rb["decision"], "ROLLED_BACK", msg=str(rep_rb))
            self.assertEqual(gid_after, 0)
            self.assertEqual(proj_after.state_sha256(), gen0_sha)
            self.assertFalse((rb_dir / "novus_gen_1.pt").exists())
            self.assertTrue(len(rep_rb["fail_reasons"]) >= 1)


if __name__ == "__main__":
    unittest.main()
