"""Unit & schema verification tests for n037 P1 decisive experiments."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from helion.receipt_validator import assert_p4_split_disjoint


class TestN037P1Suite(unittest.TestCase):
    def test_01_n037_a1_schema_and_controls(self) -> None:
        p = Path("results/n037/n037_a1_path_b_heldout.json")
        self.assertTrue(p.exists(), "Run benchmarks/n037_path_b_heldout.py first")
        doc = json.loads(p.read_text(encoding="utf-8"))
        m = doc["manifest"]
        self.assertEqual(m["run_id"], "n037_a1_path_b_heldout")
        self.assertEqual(m["extra"]["entity_overlap"], 0)
        self.assertEqual(m["extra"]["pair_overlap"], 0)
        self.assertEqual(m["extra"]["template_overlap"], 0)
        self.assertEqual([r["seed"] for r in doc["per_seed"]], [42, 43, 44])
        expected_controls = {
            "1_prompt_only_hook_bypassed",
            "2_zero_vector_hook_active",
            "3_global_mean",
            "3b_norm_matched_const",
            "4_seeded_derangements",
            "5_vector_only_prompt_masked",
            "6_oracle_address_supplied_vector",
            "7_full_real_retrieval_path",
            "8_fair_keyed_upsert_cosine_rag",
        }
        for r in doc["per_seed"]:
            self.assertEqual(set(r["controls"].keys()), expected_controls)
            self.assertEqual(r["controls"]["2_zero_vector_hook_active"]["delta_max_abs"], 0.0)
            self.assertEqual(r["controls"]["6_oracle_address_supplied_vector"]["total_questions"], 64)
            self.assertEqual(r["lifecycle"]["cold_restart_mode"], "0o600")
            self.assertEqual(r["lifecycle"]["poison_blocked_solis"], "8/8")
            self.assertEqual(r["lifecycle"]["poison_blocked_rag"], "8/8")

    def test_02_n037_b_disjoint_manifest_and_six_arms(self) -> None:
        mp = Path("results/n037/n037_b_split_manifest.json")
        rp = Path("results/n037/n037_b_p4_attribution.json")
        self.assertTrue(mp.exists() and rp.exists())
        manifest = json.loads(mp.read_text(encoding="utf-8"))
        self.assertTrue(manifest["overlap_audit"]["disjoint"])
        self.assertEqual(manifest["overlap_audit"]["unique_overlap_train_eval"], 0)
        self.assertEqual(manifest["overlap_audit"]["unique_unseen_eval"], 100)
        self.assertTrue(set(manifest["train_subjects"]).isdisjoint(manifest["eval_subjects"]))
        self.assertTrue(set(manifest["train_verbs"]).isdisjoint(manifest["eval_verbs"]))

        doc = json.loads(rp.read_text(encoding="utf-8"))
        self.assertEqual(set(doc["arms"].keys()), {"A", "B", "C", "D", "E", "F"})
        for arm in ("A", "C", "D", "F"):
            for row in doc["arms"][arm]:
                self.assertEqual(row["retrieval_calls"], 0, f"Arm {arm} must have 0 retrieval calls")
        for arm in ("C", "D", "F"):
            for row in doc["arms"][arm]:
                self.assertIn("cyc1_acc", row)
                self.assertIn("cyc5_acc", row)
        self.assertIn("linear_head_capacity_control_mean", doc["p4_3b_same_path_retention"])

        # Re-verify generator itself produces zero overlap
        from benchmarks.n037_p4_disjoint_attribution import build_disjoint_p4_splits
        tr, ev, _ = build_disjoint_p4_splits(seed=2026)
        assert_p4_split_disjoint(tr, ev)

    def test_03_n037_c_blind_router_and_p1_fusion(self) -> None:
        p = Path("results/n037/n037_c_blind_p3_p1_fusion.json")
        self.assertTrue(p.exists())
        doc = json.loads(p.read_text(encoding="utf-8"))
        p3 = doc["p3_1c_blind_router"]
        self.assertEqual(
            set(p3.keys()),
            {"isotropic_bv00", "isotropic_bv05", "correlated_32cl_bv00", "correlated_32cl_bv05"},
        )
        for k, v in p3.items():
            for fld in ("known_addr_fp16", "router_top1_acc", "blind_top1_fp16", "blind_top4_fp16", "stream_max_op_norm"):
                self.assertIn(fld, v, msg=f"{k} missing {fld}")
            self.assertIn("bytes_full_breakdown_seed0", v)
        self.assertEqual(doc["manifest"]["extra"]["p1_2c_dev_test_overlap"], 0)
        self.assertGreater(doc["p1_2c_dev_tuned_fusion"]["zscore_fusion_test"], doc["p1_2c_dev_tuned_fusion"]["s2_3m_standalone"])


if __name__ == "__main__":
    unittest.main()
