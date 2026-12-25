"""Unit & regression tests for n037_a2 leak-free key encoders and receipt schema."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

import torch

from helion.key_encoders import (
    BM25LexicalHybridEncoder,
    CenteredL14JL64Encoder,
    EntitySpanL14JL64Encoder,
    calibrate_balanced_threshold,
    extract_entity_span_general,
)


class TestN037A2KeyEncoder(unittest.TestCase):
    def test_01_zero_query_feature_leakage(self) -> None:
        # Entity span extraction uses NO task-specific keywords and preserves entity identity
        self.assertEqual(extract_entity_span_general("Record for Beacon Orin"), "Beacon Orin")
        self.assertEqual(extract_entity_span_general("State the entry code assigned to Beacon Orin:"), "Beacon Orin")
        self.assertEqual(extract_entity_span_general("State the badge hue assigned to Beacon Orin:"), "Beacon Orin")
        self.assertEqual(extract_entity_span_general("State the entry code assigned to Depot Calyx:"), "Depot Calyx")
        self.assertNotEqual(
            extract_entity_span_general("State the entry code assigned to Beacon Orin:"),
            extract_entity_span_general("State the entry code assigned to Depot Calyx:"),
        )

        # BM25 lexical hybrid maps identical entities closely regardless of question template,
        # and separates distinct entities without seeing any answer/ID/channel metadata
        enc = BM25LexicalHybridEncoder(dim=64)
        dev_docs = [
            "Record for Station Vega",
            "Record for Outpost Lyra",
            "The access code for Station Vega is",
            "The badge color for Outpost Lyra is",
        ]
        enc.fit_dev(dev_docs)
        vw = enc.encode_text("Record for Beacon Orin", device="cpu")
        vq1 = enc.encode_text("State the entry code assigned to Beacon Orin:", device="cpu")
        vq2 = enc.encode_text("State the badge hue assigned to Beacon Orin:", device="cpu")
        v_other = enc.encode_text("Record for Depot Calyx", device="cpu")
        self.assertAlmostEqual(float(torch.linalg.vector_norm(vw).item()), 1.0, places=5)
        self.assertGreater(float(torch.dot(vw, vq1).item()), 0.70)
        self.assertGreater(float(torch.dot(vw, vq2).item()), 0.70)
        self.assertGreater(float(torch.dot(vw, vq1).item()), float(torch.dot(v_other, vq1).item()) + 0.30)

        # Balanced threshold separates positive and negative score arrays cleanly
        t = calibrate_balanced_threshold([0.85, 0.90, 0.95], [0.10, 0.20, 0.30])
        self.assertGreater(t, 0.30)
        self.assertLess(t, 0.85)

    def test_02_dev_only_fit_immutability(self) -> None:
        torch.manual_seed(0)
        jl = torch.randn(32, 64)

        # CenteredL14JL64Encoder
        c_enc = CenteredL14JL64Encoder(jl)
        c_enc.fit_dev(torch.randn(16, 32), torch.randn(32, 32))
        mu_w_0 = c_enc.mu_w.clone()
        mu_q_0 = c_enc.mu_q.clone()
        _ = c_enc.encode_write(torch.randn(8, 32) + 5.0)
        _ = c_enc.encode_query(torch.randn(8, 32) - 5.0)
        self.assertTrue(torch.equal(c_enc.mu_w, mu_w_0))
        self.assertTrue(torch.equal(c_enc.mu_q, mu_q_0))
        with self.assertRaises(RuntimeError):
            c_enc.fit_dev(torch.randn(4, 32), torch.randn(4, 32))

        # EntitySpanL14JL64Encoder
        s_enc = EntitySpanL14JL64Encoder(jl, shrinkage=0.15)
        s_enc.fit_dev(torch.randn(16, 32))
        mu_s_0 = s_enc.mu_s.clone()
        w_0 = s_enc.w_white.clone()
        _ = s_enc.encode(torch.randn(8, 32) + 3.0)
        self.assertTrue(torch.equal(s_enc.mu_s, mu_s_0))
        self.assertTrue(torch.equal(s_enc.w_white, w_0))
        with self.assertRaises(RuntimeError):
            s_enc.fit_dev(torch.randn(4, 32))

        # BM25LexicalHybridEncoder
        b_enc = BM25LexicalHybridEncoder(dim=64)
        b_enc.fit_dev(["Record for Station Vega", "Record for Outpost Lyra"])
        df_0 = dict(b_enc.df_w)
        n_0 = b_enc.n_docs
        _ = b_enc.encode_text("State the entry code assigned to TotallyNovelEntity Zyx:", device="cpu")
        self.assertEqual(b_enc.df_w, df_0)
        self.assertEqual(b_enc.n_docs, n_0)
        with self.assertRaises(RuntimeError):
            b_enc.fit_dev(["another doc"])

    def test_03_n037_a2_receipt_schema_and_prereg_gate(self) -> None:
        p = Path("results/n037/n037_a2_key_encoders.json")
        if not p.exists():
            self.skipTest("Run benchmarks/n037_a2_key_encoders.py first")
        doc = json.loads(p.read_text(encoding="utf-8"))
        m = doc["manifest"]
        self.assertEqual(m["run_id"], "n037_a2_key_encoders")
        self.assertEqual(m["extra"]["entity_overlap"], 0)
        self.assertEqual(m["extra"]["pair_overlap"], 0)
        self.assertEqual(m["extra"]["template_overlap"], 0)
        self.assertEqual([r["seed"] for r in doc["per_seed"]], [42, 43, 44])
        exp_encs = {"centered_l14_jl64", "entity_span_l14_jl64", "bm25_lexical_hybrid"}
        self.assertEqual(set(doc["aggregate"]["encoders"].keys()), exp_encs)
        for name in exp_encs:
            e = doc["aggregate"]["encoders"][name]
            self.assertIn("7_real_retr", e)
            self.assertIn("8_fair_rag", e)
            self.assertIn("lifecycle", e)
            self.assertIn("prereg_pass", e)
            self.assertTrue(e["lifecycle"]["poison_blocked_all_seeds"])
            self.assertTrue(e["lifecycle"]["cold_restart_0o600_all_seeds"])
        # At least one leak-free encoder must satisfy the pre-registered PASS gate
        self.assertTrue(any(doc["aggregate"]["encoders"][n]["prereg_pass"] for n in exp_encs))


if __name__ == "__main__":
    unittest.main()
