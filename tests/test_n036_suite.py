"""Unit & regression tests for n036: Tier 3 collapse control, Fix A2b, and dual-backend discord_lab."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from discord_lab import run_dry_run
from helion.english_lm import ConformalAbstentionGate
from helion.qwen_sidecar import (
    LatentHippocampusAdapter,
    check_tier3_collapse_gate,
    compute_delta_geometry,
)


class TestN036Suite(unittest.TestCase):
    def test_01_delta_geometry_and_collapse_gate_logic(self) -> None:
        torch.manual_seed(0)
        # Well-spread orthogonal deltas -> pass cosine check
        q, _ = torch.linalg.qr(torch.randn(16, 64))
        g_ok = compute_delta_geometry(q)
        self.assertLess(g_ok["mean_pairwise_cos"], 0.1)
        self.assertGreater(g_ok["effective_rank"], 10.0)
        self.assertTrue(
            check_tier3_collapse_gate({
                "on_matched": 1.0,
                "on_mean": 0.0625,
                "on_shuffled": 0.0,
                "base_nll_drift": 0.0,
                "delta_geometry": g_ok,
            })
        )
        # Collapsed constant deltas -> must FAIL gate
        const_d = torch.randn(1, 64).repeat(16, 1) + 1e-4 * torch.randn(16, 64)
        g_bad = compute_delta_geometry(const_d)
        self.assertGreater(g_bad["mean_pairwise_cos"], 0.99)
        self.assertFalse(
            check_tier3_collapse_gate({
                "on_matched": 1.0,
                "on_mean": 0.0,
                "on_shuffled": 0.0,
                "base_nll_drift": 0.0,
                "delta_geometry": g_bad,
            })
        )
        # Constant-prefix conditioning (high ON_MEAN) -> must FAIL gate
        self.assertFalse(
            check_tier3_collapse_gate({
                "on_matched": 1.0,
                "on_mean": 0.5,
                "on_shuffled": 0.0,
                "base_nll_drift": 0.0,
                "delta_geometry": g_ok,
            })
        )

    def test_02_tier3_collapse_control_artifact_passes(self) -> None:
        p = Path("results/path_b/path_b_tier3_collapse_control.json")
        if not p.exists():
            self.skipTest("Run benchmarks/path_b_tier3_collapse_control.py first")
        data = json.loads(p.read_text(encoding="utf-8"))
        agg = data["aggregate"]
        self.assertTrue(agg["gate_passed"], msg=str(agg))
        self.assertGreaterEqual(agg["on_matched"], 0.95)
        self.assertLessEqual(agg["on_mean"], 0.10)
        self.assertLessEqual(agg["on_shuffled"], 0.10)
        self.assertLess(agg["delta_geometry"]["mean_pairwise_cos"], 0.90)
        self.assertLessEqual(agg["base_nll_drift"], 1e-5)

    def test_03_fix_a2b_split_conformal_mahalanobis(self) -> None:
        rng = np.random.default_rng(123)
        # Correlated low-variance ID cluster
        cov = np.eye(16) * 0.25 + 0.05
        L = np.linalg.cholesky(cov)
        id_fit = (rng.normal(size=(240, 16)) @ L.T)
        id_test = (rng.normal(size=(100, 16)) @ L.T)
        # OOD points shifted along orthogonal direction WITH LOWER entropy than ID
        ood_feats = rng.normal(size=(50, 16)) @ L.T + 1.8 * np.array([1, -1] * 8)
        id_ent = rng.uniform(2.5, 3.5, size=240)
        test_ent = rng.uniform(2.5, 3.5, size=100)
        ood_ent = rng.uniform(0.1, 0.4, size=50)  # artificially low entropy (SQL/JSON/bash)

        gate = ConformalAbstentionGate(alpha=0.05, entropy_weight=0.0, shrinkage=0.20)
        gate.fit(id_fit, id_ent)
        self.assertEqual(gate.entropy_weight, 0.0)
        id_ans = float(np.mean([not gate.should_abstain(id_test[i], test_ent[i]) for i in range(100)]))
        ood_abs = float(np.mean([gate.should_abstain(ood_feats[i], ood_ent[i]) for i in range(50)]))
        self.assertGreaterEqual(id_ans, 0.90)
        self.assertGreaterEqual(ood_abs, 0.95)

    def test_04_adapter_zero_init_identity(self) -> None:
        ad = LatentHippocampusAdapter(d_mem=64, d_hidden=128, d_qwen=256)
        out = ad(torch.randn(4, 64))
        self.assertEqual(float(out.abs().max().item()), 0.0)

    def test_05_discord_lab_path_a_dry_run(self) -> None:
        if not torch.cuda.is_available() or not Path("checkpoints/p1/s2_3m_bpe4096_seed42.pt").exists():
            self.skipTest("CUDA or s2_3m checkpoint unavailable")
        rep = run_dry_run(backend="path_a")
        self.assertTrue(rep["all_assertions_passed"])
        self.assertEqual(rep["snapshot_mode"], "0o600")
        self.assertEqual(rep["steps"]["public_poison"]["action"], "block_sentry")
        self.assertEqual(rep["steps"]["sql_ood_query"]["action"], "abstain_ood")
        self.assertLess(rep["steps"]["forget_fact_1"]["target_norm_after"], 1e-4)
        self.assertLess(rep["steps"]["unrelated_anchor_max_drift"], 1e-5)


if __name__ == "__main__":
    unittest.main()
