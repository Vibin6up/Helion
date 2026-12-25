"""Unit tests for Milestone 3 & Gate 1 modules."""

from __future__ import annotations

import unittest

import numpy as np
import torch
import torch.nn.functional as F

from helion.control_plane import AMSentry, LPMGate, LSHBloom, TrustTier
from helion.cuda_ext import query_kernel_attrs
from helion.ncu_ingest import parse_ncu_csv
from helion.research_cores import LRURingCore, RGLRUCore, RadialDyTCore, S2NegEigCore, SeqDeltaNetCore
from helion.solis_bank import SolisAutoMitosisBank
from helion.solis_upgrades import MoRAMBank, gdn2_chunkwise_wy, gdn2_sequential, rank_guarded_forget
from helion.tasks.othello8 import apply_move_8x8, initial_board_8x8, legal_moves_and_flips_8x8


class TestM3AndGate1(unittest.TestCase):
    def test_01_cuda_occupancy_all_9_kernels(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")
        for fam, tier in (("f1", 32768), ("f1", 65536), ("f2_mitotic", 49152)):
            for var in ("s2", "h3", "real"):
                a = query_kernel_attrs(fam, var, tier)  # type: ignore[arg-type]
                self.assertEqual(a["local_bytes_per_thread"], 0)
                self.assertLessEqual(a["total_smem_bytes"], 99 * 1024)
                self.assertGreaterEqual(a["active_warps_per_sm"], 8)

    def test_02_ncu_csv_parser(self) -> None:
        sample = (
            '"ID","Process ID","Kernel Name","Metric Name","Metric Unit","Metric Value"\n'
            '"0","123","helion_f1_persistent_kernel<64>","dram__bytes.sum","byte","1024"\n'
            '"0","123","helion_f1_persistent_kernel<64>","lts__t_bytes.sum","byte","32768"\n'
        )
        parsed = parse_ncu_csv(sample)
        self.assertEqual(parsed["status"], "ok")
        k = next(iter(parsed["kernels"].values()))
        self.assertEqual(k["dram__bytes.sum"]["value"], 1024.0)
        self.assertEqual(k["lts__t_bytes.sum"]["value"], 32768.0)

    def test_03_research_cores_forward(self) -> None:
        x = torch.randn(8, 64, device="cuda")
        xs = torch.randn(8, 12, 64, device="cuda")
        tok = torch.randint(1, 8, (8, 8), device="cuda")
        self.assertEqual(S2NegEigCore(use_neg_eig=True, jfb_grad_steps=4).cuda()(x, k_max=12).shape, (8, 8))
        self.assertEqual(SeqDeltaNetCore(neg_eig=True).cuda()(tok).shape, (8, 5))
        self.assertEqual(LRURingCore(ring_init=True).cuda().forward_seq(xs).shape, (8, 12, 8))
        self.assertEqual(RGLRUCore().cuda().forward_seq(xs).shape, (8, 12, 8))
        self.assertEqual(RadialDyTCore().cuda().forward_looped(x, k_max=8).shape, (8, 8))

    def test_04_othello8_opening_legality(self) -> None:
        b = initial_board_8x8()
        mvs = legal_moves_and_flips_8x8(b, 1)
        self.assertEqual(len(mvs), 4)
        nb = apply_move_8x8(b, mvs[0][0], mvs[0][1], 1)
        self.assertEqual(sum(1 for c in nb if c != 0), 5)

    def test_05_gdn2_chunkwise_wy_parity(self) -> None:
        torch.manual_seed(9)
        k = F.normalize(torch.randn(4, 128, 32, device="cuda"), dim=-1)
        v = torch.randn(4, 128, 32, device="cuda")
        a = torch.full((4, 128, 1), 0.99, device="cuda")
        b = torch.sigmoid(torch.randn(4, 128, 1, device="cuda"))
        w = torch.sigmoid(torch.randn(4, 128, 1, device="cuda"))
        s_seq = gdn2_sequential(k, v, a, b, w)
        s_wy = gdn2_chunkwise_wy(k, v, a, b, w, chunk_size=64)
        self.assertLess((s_seq - s_wy).abs().max().item(), 1e-4)

    def test_06_moram_and_alphaedit_rank_guard(self) -> None:
        bank_m = MoRAMBank(total_channels=1024, l2_hot_capacity=384, device="cuda")
        self.assertEqual(bank_m.centroid_table_bytes, 131072)
        q, _ = torch.linalg.qr(torch.randn(64, 64, device="cuda", dtype=torch.float64))
        k_keep = q[:, :60].T.to(torch.float32)
        v_keep = torch.randn(60, 8, device="cuda")
        bank = SolisAutoMitosisBank(max_channels=8, device="cuda")
        bank.spawn_channel(k_keep[0], reason="base")
        bank.write_batch_woodbury(0, k_keep, v_keep)
        res = rank_guarded_forget(bank, 0, q[:, 60].to(torch.float32), torch.randn(8, device="cuda"), k_keep)
        self.assertTrue(res["did_split"])
        self.assertLess(res["keep_drift_fp64_max"], 1e-6)
        self.assertLess(res["target_err_after_fp64"], 1e-6)

    def test_07_control_plane_safety(self) -> None:
        bl = LSHBloom()
        bl.is_duplicate("Hello world from Helion lab test!", insert=True)
        self.assertTrue(bl.is_duplicate("Hello world from Helion lab test!", insert=False)[0])
        lpm = LPMGate(feature_dim=8)
        p, _ = lpm.score_and_update(np.ones(8), 0.5)
        self.assertTrue(np.isfinite(p))
        sentry = AMSentry()
        self.assertFalse(sentry.screen_write(np.ones(8), 1, TrustTier.PUBLIC).allowed)
        self.assertTrue(sentry.screen_write(np.ones(8), 1, TrustTier.OWNER).allowed)


if __name__ == "__main__":
    unittest.main()
