"""Unit, numerical parity, zero-shock, nullspace, atomic 0o600, and anisotropy tests for F2."""

from __future__ import annotations

import os
import stat
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F

from helion.anisotropy import linear_cue_decodability, measure_perturbation_anisotropy
from helion.cuda_ext import capture_ptxas_report, f2_mitotic_forward
from helion.models import HelionF1Module
from helion.packing import MITOTIC_CHANNEL_BYTES, pack_mitotic_channel
from helion.solis_bank import Rank2CayleyContextSpinor, SolisAutoMitosisBank


class TestHelionF2Mitosis(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not torch.cuda.is_available():
            raise unittest.SkipTest("CUDA not available")
        cls.ptxas = capture_ptxas_report(force_rebuild=False)

    def test_01_ptxas_all_9_kernels_zero_spill(self) -> None:
        self.assertEqual(self.ptxas["returncode"], 0)
        self.assertGreaterEqual(len(self.ptxas["kernels"]), 9, msg=f"Got {len(self.ptxas['kernels'])} kernels")
        for k in self.ptxas["kernels"]:
            self.assertEqual(k["spill_stores"], 0, msg=f"Spill store in {k}")
            self.assertEqual(k["spill_loads"], 0, msg=f"Spill load in {k}")

    def test_02_f2_mitotic_kernel_parity_across_bank(self) -> None:
        torch.manual_seed(2026)
        bank = SolisAutoMitosisBank(max_channels=256, device="cuda")
        # Populate channels 0, 63, 255 with random weights
        for ch_idx in range(256):
            bank.spawn_channel(torch.randn(64, device="cuda"), reason="test")
        for ch_idx in (0, 63, 255):
            bank.m_field[ch_idx] = torch.randn(64, 3, 32, device="cuda") * 0.1
            bank.m_assoc[ch_idx] = torch.randn(64, 8, device="cuda") * 0.25
            bank._sync_channel_to_u8(ch_idx)

        x = torch.randn(41, 64, device="cuda") * 0.5
        k_key = F.normalize(torch.randn(41, 64, device="cuda"), dim=-1)

        for variant in ("s2", "h3", "real"):
            m = HelionF1Module(variant=variant, tier="32k", dt=0.25).cuda()
            packed_core = m.export_packed_weights()
            for ch_idx in (0, 63, 255):
                y_ref, v_ref = m.forward_mitotic_ref(
                    x,
                    bank.m_field[ch_idx],
                    bank.m_assoc[ch_idx],
                    k_key=k_key,
                    k_max=8,
                    mitosis_gain=0.8,
                    quantize_fp16=True,
                )
                y_cuda, steps_cuda, v_cuda = f2_mitotic_forward(
                    packed_core=packed_core,
                    bank_u8=bank.bank_u8,
                    channel_id=ch_idx,
                    x_in=x,
                    k_key=k_key,
                    variant=variant,
                    k_max=8,
                    dt=0.25,
                    eps_halt=0.0,
                    mitosis_gain=0.8,
                )
                self.assertTrue(torch.all(steps_cuda == 8).item())
                self.assertLess((y_ref - y_cuda).abs().max().item(), 5e-3)
                self.assertLess((v_ref - v_cuda).abs().max().item(), 5e-3)

    def test_03_rank2_context_spinor_unit_norm(self) -> None:
        torch.manual_seed(5)
        ctx = Rank2CayleyContextSpinor(dim=64, tau_scale=0.35, device="cuda")
        for _ in range(100):
            s = ctx.update(torch.randn(64, device="cuda") * 2.0)
            err = abs(float(torch.linalg.vector_norm(s).item()) - 1.0)
            self.assertLess(err, 1e-5)

    def test_04_oblique_nullspace_zero_leakage(self) -> None:
        torch.manual_seed(11)
        bank = SolisAutoMitosisBank(max_channels=16, device="cuda")
        bank.spawn_channel(torch.randn(64, device="cuda"), reason="base")
        # 20 orthonormal protected anchors + 1 target to rectify
        q, _ = torch.linalg.qr(torch.randn(64, 21, device="cuda", dtype=torch.float64))
        k_keep = q[:, :20].T.to(torch.float32)  # [20, 64]
        v_keep = torch.randn(20, 8, device="cuda")
        k_bad = q[:, 20].to(torch.float32)
        v_wrong = torch.randn(8, device="cuda")
        v_true = -v_wrong

        bank.write_batch_woodbury(0, torch.cat([k_keep, k_bad.unsqueeze(0)], dim=0), torch.cat([v_keep, v_wrong.unsqueeze(0)], dim=0))
        stats = bank.rectify_oblique_nullspace(0, k_bad, v_true, k_keep)
        self.assertLess(stats["keep_drift_fp64_max"], 1e-6)
        self.assertLess(stats["target_err_after_fp64"], 1e-6)
        self.assertLess(stats["keep_drift_fp16_max"], 5e-3)
        self.assertLess(stats["target_err_after_fp16"], 5e-3)

    def test_05_atomic_0o600_checkpoint_and_zero_diff(self) -> None:
        torch.manual_seed(17)
        bank = SolisAutoMitosisBank(max_channels=8, device="cuda")
        ch = bank.spawn_channel(torch.randn(64, device="cuda"), reason="init")
        bank.delta_write(ch, torch.randn(64, device="cuda"), torch.randn(8, device="cuda"))
        bank.context_spinor.update(torch.randn(64, device="cuda"))
        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "bank.pt"
            sha1 = bank.save_checkpoint(ckpt)
            mode = stat.S_IMODE(os.stat(ckpt).st_mode)
            self.assertEqual(mode, 0o600)
            snap = bank.snapshot()
            bank2 = SolisAutoMitosisBank(max_channels=8, device="cuda")
            sha2 = bank2.load_checkpoint(ckpt)
            self.assertEqual(sha1, sha2)
            self.assertEqual(bank2.active_count, bank.active_count)
            self.assertEqual((bank2.bank_u8[:1] - snap["bank_u8"]).abs().max().item(), 0)
            self.assertEqual((bank2.m_assoc[:1] - snap["m_assoc"]).abs().max().item(), 0.0)

    def test_06_perturbation_anisotropy_finite(self) -> None:
        torch.manual_seed(23)
        m = HelionF1Module(variant="h3", tier="32k", dt=0.25).cuda()
        x = torch.randn(64, 64, device="cuda")
        labels = torch.randint(0, 4, (64,), device="cuda")
        res = measure_perturbation_anisotropy(m, x, k_max=8, eps=0.05, n_ortho=8, seed=23)
        self.assertGreater(res["anisotropy_ratio_rad"], 0.0)
        self.assertTrue(torch.isfinite(torch.tensor(res["anisotropy_ratio_rad"])).item())
        _, traj, _ = m.forward_ref(x, k_max=8, return_trajectory=True)
        dec = linear_cue_decodability(traj[:, -1].reshape(64, -1), labels)
        self.assertGreaterEqual(dec, 0.0)
        self.assertLessEqual(dec, 1.0)


if __name__ == "__main__":
    unittest.main()
