"""Unit, numerical parity, manifold invariant, halting, and ptxas spill tests for F1 kernels."""

from __future__ import annotations

import json
import unittest

import torch

from helion.cuda_ext import capture_ptxas_report, get_f1_extension
from helion.models import HelionF1Module
from helion.packing import TIER_SPECS, Tier, Variant


class TestHelionF1Kernels(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not torch.cuda.is_available():
            raise unittest.SkipTest("CUDA not available")
        cls.ext = get_f1_extension()
        cls.ptxas = capture_ptxas_report()

    def test_01_ptxas_zero_spill(self) -> None:
        self.assertEqual(self.ptxas["returncode"], 0, msg=f"ptxas check failed: {self.ptxas}")
        self.assertGreaterEqual(len(self.ptxas["kernels"]), 6, msg=f"Expected >=6 kernels, got {self.ptxas['kernels']}")
        for k in self.ptxas["kernels"]:
            self.assertEqual(k["spill_stores"], 0, msg=f"Spill stores in {k}")
            self.assertEqual(k["spill_loads"], 0, msg=f"Spill loads in {k}")
        print("\n[ptxas report]", json.dumps(
            [
                {
                    "variant": k.get("variant"),
                    "tier": k.get("tier"),
                    "regs": k["registers"],
                    "spill_st": k["spill_stores"],
                    "spill_ld": k["spill_loads"],
                    "stack_b": k["stack_bytes"],
                }
                for k in self.ptxas["kernels"]
            ],
            indent=2,
        ))

    def test_02_exact_packed_byte_budgets(self) -> None:
        for tier, expected in (("32k", 32768), ("64k", 65536)):
            for variant in ("s2", "h3", "real"):
                m = HelionF1Module(variant=variant, tier=tier).cuda()  # type: ignore[arg-type]
                blob = m.export_packed_weights()
                self.assertEqual(blob.dtype, torch.uint8)
                self.assertEqual(blob.numel(), expected)
                self.assertEqual(TIER_SPECS[tier].smem_bytes, expected)  # type: ignore[index]

    def test_03_numerical_parity_all_configs(self) -> None:
        torch.manual_seed(123)
        x = torch.randn(37, 64, device="cuda", dtype=torch.float32) * 0.5  # non-multiple of warp/block
        variants: tuple[Variant, ...] = ("s2", "h3", "real")
        tiers: tuple[Tier, ...] = ("32k", "64k")
        for tier in tiers:
            for variant in variants:
                m = HelionF1Module(variant=variant, tier=tier, dt=0.25).cuda()
                packed = m.export_packed_weights()
                for k_max in (1, 4, 8, 12, 16):
                    y_ref, _, v_ref = m.forward_ref(x, k_max=k_max, quantize_fp16=True, return_state=True)
                    y_cuda, steps_cuda, v_cuda = m.forward_fused(x, k_max=k_max, eps_halt=0.0, packed_weights=packed)
                    max_err = float((y_ref - y_cuda).abs().max().item())
                    v_err = float((v_ref - v_cuda).abs().max().item())
                    self.assertTrue(torch.all(steps_cuda == k_max).item())
                    self.assertLess(
                        max_err,
                        5e-3,
                        msg=f"Parity fail variant={variant} tier={tier} K={k_max} max_err={max_err:.6f}",
                    )
                    self.assertLess(
                        v_err,
                        5e-3,
                        msg=f"Velocity parity fail variant={variant} tier={tier} K={k_max} v_err={v_err:.6f}",
                    )

    def test_04_manifold_invariants_deep_loop(self) -> None:
        torch.manual_seed(7)
        x = torch.randn(128, 64, device="cuda", dtype=torch.float32) * 1.5
        for tier in ("32k", "64k"):
            m_s2 = HelionF1Module(variant="s2", tier=tier, dt=0.35).cuda()
            _, s_16, _ = m_s2.forward_ref(x, k_max=16, quantize_fp16=True, return_state=True)
            _, s_64, _ = m_s2.forward_ref(x, k_max=64, quantize_fp16=True, return_state=True)
            err_16 = float((torch.linalg.vector_norm(s_16, dim=-1) - 1.0).abs().max().item())
            err_64 = float((torch.linalg.vector_norm(s_64, dim=-1) - 1.0).abs().max().item())
            self.assertLess(err_16, 1e-4, msg=f"S2 drift@16={err_16}")
            self.assertLess(err_64, 1e-4, msg=f"S2 drift@64={err_64}")

            m_h3 = HelionF1Module(variant="h3", tier=tier, dt=0.5).cuda()
            with torch.no_grad():
                m_h3.w_in.mul_(3.0)
                m_h3.w_core.mul_(2.5)
            _, x_64, _ = m_h3.forward_ref(x, k_max=64, quantize_fp16=True, return_state=True)
            c = m_h3.p3.detach().to(torch.float16).to(torch.float32).clamp(min=1e-4).view(1, -1)
            c_norm2 = float((c * (x_64 * x_64).sum(dim=-1)).max().item())
            self.assertTrue(torch.isfinite(x_64).all().item())
            self.assertLess(c_norm2, 1.0, msg=f"H3 escaped Poincare ball: max c||x||^2={c_norm2}")

    def test_05_adaptive_halting(self) -> None:
        torch.manual_seed(99)
        for variant in ("s2", "h3", "real"):
            m = HelionF1Module(variant=variant, tier="32k", dt=0.1).cuda()
            with torch.no_grad():
                m.w_core.mul_(0.05)
                m.b_core.zero_()
                if variant in ("s2", "h3"):
                    m.p1.zero_()  # zero omega so zero input is a fixed point
            x_easy = torch.zeros(16, 64, device="cuda", dtype=torch.float32)
            x_hard = torch.randn(16, 64, device="cuda", dtype=torch.float32) * 3.0
            x_mix = torch.cat([x_easy, x_hard], dim=0)
            packed = m.export_packed_weights()
            _, steps, v_final = m.forward_fused(x_mix, k_max=16, eps_halt=1e-3, packed_weights=packed)
            mean_easy = float(steps[:16].float().mean().item())
            mean_hard = float(steps[16:].float().mean().item())
            self.assertLess(mean_easy, 16.0, msg=f"{variant}: easy inputs did not halt early (mean={mean_easy})")
            self.assertLessEqual(mean_easy, mean_hard, msg=f"{variant}: easy ({mean_easy}) > hard ({mean_hard})")
            self.assertTrue(torch.all(v_final[:16] < 1e-3).item(), msg=f"{variant}: easy v_final not < eps")


if __name__ == "__main__":
    unittest.main()
