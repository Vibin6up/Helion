"""Minimal single-kernel target for Nsight Compute (ncu) L2/DRAM verification."""

from __future__ import annotations

import argparse

import torch

from helion.models import HelionF1Module


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=["s2", "h3", "real", "dyt"], default="s2")
    parser.add_argument("--tier", choices=["32k", "64k"], default="32k")
    parser.add_argument("--K", type=int, default=16)
    parser.add_argument("--batch", type=int, default=16384)
    parser.add_argument("--eps-halt", type=float, default=0.0)
    args = parser.parse_args()

    torch.manual_seed(42)
    m = HelionF1Module(variant=args.variant, tier=args.tier, dt=0.25).cuda()
    packed = m.export_packed_weights()
    x = torch.randn(args.batch, 64, device="cuda", dtype=torch.float32) * 0.5
    # Warmup
    m.forward_fused(x, k_max=args.K, eps_halt=args.eps_halt, packed_weights=packed)
    torch.cuda.synchronize()
    # Profiled call
    m.forward_fused(x, k_max=args.K, eps_halt=args.eps_halt, packed_weights=packed)
    torch.cuda.synchronize()


if __name__ == "__main__":
    main()
