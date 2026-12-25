"""Standalone NCU profiling target for P2.3 Solis MoRAM L2 channel-scaling cliff."""

from __future__ import annotations

import argparse

import torch
import torch.nn.functional as F

from helion.solis_upgrades import MoRAMBank


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--channels", type=int, default=1000)
    parser.add_argument("--k-top", type=int, default=8)
    args = parser.parse_args()

    torch.manual_seed(42)
    bank = MoRAMBank(total_channels=args.channels, key_dim=64, out_dim=8, l2_hot_capacity=min(384, args.channels), device="cuda")
    cents = F.normalize(torch.randn(args.channels, 64, device="cuda"), dim=-1)
    for ch in range(args.channels):
        bank.populate_channel(ch, cents[ch], cents[ch : ch + 1], torch.ones((1, 8), device="cuda"))
    q = cents[0]
    for _ in range(3):
        bank.read_with_lru(q, k_top=args.k_top)
    torch.cuda.synchronize()
    for ch in range(min(32, args.channels)):
        bank.read_with_lru(cents[ch], k_top=args.k_top)
    torch.cuda.synchronize()


if __name__ == "__main__":
    main()
