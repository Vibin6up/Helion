"""Gate 1: Single-stream B=1/B=4 Discord latency & fused RadialDyT vs s2/h3/real micro-benchmark."""

from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

from helion.cuda_ext import capture_ptxas_report, get_f1_extension, query_kernel_attrs
from helion.dag import DagLogger
from helion.io_utils import atomic_write_json
from helion.models import HelionF1Module
from helion.ncu_ingest import check_ncu_regression
from helion.packing import Tier, Variant
from helion.telemetry import NVMLMeter


def _pick_repeats(fn, min_wall_s: float = 0.35, min_reps: int = 20) -> int:
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(20):
        fn()
    torch.cuda.synchronize()
    per = max((time.perf_counter() - t0) / 20.0, 1e-7)
    return max(min_reps, int(np.ceil(min_wall_s / per)))


def main() -> None:
    os.environ.setdefault("CUDA_HOME", "/usr/local/cuda")
    get_f1_extension()
    ptxas = capture_ptxas_report(force_rebuild=False)
    assert not ptxas["any_spill"], f"Spill detected: {ptxas}"

    # Verify M3.3 regression gate against archived silicon trace
    reg = check_ncu_regression("results/m3/ncu_m3_s2_64k_K16.csv", io_floor_bytes=5439488)
    print(f"[regression anchor m3-ncu-verified] passed={reg['passed']} reason={reg['reason']}")
    assert reg["passed"], f"Regression check failed: {reg}"

    meter = NVMLMeter(device_index=0)
    tiers: list[Tier] = ["32k", "64k"]
    variants: list[Variant] = ["s2", "h3", "real", "dyt"]
    batches = [1, 4, 16, 64, 256, 16384]
    k_val = 8
    records: list[dict[str, Any]] = []

    try:
        print("\n=== G1 Single-Stream Latency & Fused RadialDyT Benchmark (K=8) ===")
        for tier in tiers:
            for variant in variants:
                torch.manual_seed(42)
                m = HelionF1Module(variant=variant, tier=tier, dt=0.25).cuda()
                packed = m.export_packed_weights()
                attrs = query_kernel_attrs("f1", variant, 32768 if tier == "32k" else 65536)
                for b_sz in batches:
                    x = torch.randn(b_sz, 64, device="cuda", dtype=torch.float32) * 0.5
                    fn = lambda: m.forward_fused(x, k_max=k_val, eps_halt=0.0, packed_weights=packed)
                    # Cap small-batch reps to keep total runtime crisp
                    reps = _pick_repeats(fn, min_wall_s=0.35 if b_sz in (1, 16384) else 0.15, min_reps=50)
                    if b_sz <= 16:
                        reps = min(reps, 5000)
                    with meter.measure() as meas:
                        for _ in range(reps):
                            fn()
                    lat_us = (meas.wall_seconds * 1e6) / reps
                    eps = (b_sz * reps) / meas.wall_seconds
                    uj = (meas.gpu_joules * 1e6 / (b_sz * reps)) if (meas.gpu_joules and meas.gpu_joules > 0) else None
                    rec = {
                        "tier": tier,
                        "variant": variant,
                        "K": k_val,
                        "batch": b_sz,
                        "reps": reps,
                        "latency_us_per_call": round(lat_us, 3),
                        "evals_per_sec": round(eps, 1),
                        "uj_per_eval": round(uj, 4) if uj is not None else None,
                        "regs": attrs["registers_per_thread"],
                        "active_warps_per_sm": attrs["active_warps_per_sm"],
                    }
                    records.append(rec)
                    if b_sz in (1, 4, 16384):
                        uj_s = f"{uj:.2f}" if uj is not None else "null"
                        print(
                            f"  {tier:3s} {variant:4s} B={b_sz:5d} | {lat_us:7.2f} us/call | "
                            f"{eps/1e6:6.3f}M ev/s | {uj_s:>6s} uJ/ev | regs={attrs['registers_per_thread']}"
                        )

        ncu_dyt_cmd = (
            'sudo env PYTHONPATH=".:$HOME/.local/lib/python3.14/site-packages" '
            "/usr/local/cuda/bin/ncu "
            "--metrics lts__t_bytes.sum,dram__bytes.sum,"
            "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum,"
            "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum,"
            "smsp__warp_issue_stalled_mio_throttle_per_warp_active.pct,"
            "smsp__warp_issue_stalled_math_pipe_throttle_per_warp_active.pct,"
            "lts__t_sector_hit_rate.pct --csv "
            "python3 benchmarks/f1_ncu_target.py --variant dyt --tier 64k --K 16 --batch 16384"
        )
        ncu_b1_cmd = (
            'sudo env PYTHONPATH=".:$HOME/.local/lib/python3.14/site-packages" '
            "/usr/local/cuda/bin/ncu "
            "--metrics lts__t_bytes.sum,dram__bytes.sum,"
            "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum,"
            "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum,"
            "smsp__warp_issue_stalled_mio_throttle_per_warp_active.pct,"
            "lts__t_sector_hit_rate.pct --csv "
            "python3 benchmarks/f1_ncu_target.py --variant s2 --tier 64k --K 16 --batch 1"
        )
        payload = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "regression_anchor_tag": "m3-ncu-verified",
            "regression_check": reg,
            "ptxas_kernel_count": len(ptxas["kernels"]),
            "ptxas_any_spill": ptxas["any_spill"],
            "records": records,
            "ncu_dyt_note": "RadialDyT fused into helion_f1_persistent_kernel (variant=3); SFU/XU ncu counter uncollected until sudo run.",
            "ncu_cmd_dyt_sfu": ncu_dyt_cmd,
            "ncu_cmd_b1": ncu_b1_cmd,
        }
        out_path = Path("results/g1/g1_single_stream_dyt.json")
        atomic_write_json(out_path, payload, mode=0o644)

        b1_s2 = next(r for r in records if r["tier"] == "32k" and r["variant"] == "s2" and r["batch"] == 1)
        b1_dyt = next(r for r in records if r["tier"] == "32k" and r["variant"] == "dyt" and r["batch"] == 1)
        b16k_64_s2 = next(r for r in records if r["tier"] == "64k" and r["variant"] == "s2" and r["batch"] == 16384)
        b16k_64_dyt = next(r for r in records if r["tier"] == "64k" and r["variant"] == "dyt" and r["batch"] == 16384)
        b16k_64_real = next(r for r in records if r["tier"] == "64k" and r["variant"] == "real" and r["batch"] == 16384)

        DagLogger().record(
            node_id="n014_g1_single_stream_dyt",
            parent_ids=["n013_m3_ncu_verified"],
            stage="g1_single_stream_dyt",
            metrics={
                "regression_passed": reg["passed"],
                "ptxas_kernels": len(ptxas["kernels"]),
                "ptxas_any_spill": ptxas["any_spill"],
                "32k_s2_B1_us": b1_s2["latency_us_per_call"],
                "32k_dyt_B1_us": b1_dyt["latency_us_per_call"],
                "64k_s2_B16384_evals_s": b16k_64_s2["evals_per_sec"],
                "64k_dyt_B16384_evals_s": b16k_64_dyt["evals_per_sec"],
                "64k_real_B16384_evals_s": b16k_64_real["evals_per_sec"],
                "64k_dyt_vs_real_speedup": round(b16k_64_dyt["evals_per_sec"] / b16k_64_real["evals_per_sec"], 3),
            },
            ncu_profile_path=None,
            nvml_ledger_path=str(out_path),
            note=(
                f"Gate 1 single-stream B=1..16384 + fused CUDA RadialDyT ({len(ptxas['kernels'])} kernels, 0 spills).\n"
                f"Tag m3-ncu-verified regression check PASSED.\n"
                f"B=1 32k latency: s2={b1_s2['latency_us_per_call']:.1f}us, dyt={b1_dyt['latency_us_per_call']:.1f}us.\n"
                f"64k B=16384 K=8: s2={b16k_64_s2['evals_per_sec']/1e6:.2f}M/s, dyt={b16k_64_dyt['evals_per_sec']/1e6:.2f}M/s, real={b16k_64_real['evals_per_sec']/1e6:.2f}M/s."
            ),
        )
        print(f"\nSaved {out_path} and appended DAG node n014_g1_single_stream_dyt.")
    finally:
        meter.close()


if __name__ == "__main__":
    main()
