"""F1 residency, throughput, and NVML joule microbenchmark across K in {4, 8, 12, 16}."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

from helion.cuda_ext import capture_ptxas_report, get_f1_extension
from helion.dag import DagLogger
from helion.io_utils import atomic_write_json
from helion.models import HelionF1Module
from helion.packing import Tier, Variant
from helion.telemetry import NVMLMeter


def _attempt_ncu(variant: str, tier: str, k_val: int, batch: int = 16384) -> dict[str, Any]:
    ncu_bin = "/usr/local/cuda/bin/ncu"
    cmd = [
        ncu_bin,
        "--metrics",
        "lts__t_bytes.sum,dram__bytes.sum",
        "--csv",
        "python3",
        str(Path("benchmarks/f1_ncu_target.py").resolve()),
        "--variant",
        variant,
        "--tier",
        tier,
        "--K",
        str(k_val),
        "--batch",
        str(batch),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    except Exception as exc:
        return {"status": "error", "error": str(exc), "lts__t_bytes.sum": None, "dram__bytes.sum": None, "cmd": " ".join(cmd)}

    combined = proc.stdout + "\n" + proc.stderr
    if "ERR_NVGPUCTRPERM" in combined:
        return {
            "status": "blocked_RmProfilingAdminOnly=1",
            "error": "ERR_NVGPUCTRPERM",
            "lts__t_bytes.sum": None,
            "dram__bytes.sum": None,
            "cmd": "sudo " + " ".join(cmd),
        }
    if proc.returncode != 0:
        return {
            "status": "failed",
            "error": combined.strip().splitlines()[-1][:240] if combined.strip() else f"rc={proc.returncode}",
            "lts__t_bytes.sum": None,
            "dram__bytes.sum": None,
            "cmd": " ".join(cmd),
        }
    # Parse CSV rows for metric values
    lts_bytes = None
    dram_bytes = None
    for line in proc.stdout.splitlines():
        if "helion_f1_persistent_kernel" in line and "lts__t_bytes.sum" in line:
            parts = [p.strip('"') for p in line.split(",")]
            try:
                lts_bytes = float(parts[-1])
            except ValueError:
                pass
        if "helion_f1_persistent_kernel" in line and "dram__bytes.sum" in line:
            parts = [p.strip('"') for p in line.split(",")]
            try:
                dram_bytes = float(parts[-1])
            except ValueError:
                pass
    return {
        "status": "ok",
        "error": None,
        "lts__t_bytes.sum": lts_bytes,
        "dram__bytes.sum": dram_bytes,
        "cmd": " ".join(cmd),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="results/f1/residency_bench_v2.json")
    parser.add_argument("--dag-node", default="n003_f1_v2_residency")
    parser.add_argument("--parent", default="n001_f1_residency")
    args = parser.parse_args()

    os.environ.setdefault("CUDA_HOME", "/usr/local/cuda")
    get_f1_extension()
    ptxas = capture_ptxas_report()
    meter = NVMLMeter(device_index=0)

    batch = 131072
    repeats_per_trial = 40
    seeds = [42, 43, 44]
    k_values = [4, 8, 12, 16]
    tiers: list[Tier] = ["32k", "64k"]
    variants: list[Variant] = ["s2", "h3", "real"]

    results: list[dict[str, Any]] = []
    try:
        for tier in tiers:
            for variant in variants:
                for k_val in k_values:
                    trial_evals_per_sec: list[float] = []
                    trial_ns_per_eval_step: list[float] = []
                    trial_uj_per_eval: list[float] = []
                    trial_wall_s: list[float] = []
                    trial_joules: list[float] = []
                    peak_vram_alloc = 0
                    peak_vram_res = 0
                    energy_src = None

                    for seed in seeds:
                        torch.manual_seed(seed)
                        m = HelionF1Module(variant=variant, tier=tier, dt=0.25).cuda()
                        packed = m.export_packed_weights()
                        x = torch.randn(batch, 64, device="cuda", dtype=torch.float32) * 0.5
                        # Warmup
                        for _ in range(3):
                            m.forward_fused(x, k_max=k_val, eps_halt=0.0, packed_weights=packed)
                        torch.cuda.synchronize()

                        with meter.measure() as meas:
                            for _ in range(repeats_per_trial):
                                m.forward_fused(x, k_max=k_val, eps_halt=0.0, packed_weights=packed)

                        total_evals = batch * repeats_per_trial
                        eps_val = total_evals / meas.wall_seconds
                        ns_eval_step = (meas.wall_seconds * 1e9) / (total_evals * k_val)
                        trial_evals_per_sec.append(eps_val)
                        trial_ns_per_eval_step.append(ns_eval_step)
                        trial_wall_s.append(meas.wall_seconds)
                        if meas.gpu_joules is not None:
                            trial_joules.append(meas.gpu_joules)
                            trial_uj_per_eval.append((meas.gpu_joules * 1e6) / total_evals)
                        energy_src = meas.energy_source
                        peak_vram_alloc = max(peak_vram_alloc, meas.peak_vram_allocated_bytes or 0)
                        peak_vram_res = max(peak_vram_res, meas.peak_vram_reserved_bytes or 0)

                    # Match ptxas entry
                    p_info = next(
                        (p for p in ptxas["kernels"] if p.get("family") == "f1" and p.get("variant") == variant and p.get("tier") == tier),
                        {},
                    )
                    rec = {
                        "tier": tier,
                        "variant": variant,
                        "K": k_val,
                        "batch": batch,
                        "repeats_per_trial": repeats_per_trial,
                        "seeds": seeds,
                        "evals_per_sec_mean": float(np.mean(trial_evals_per_sec)),
                        "evals_per_sec_std": float(np.std(trial_evals_per_sec)),
                        "ns_per_eval_step_mean": float(np.mean(trial_ns_per_eval_step)),
                        "ns_per_eval_step_std": float(np.std(trial_ns_per_eval_step)),
                        "wall_seconds_mean": float(np.mean(trial_wall_s)),
                        "gpu_joules_mean": float(np.mean(trial_joules)) if trial_joules else None,
                        "uj_per_eval_mean": float(np.mean(trial_uj_per_eval)) if trial_uj_per_eval else None,
                        "uj_per_eval_std": float(np.std(trial_uj_per_eval)) if trial_uj_per_eval else None,
                        "energy_source": energy_src,
                        "peak_vram_allocated_bytes": peak_vram_alloc,
                        "peak_vram_reserved_bytes": peak_vram_res,
                        "registers": p_info.get("registers"),
                        "spill_stores": p_info.get("spill_stores"),
                        "spill_loads": p_info.get("spill_loads"),
                    }
                    results.append(rec)
                    print(
                        f"{tier:3s} {variant:4s} K={k_val:2d} | "
                        f"{rec['evals_per_sec_mean']/1e6:6.3f}M evals/s | "
                        f"{rec['ns_per_eval_step_mean']:6.2f} ns/(eval*step) | "
                        f"{rec['uj_per_eval_mean']:.4f} uJ/eval | "
                        f"regs={rec['registers']} spill={rec['spill_stores']}/{rec['spill_loads']}"
                    )

        # Single ncu probe (s2 32k K=16) so we don't spam ERR_NVGPUCTRPERM 24x;
        # if it succeeds, run all K in {4, 8, 12, 16} across s2/h3/real.
        ncu_results: dict[str, Any] = {}
        first_probe = _attempt_ncu("s2", "32k", 16)
        ncu_results["32k_s2_K16"] = first_probe
        if first_probe["status"] == "ok":
            for tier in tiers:
                for variant in variants:
                    for k_val in k_values:
                        key = f"{tier}_{variant}_K{k_val}"
                        if key not in ncu_results:
                            ncu_results[key] = _attempt_ncu(variant, tier, k_val)
        else:
            print(f"\n[ncu] {first_probe['status']}: {first_probe['error']}")
            print(f"[ncu] Run manually with elevated privileges:\n  {first_probe['cmd']}")

        payload = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "batch": batch,
            "repeats_per_trial": repeats_per_trial,
            "seeds": seeds,
            "k_values": k_values,
            "ptxas_any_spill": ptxas["any_spill"],
            "ptxas_log_path": ptxas["log_path"],
            "records": results,
            "ncu": ncu_results,
        }
        out_path = Path(args.out)
        atomic_write_json(out_path, payload, mode=0o644)

        # Summarize K=16 speedups vs real control
        k16_map = {(r["tier"], r["variant"]): r for r in results if r["K"] == 16}
        summary = {}
        for tier in tiers:
            r_real = k16_map[(tier, "real")]["evals_per_sec_mean"]
            summary[f"{tier}_K16_s2_vs_real_speedup"] = round(k16_map[(tier, "s2")]["evals_per_sec_mean"] / r_real, 4)
            summary[f"{tier}_K16_h3_vs_real_speedup"] = round(k16_map[(tier, "h3")]["evals_per_sec_mean"] / r_real, 4)
            summary[f"{tier}_K16_s2_evals_per_sec"] = round(k16_map[(tier, "s2")]["evals_per_sec_mean"], 1)
            summary[f"{tier}_K16_h3_evals_per_sec"] = round(k16_map[(tier, "h3")]["evals_per_sec_mean"], 1)
            summary[f"{tier}_K16_real_evals_per_sec"] = round(r_real, 1)
        summary["ncu_status"] = first_probe["status"]
        summary["dram__bytes.sum"] = first_probe["dram__bytes.sum"]
        summary["lts__t_bytes.sum"] = first_probe["lts__t_bytes.sum"]
        summary["ptxas_any_spill"] = ptxas["any_spill"]

        DagLogger().record(
            node_id=args.dag_node,
            parent_ids=[args.parent] if args.parent else [],
            stage="f1_residency_v2",
            metrics=summary,
            ncu_profile_path=None,
            nvml_ledger_path=str(out_path),
            note=(
                f"Persistent SMEM F1-v2 (32k=4w x2/SM, 64k=8w x1/SM) across K=4..16, B={batch}, 3 seeds.\n"
                f"PTXAS any_spill={ptxas['any_spill']} across {len(ptxas['kernels'])} kernels.\n"
                f"32k K=16 speedup vs real: s2={summary['32k_K16_s2_vs_real_speedup']}x, h3={summary['32k_K16_h3_vs_real_speedup']}x.\n"
                f"64k K=16 speedup vs real: s2={summary['64k_K16_s2_vs_real_speedup']}x, h3={summary['64k_K16_h3_vs_real_speedup']}x.\n"
                f"ncu status: {first_probe['status']} (counters null when unprivileged)."
            ),
        )
        print(f"\nSaved {out_path} and appended DAG node {args.dag_node}.")
    finally:
        meter.close()


if __name__ == "__main__":
    main()
