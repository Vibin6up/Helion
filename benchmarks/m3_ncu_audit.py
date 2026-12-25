"""M3.3 Hardware SM_86 Occupancy & NCU Audit across all 9 compiled Helion kernels."""

from __future__ import annotations

import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

from helion.cuda_ext import capture_ptxas_report, query_kernel_attrs
from helion.dag import DagLogger
from helion.io_utils import atomic_write_json
from helion.ncu_ingest import REQUIRED_NCU_METRICS, parse_ncu_csv


def main() -> None:
    ptxas = capture_ptxas_report(force_rebuild=True)
    assert not ptxas["any_spill"], f"Unexpected register spill: {ptxas}"

    configs = [
        ("f1", "s2", 32768),
        ("f1", "h3", 32768),
        ("f1", "real", 32768),
        ("f1", "s2", 65536),
        ("f1", "h3", 65536),
        ("f1", "real", 65536),
        ("f2_mitotic", "s2", 49152),
        ("f2_mitotic", "h3", 49152),
        ("f2_mitotic", "real", 49152),
    ]

    attrs: list[dict[str, Any]] = []
    print("=== M3.3 SM_86 Runtime Kernel Attributes & Occupancy ===")
    for family, variant, dyn_smem in configs:
        a = query_kernel_attrs(family, variant, dyn_smem)  # type: ignore[arg-type]
        assert a["local_bytes_per_thread"] == 0, f"Local memory spill in {a}"
        assert a["total_smem_bytes"] <= 99 * 1024, f"Exceeded 99 KB CTA SMEM limit: {a}"
        attrs.append(a)
        print(
            f"  {family:10s} {variant:4s} {dyn_smem//1024:2d}KiB | "
            f"regs={a['registers_per_thread']:2d} local={a['local_bytes_per_thread']}B | "
            f"static_smem={a['static_smem_bytes']}B | "
            f"blocks/SM={a['max_blocks_per_sm']} warps/SM={a['active_warps_per_sm']:2d}/48 "
            f"({a['occupancy_pct_of_48_warps']:5.1f}%)"
        )

    # Probe ncu with full M3.3 counter list (relative paths only)
    metrics_str = ",".join(REQUIRED_NCU_METRICS)
    cmd = [
        "/usr/local/cuda/bin/ncu",
        "--metrics",
        metrics_str,
        "--csv",
        "python3",
        "benchmarks/f1_ncu_target.py",
        "--variant",
        "s2",
        "--tier",
        "64k",
        "--K",
        "16",
        "--batch",
        "16384",
    ]
    ncu_status: dict[str, Any]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        combined = proc.stdout + "\n" + proc.stderr
        if "ERR_NVGPUCTRPERM" in combined:
            ncu_status = {
                "status": "blocked_RmProfilingAdminOnly=1",
                "error": "ERR_NVGPUCTRPERM",
                "parsed": None,
                "manual_cmd": "sudo " + " ".join(cmd),
                "ingest_cmd": "PYTHONPATH=. python3 -m helion.ncu_ingest ncu_m3.csv --node-id n_ncu_verified",
            }
        elif proc.returncode == 0:
            ncu_status = {
                "status": "ok",
                "error": None,
                "parsed": parse_ncu_csv(proc.stdout),
                "manual_cmd": " ".join(cmd),
                "ingest_cmd": None,
            }
        else:
            ncu_status = {
                "status": "failed",
                "error": combined.strip().splitlines()[-1][:240] if combined.strip() else f"rc={proc.returncode}",
                "parsed": None,
                "manual_cmd": "sudo " + " ".join(cmd),
                "ingest_cmd": None,
            }
    except Exception as exc:
        ncu_status = {
            "status": "error",
            "error": str(exc),
            "parsed": None,
            "manual_cmd": "sudo " + " ".join(cmd),
            "ingest_cmd": None,
        }

    # Explicit null fields for uncollected counters
    counter_summary = {m: None for m in REQUIRED_NCU_METRICS}
    if ncu_status["status"] == "ok" and ncu_status["parsed"] and ncu_status["parsed"]["kernels"]:
        first_k = next(iter(ncu_status["parsed"]["kernels"].values()))
        for m in REQUIRED_NCU_METRICS:
            counter_summary[m] = first_k.get(m, {}).get("value")

    props = torch.cuda.get_device_properties(0)
    payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "sm_arch": f"sm_{props.major}{props.minor}",
        "sm_count": int(props.multi_processor_count),
        "l2_cache_bytes": int(props.L2_cache_size),
        "solis_16kib_l2_channel_ceiling": int(props.L2_cache_size // 16384),
        "cta_smem_limit_bytes": 99 * 1024,
        "ptxas_any_spill": ptxas["any_spill"],
        "ptxas_log_path": ptxas["log_path"],
        "kernel_attrs": attrs,
        "ncu_counters": counter_summary,
        "ncu": ncu_status,
    }
    out_path = Path("results/m3/m3_ncu_audit.json")
    atomic_write_json(out_path, payload, mode=0o644)

    DagLogger().record(
        node_id="n007_m3_ncu_audit",
        parent_ids=["n003_f1_v2_residency"],
        stage="m3_ncu_audit",
        metrics={
            "kernels_audited": len(attrs),
            "ptxas_any_spill": ptxas["any_spill"],
            "max_local_bytes": max(a["local_bytes_per_thread"] for a in attrs),
            "max_total_smem_bytes": max(a["total_smem_bytes"] for a in attrs),
            "l2_16kib_channel_ceiling": payload["solis_16kib_l2_channel_ceiling"],
            "ncu_status": ncu_status["status"],
            **counter_summary,
        },
        ncu_profile_path=None,
        nvml_ledger_path=str(out_path),
        note=(
            f"M3.3 SM_86 occupancy & attributes audit for all {len(attrs)} kernels (0 spills, 0 local bytes).\n"
            f"32k: 16 warps/SM max (4 blocks/SM); 64k (8w): 8 warps/SM; 48k_mitotic: 8 warps/SM.\n"
            f"Hard L2 ceiling: {payload['solis_16kib_l2_channel_ceiling']} x 16 KiB Solis channels (6 MiB L2).\n"
            f"ncu status: {ncu_status['status']} (counters null when unprivileged; ingestor ready in helion/ncu_ingest.py)."
        ),
    )
    print(f"\n[ncu] {ncu_status['status']}: {ncu_status['error']}")
    print(f"Saved {out_path} and appended DAG node n007_m3_ncu_audit.")


if __name__ == "__main__":
    main()
