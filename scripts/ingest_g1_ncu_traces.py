"""Parse, verify, archive, and log Gate 1 RadialDyT SFU/XU and B=1 Nsight Compute traces."""

from __future__ import annotations

import argparse
import csv
import io
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from helion.dag import DagLogger
from helion.io_utils import atomic_write_json
from helion.ncu_ingest import REQUIRED_NCU_METRICS, check_ncu_regression


def _extract_launches(csv_path: Path, kernel_substr: str = "helion_f1_persistent_kernel") -> list[dict[str, Any]]:
    raw = csv_path.read_text(encoding="utf-8")
    lines = [ln for ln in raw.splitlines() if ln.strip() and not ln.startswith("==")]
    if not lines:
        return []
    reader = csv.DictReader(io.StringIO("\n".join(lines)))
    if not reader.fieldnames or "Metric Name" not in reader.fieldnames:
        return []
    by_id: dict[str, dict[str, Any]] = {}
    for row in reader:
        kn = (row.get("Kernel Name") or "").strip()
        if kernel_substr not in kn:
            continue
        lid = (row.get("ID") or "").strip()
        rec = by_id.setdefault(
            lid,
            {
                "id": int(lid) if lid.isdigit() else lid,
                "kernel_name": kn,
                "block_size": (row.get("Block Size") or "").strip(),
                "grid_size": (row.get("Grid Size") or "").strip(),
                "metrics": {},
            },
        )
        mname = (row.get("Metric Name") or "").strip()
        mval_raw = (row.get("Metric Value") or "").replace(",", "").strip()
        try:
            rec["metrics"][mname] = float(mval_raw)
        except ValueError:
            rec["metrics"][mname] = None
    return list(by_id.values())


def _io_floor_bytes(batch: int, d_in: int = 64, d_out: int = 16, weights_b: int = 65536) -> int:
    return batch * d_in * 4 + batch * d_out * 4 + batch * 4 + batch * 4 + weights_b


def _annotate_launches(launches: list[dict[str, Any]], batch: int, k_steps: int = 16) -> tuple[int, list[dict[str, Any]]]:
    floor_b = _io_floor_bytes(batch=batch)
    total_inner = batch * k_steps
    for rec in launches:
        dram = rec["metrics"].get("dram__bytes.sum")
        if dram is not None:
            excess = dram - floor_b
            rec["dram_over_io_floor_ratio"] = round(dram / floor_b, 6)
            rec["excess_dram_bytes"] = int(excess)
            rec["excess_dram_bytes_per_inner_step"] = round(excess / max(total_inner, 1), 4)
    return floor_b, launches


def _sanitize_csv_text(raw: str) -> str:
    """Strip any accidental local host path references before archiving under results/."""
    out_lines = []
    for ln in raw.splitlines():
        if ln.startswith("=="):
            # Keep NCU status lines free of absolute paths
            if "Connected to process" in ln or "Disconnected from process" in ln:
                continue
        out_lines.append(ln)
    return "\n".join(out_lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dyt-csv", default="ncu_dyt.csv")
    parser.add_argument("--b1-csv", default="ncu_b1.csv")
    parser.add_argument("--out-json", default="results/g1/ncu_g1_traces_verified.json")
    parser.add_argument("--no-dag", action="store_true")
    args = parser.parse_args()

    # 1. Confirm m3-ncu-verified regression anchor still passes
    anchor_reg = check_ncu_regression("results/m3/ncu_m3_s2_64k_K16.csv", io_floor_bytes=_io_floor_bytes(16384))
    assert anchor_reg["passed"], f"m3-ncu-verified regression anchor failed: {anchor_reg}"

    dyt_src = Path(args.dyt_csv)
    b1_src = Path(args.b1_csv)
    if not dyt_src.exists() or not b1_src.exists():
        raise FileNotFoundError(f"Expected both {dyt_src} and {b1_src} to exist.")

    dyt_dst = Path("results/g1/ncu_g1_dyt_64k_K16.csv")
    b1_dst = Path("results/g1/ncu_g1_s2_64k_K16_B1.csv")
    dyt_dst.parent.mkdir(parents=True, exist_ok=True)
    dyt_dst.write_text(_sanitize_csv_text(dyt_src.read_text(encoding="utf-8")), encoding="utf-8")
    b1_dst.write_text(_sanitize_csv_text(b1_src.read_text(encoding="utf-8")), encoding="utf-8")

    dyt_floor, dyt_launches = _annotate_launches(_extract_launches(dyt_dst), batch=16384, k_steps=16)
    b1_floor, b1_launches = _annotate_launches(_extract_launches(b1_dst), batch=1, k_steps=16)
    assert dyt_launches, f"No helion_f1_persistent_kernel launches found in {dyt_dst}"
    assert b1_launches, f"No helion_f1_persistent_kernel launches found in {b1_dst}"

    dyt_reg = check_ncu_regression(dyt_dst, io_floor_bytes=dyt_floor)
    b1_reg = check_ncu_regression(b1_dst, io_floor_bytes=b1_floor)

    dyt_last = dyt_launches[-1]
    b1_last = b1_launches[-1]

    # Compare against verified M3.3 s2 baseline
    m3_ref = json.loads(Path("results/m3/ncu_m3_verified.json").read_text(encoding="utf-8"))
    s2_ref_m = m3_ref["launches"][-1]["metrics"]

    payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "anchor_regression_passed": anchor_reg["passed"],
        "dyt_64k_K16_B16384": {
            "csv_path": str(dyt_dst),
            "io_floor_bytes": dyt_floor,
            "regression": dyt_reg,
            "launches": dyt_launches,
            "vs_s2_m3_baseline": {
                "s2_mio_throttle_pct": s2_ref_m.get("smsp__warp_issue_stalled_mio_throttle_per_warp_active.pct"),
                "dyt_mio_throttle_pct": dyt_last["metrics"].get("smsp__warp_issue_stalled_mio_throttle_per_warp_active.pct"),
                "dyt_math_pipe_throttle_pct": dyt_last["metrics"].get("smsp__warp_issue_stalled_math_pipe_throttle_per_warp_active.pct"),
                "s2_dram_bytes": s2_ref_m.get("dram__bytes.sum"),
                "dyt_dram_bytes": dyt_last["metrics"].get("dram__bytes.sum"),
            },
        },
        "s2_64k_K16_B1": {
            "csv_path": str(b1_dst),
            "io_floor_bytes": b1_floor,
            "regression": b1_reg,
            "launches": b1_launches,
        },
    }
    out_json = Path(args.out_json)
    atomic_write_json(out_json, payload, mode=0o644)

    if not args.no_dag:
        dag = DagLogger()
        dag.record(
            node_id="n019_g1_ncu_dyt_sfu",
            parent_ids=["n013_m3_ncu_verified", "n014_g1_single_stream_dyt"],
            stage="g1_ncu_dyt_sfu",
            metrics={
                "dram_bytes": dyt_last["metrics"].get("dram__bytes.sum"),
                "dram_over_io_floor": dyt_last.get("dram_over_io_floor_ratio"),
                "smem_ld_bank_conflicts": dyt_last["metrics"].get("l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum"),
                "smem_st_bank_conflicts": dyt_last["metrics"].get("l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum"),
                "mio_throttle_pct": dyt_last["metrics"].get("smsp__warp_issue_stalled_mio_throttle_per_warp_active.pct"),
                "math_pipe_throttle_pct": dyt_last["metrics"].get("smsp__warp_issue_stalled_math_pipe_throttle_per_warp_active.pct"),
                "l2_hit_rate_pct": dyt_last["metrics"].get("lts__t_sector_hit_rate.pct"),
                "regression_passed": dyt_reg["passed"],
            },
            ncu_profile_path=str(dyt_dst),
            nvml_ledger_path=str(out_json),
            note=(
                "Hardware NCU trace for fused RadialDyT (dyt, 64k, K=16, B=16384).\n"
                f"DRAM={dyt_last['metrics'].get('dram__bytes.sum')} B ({dyt_last.get('dram_over_io_floor_ratio')}x floor), "
                f"MIO={dyt_last['metrics'].get('smsp__warp_issue_stalled_mio_throttle_per_warp_active.pct')}%, "
                f"math_pipe={dyt_last['metrics'].get('smsp__warp_issue_stalled_math_pipe_throttle_per_warp_active.pct')}%.\n"
                f"Bank conflicts LD={dyt_last['metrics'].get('l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum')}, "
                f"ST={dyt_last['metrics'].get('l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum')}."
            ),
        )
        dag.record(
            node_id="n020_g1_ncu_b1",
            parent_ids=["n013_m3_ncu_verified", "n014_g1_single_stream_dyt"],
            stage="g1_ncu_b1",
            metrics={
                "dram_bytes": b1_last["metrics"].get("dram__bytes.sum"),
                "dram_over_io_floor": b1_last.get("dram_over_io_floor_ratio"),
                "smem_ld_bank_conflicts": b1_last["metrics"].get("l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum"),
                "smem_st_bank_conflicts": b1_last["metrics"].get("l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum"),
                "mio_throttle_pct": b1_last["metrics"].get("smsp__warp_issue_stalled_mio_throttle_per_warp_active.pct"),
                "l2_hit_rate_pct": b1_last["metrics"].get("lts__t_sector_hit_rate.pct"),
                "grid_size": b1_last["grid_size"],
                "block_size": b1_last["block_size"],
                "regression_passed": b1_reg["passed"],
            },
            ncu_profile_path=str(b1_dst),
            nvml_ledger_path=str(out_json),
            note=(
                "Hardware NCU trace for single-stream Discord B=1 (s2, 64k, K=16, B=1).\n"
                f"DRAM={b1_last['metrics'].get('dram__bytes.sum')} B ({b1_last.get('dram_over_io_floor_ratio')}x floor), "
                f"L2 hit={b1_last['metrics'].get('lts__t_sector_hit_rate.pct')}%, "
                f"MIO={b1_last['metrics'].get('smsp__warp_issue_stalled_mio_throttle_per_warp_active.pct')}%.\n"
                f"Grid={b1_last['grid_size']} Block={b1_last['block_size']}."
            ),
        )

    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
