"""Parse Nsight Compute (ncu --csv) outputs and ingest into experiments/dag.jsonl."""

from __future__ import annotations

import argparse
import csv
import io
import re
from pathlib import Path
from typing import Any

from helion.dag import DagLogger

REQUIRED_NCU_METRICS = (
    "lts__t_bytes.sum",
    "dram__bytes.sum",
    "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum",
    "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum",
    "smsp__warp_issue_stalled_mio_throttle_per_warp_active.pct",
    "smsp__warp_issue_stalled_math_pipe_throttle_per_warp_active.pct",
    "lts__t_sector_hit_rate.pct",
)


def parse_ncu_csv(csv_text: str, kernel_substr: str = "helion_") -> dict[str, Any]:
    """Extract SM_86 residency, bank-conflict, and MIO-throttle metrics from ncu --csv."""
    lines = [ln for ln in csv_text.splitlines() if ln.strip() and not ln.startswith("==")]
    if not lines:
        return {"status": "empty", "kernels": {}}

    reader = csv.DictReader(io.StringIO("\n".join(lines)))
    if not reader.fieldnames or "Metric Name" not in reader.fieldnames:
        return {"status": "unrecognized_header", "kernels": {}}

    parsed: dict[str, dict[str, Any]] = {}
    for row in reader:
        kname = (row.get("Kernel Name") or "").strip()
        if kernel_substr and kernel_substr not in kname:
            continue
        mname = (row.get("Metric Name") or "").strip()
        mval_raw = (row.get("Metric Value") or "").replace(",", "").strip()
        munit = (row.get("Metric Unit") or "").strip()
        try:
            mval: float | None = float(mval_raw)
        except ValueError:
            mval = None
        entry = parsed.setdefault(kname, {})
        entry[mname] = {"value": mval, "unit": munit}

    return {"status": "ok" if parsed else "no_matching_kernels", "kernels": parsed}


def check_ncu_regression(
    csv_path: str | Path,
    io_floor_bytes: float,
    max_dram_ratio: float = 1.05,
    max_bank_conflicts: float = 0.0,
    max_mio_throttle_pct: float = 25.0,
    kernel_substr: str = "helion_",
) -> dict[str, Any]:
    """Automated regression gate asserting 0 SMEM bank conflicts and DRAM <= 1.05x I/O floor."""
    raw = Path(csv_path).read_text(encoding="utf-8")
    lines = [ln for ln in raw.splitlines() if ln.strip() and not ln.startswith("==")]
    if not lines:
        return {"passed": False, "reason": "empty_csv", "checks": []}
    reader = csv.DictReader(io.StringIO("\n".join(lines)))
    if not reader.fieldnames or "Metric Name" not in reader.fieldnames:
        return {"passed": False, "reason": "unrecognized_header", "checks": []}

    launches: dict[str, dict[str, float]] = {}
    for row in reader:
        kname = (row.get("Kernel Name") or "").strip()
        if kernel_substr and kernel_substr not in kname:
            continue
        lid = (row.get("ID") or "").strip()
        mname = (row.get("Metric Name") or "").strip()
        mval_raw = (row.get("Metric Value") or "").replace(",", "").strip()
        try:
            mval = float(mval_raw)
        except ValueError:
            continue
        launches.setdefault(lid, {})[mname] = mval

    if not launches:
        return {"passed": False, "reason": "no_matching_kernels", "checks": []}

    checks: list[dict[str, Any]] = []
    all_ok = True
    for lid, m in launches.items():
        ld_bc = m.get("l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum", -1.0)
        st_bc = m.get("l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum", -1.0)
        dram = m.get("dram__bytes.sum", float("inf"))
        mio = m.get("smsp__warp_issue_stalled_mio_throttle_per_warp_active.pct", float("inf"))
        ratio = dram / max(io_floor_bytes, 1.0)
        ok = (
            0.0 <= ld_bc <= max_bank_conflicts
            and 0.0 <= st_bc <= max_bank_conflicts
            and ratio <= max_dram_ratio
            and mio < max_mio_throttle_pct
        )
        if not ok:
            all_ok = False
        checks.append({
            "launch_id": lid,
            "ld_bank_conflicts": ld_bc,
            "st_bank_conflicts": st_bc,
            "dram_bytes": dram,
            "dram_over_io_floor": round(ratio, 6),
            "mio_throttle_pct": mio,
            "passed": ok,
        })
    return {"passed": all_ok, "reason": "ok" if all_ok else "threshold_exceeded", "checks": checks}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("csv_path", help="Path to saved ncu --csv output")
    parser.add_argument("--node-id", default="n_ncu_verified")
    parser.add_argument("--parent", default="n007_m3_ncu_audit")
    args = parser.parse_args()

    raw = Path(args.csv_path).read_text(encoding="utf-8")
    parsed = parse_ncu_csv(raw)
    flat_metrics: dict[str, Any] = {"ncu_parse_status": parsed["status"]}
    for kname, mdict in parsed["kernels"].items():
        m = re.search(r"(helion_[a-zA-Z0-9_]+)", kname)
        short = m.group(1) if m else kname.split("(")[0][-32:]
        for req in REQUIRED_NCU_METRICS:
            flat_metrics[f"{short}:{req}"] = mdict.get(req, {}).get("value")

    DagLogger().record(
        node_id=args.node_id,
        parent_ids=[args.parent],
        stage="m3_ncu_ingest",
        metrics=flat_metrics,
        ncu_profile_path=args.csv_path,
        nvml_ledger_path=None,
        note=(
            f"Ingested Nsight Compute CSV ({args.csv_path}), status={parsed['status']}.\n"
            f"Parsed {len(parsed['kernels'])} matching kernel record(s).\n"
            "Logs DRAM/L2 bytes, SMEM bank conflicts, MIO throttle, and L2 hit rate."
        ),
    )
    print(f"Ingested {args.csv_path} -> {args.node_id} (status={parsed['status']})")


if __name__ == "__main__":
    main()
