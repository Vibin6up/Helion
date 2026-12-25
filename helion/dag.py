"""RecurSearch detachable-DAG experiment logger (experiments/dag.jsonl)."""

from __future__ import annotations

import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from helion.io_utils import append_jsonl


def _current_git_commit() -> str | None:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short=12", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        return out or None
    except Exception:
        return None


class DagLogger:
    """Append-only immutable experiment node recorder."""

    def __init__(self, path: str | Path = "experiments/dag.jsonl") -> None:
        self.path = Path(path)

    def record(
        self,
        node_id: str,
        parent_ids: list[str],
        stage: str,
        metrics: dict[str, Any],
        note: str,
        ncu_profile_path: str | None = None,
        nvml_ledger_path: str | None = None,
        git_commit: str | None = None,
    ) -> dict[str, Any]:
        lines = [ln.strip() for ln in note.strip().splitlines() if ln.strip()]
        if len(lines) > 5:
            lines = lines[:5]
        node = {
            "node_id": node_id,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "parent_ids": list(parent_ids),
            "git_commit": git_commit if git_commit is not None else _current_git_commit(),
            "stage": stage,
            "metrics": metrics,
            "ncu_profile_path": ncu_profile_path,
            "nvml_ledger_path": nvml_ledger_path,
            "note": "\n".join(lines),
        }
        append_jsonl(self.path, node)
        return node
