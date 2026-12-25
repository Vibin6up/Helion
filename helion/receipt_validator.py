"""Strict release-mode receipt validators, split-leakage checks, and run manifests (P0 audit)."""

from __future__ import annotations

import hashlib
import json
import math
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import torch

from helion.qwen_sidecar import check_tier3_causal_follow_gate, check_tier3_collapse_gate


_TIER3_RATE_FIELDS = (
    "off",
    "on_matched",
    "on_mean",
    "on_shuffled",
    "on_shuffled_follows_swapped_target",
)


def _is_finite_number(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))


def validate_tier3_collapse_receipt(
    path: str | Path,
    expected_seeds: Sequence[int] = (42, 43, 44),
    expected_n_facts: int = 16,
) -> list[str]:
    """Validate a Tier 3 collapse-control receipt in strict release mode.

    Returns a list of error strings (empty list == valid).
    """
    errors: list[str] = []
    p = Path(path)
    if not p.exists():
        return [f"Missing receipt artifact: {p}"]
    try:
        doc = json.loads(p.read_text(encoding="utf-8"))
    except Exception as exc:
        return [f"Unreadable JSON receipt {p}: {exc}"]
    if not isinstance(doc, dict):
        return [f"Receipt root must be a JSON object: {p}"]

    exp_seed_list = [int(s) for s in expected_seeds]
    exp_seed_set = set(exp_seed_list)

    for arm_name in ("naive_collapse_control", "anti_collapse_counterfactual"):
        arm = doc.get(arm_name)
        if not isinstance(arm, dict):
            errors.append(f"Missing arm '{arm_name}'")
            continue
        rows = arm.get("per_seed")
        agg = arm.get("aggregate")
        if not isinstance(rows, list) or not rows:
            errors.append(f"{arm_name}: missing or empty per_seed list")
            continue
        if not isinstance(agg, dict):
            errors.append(f"{arm_name}: missing aggregate dict")
            continue

        seen_seeds: list[int] = []
        row_gates: list[bool] = []
        for idx, row in enumerate(rows):
            if not isinstance(row, dict):
                errors.append(f"{arm_name}.per_seed[{idx}]: not a dict")
                continue
            seed = row.get("seed")
            if not isinstance(seed, int) or isinstance(seed, bool):
                errors.append(f"{arm_name}.per_seed[{idx}]: invalid seed {seed!r}")
                continue
            seen_seeds.append(seed)

            n_facts = row.get("n_facts")
            if not isinstance(n_facts, int) or isinstance(n_facts, bool) or n_facts != expected_n_facts:
                errors.append(
                    f"{arm_name}.seed={seed}: corrupt denominator n_facts={n_facts!r} (expected {expected_n_facts})"
                )
                continue

            for fld in _TIER3_RATE_FIELDS:
                val = row.get(fld)
                if not _is_finite_number(val):
                    errors.append(f"{arm_name}.seed={seed}: non-finite/missing {fld}={val!r}")
                    continue
                fv = float(val)
                if not (0.0 <= fv <= 1.0):
                    errors.append(f"{arm_name}.seed={seed}: out-of-range {fld}={fv}")
                    continue
                if abs(fv * n_facts - round(fv * n_facts)) > 1e-3:
                    errors.append(
                        f"{arm_name}.seed={seed}: rate {fld}={fv} does not correspond to integer count / {n_facts}"
                    )

            drift = row.get("base_nll_drift")
            if not _is_finite_number(drift) or float(drift) < 0.0:
                errors.append(f"{arm_name}.seed={seed}: invalid base_nll_drift={drift!r}")

            geom = row.get("delta_geometry")
            if not isinstance(geom, dict):
                errors.append(f"{arm_name}.seed={seed}: missing delta_geometry")
            else:
                for gk, gv in geom.items():
                    if not _is_finite_number(gv):
                        errors.append(f"{arm_name}.seed={seed}: non-finite delta_geometry.{gk}={gv!r}")

            if all(k in row for k in _TIER3_RATE_FIELDS) and isinstance(geom, dict) and "mean_pairwise_cos" in geom:
                recomputed = check_tier3_collapse_gate(row)
                recorded = row.get("gate_passed")
                if not isinstance(recorded, bool) or recorded != recomputed:
                    errors.append(
                        f"{arm_name}.seed={seed}: gate_passed mismatch (recorded={recorded!r}, recomputed={recomputed})"
                    )
                row_gates.append(recomputed)

        if len(seen_seeds) != len(set(seen_seeds)):
            errors.append(f"{arm_name}: duplicate seed IDs found: {seen_seeds}")
        if set(seen_seeds) != exp_seed_set:
            errors.append(f"{arm_name}: seed IDs {sorted(seen_seeds)} != expected {sorted(exp_seed_set)}")

        # Aggregate numerical consistency
        if len(rows) == len(exp_seed_list) and all(isinstance(r, dict) for r in rows):
            for fld in _TIER3_RATE_FIELDS:
                agg_key = "on_off_mean" if fld == "off" else fld
                if all(_is_finite_number(r.get(fld)) for r in rows) and _is_finite_number(agg.get(agg_key)):
                    expected_mean = sum(float(r[fld]) for r in rows) / len(rows)
                    if abs(float(agg[agg_key]) - expected_mean) > 1e-3:
                        errors.append(
                            f"{arm_name}: aggregate.{agg_key}={agg[agg_key]} != mean(per_seed)={expected_mean:.4f}"
                        )
                else:
                    errors.append(f"{arm_name}: missing/non-finite aggregate.{agg_key}")

            if not _is_finite_number(agg.get("base_nll_drift")):
                errors.append(f"{arm_name}: missing/non-finite aggregate.base_nll_drift")

            agg_geom = agg.get("delta_geometry")
            if not isinstance(agg_geom, dict) or not _is_finite_number(agg_geom.get("mean_pairwise_cos")):
                errors.append(f"{arm_name}: missing/non-finite aggregate.delta_geometry.mean_pairwise_cos")
            elif len(row_gates) == len(rows):
                agg_recorded = agg.get("gate_passed")
                agg_recomputed = check_tier3_collapse_gate(agg)
                if not isinstance(agg_recorded, bool) or agg_recorded != agg_recomputed:
                    errors.append(
                        f"{arm_name}: aggregate.gate_passed mismatch (recorded={agg_recorded!r}, recomputed={agg_recomputed})"
                    )
                if agg_recorded is True and not all(row_gates):
                    errors.append(
                        f"{arm_name}: contradictory passing aggregate with failing seed(s): {row_gates}"
                    )

        # Arm-specific release assertions
        if arm_name == "naive_collapse_control":
            if agg.get("gate_passed") is not False:
                errors.append("naive_collapse_control negative control MUST fail gate_passed")
            if any(row_gates):
                errors.append(f"naive_collapse_control had passing seed(s): {row_gates}")
        elif arm_name == "anti_collapse_counterfactual":
            if not isinstance(agg.get("delta_geometry"), dict) or not check_tier3_causal_follow_gate(agg):
                errors.append("anti_collapse_counterfactual aggregate failed check_tier3_causal_follow_gate")
            for r in rows:
                if isinstance(r, dict) and isinstance(r.get("delta_geometry"), dict):
                    if not check_tier3_causal_follow_gate(r):
                        errors.append(
                            f"anti_collapse_counterfactual seed={r.get('seed')} failed check_tier3_causal_follow_gate"
                        )

    return errors


def assert_valid_tier3_collapse_receipt(
    path: str | Path,
    expected_seeds: Sequence[int] = (42, 43, 44),
    expected_n_facts: int = 16,
) -> None:
    """Raise ValueError listing all validation failures if a Tier 3 receipt is invalid."""
    errs = validate_tier3_collapse_receipt(path, expected_seeds=expected_seeds, expected_n_facts=expected_n_facts)
    if errs:
        raise ValueError("Tier 3 receipt validation failed:\n  - " + "\n  - ".join(errs))


def validate_p4_split_disjoint(
    train_pairs: Iterable[tuple[Any, ...]],
    eval_pairs: Iterable[tuple[Any, ...]],
    replay_pairs: Iterable[tuple[Any, ...]] | None = None,
) -> dict[str, Any]:
    """Check unique-pair overlap across train, optional replay, and eval splits."""
    tr_list = list(train_pairs)
    ev_list = list(eval_pairs)
    rp_list = list(replay_pairs) if replay_pairs is not None else []

    tr_set = set(tr_list)
    ev_set = set(ev_list)
    rp_set = set(rp_list)

    eval_row_overlap_train = sum(1 for item in ev_list if item in tr_set)
    eval_row_overlap_replay = sum(1 for item in ev_list if item in rp_set)
    uniq_ov_tr_ev = len(tr_set & ev_set)
    uniq_ov_rp_ev = len(rp_set & ev_set)
    uniq_unseen = len(ev_set - (tr_set | rp_set))

    return {
        "train_total": len(tr_list),
        "train_unique": len(tr_set),
        "replay_total": len(rp_list),
        "replay_unique": len(rp_set),
        "eval_total": len(ev_list),
        "eval_unique": len(ev_set),
        "eval_row_overlap_with_train": eval_row_overlap_train,
        "eval_row_overlap_with_replay": eval_row_overlap_replay,
        "unique_overlap_train_eval": uniq_ov_tr_ev,
        "unique_overlap_replay_eval": uniq_ov_rp_ev,
        "unique_unseen_eval": uniq_unseen,
        "disjoint": bool(uniq_ov_tr_ev == 0 and uniq_ov_rp_ev == 0),
    }


def assert_p4_split_disjoint(
    train_pairs: Iterable[tuple[Any, ...]],
    eval_pairs: Iterable[tuple[Any, ...]],
    replay_pairs: Iterable[tuple[Any, ...]] | None = None,
) -> dict[str, Any]:
    """Validate P4 split disjointness and raise ValueError if any unique-pair overlap exists."""
    report = validate_p4_split_disjoint(train_pairs, eval_pairs, replay_pairs=replay_pairs)
    if not report["disjoint"]:
        raise ValueError(
            "P4 split leakage detected: "
            f"unique_overlap_train_eval={report['unique_overlap_train_eval']}, "
            f"unique_overlap_replay_eval={report['unique_overlap_replay_eval']}, "
            f"eval_row_overlap_with_train={report['eval_row_overlap_with_train']}/{report['eval_total']}"
        )
    return report


def _sha256_file(path: Path) -> str | None:
    if not path.exists() or not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_info() -> dict[str, Any]:
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        commit = "unknown"
    try:
        status = subprocess.check_output(["git", "status", "--porcelain"], text=True, stderr=subprocess.DEVNULL).strip()
        dirty = bool(status)
    except Exception:
        dirty = None
    return {"git_commit": commit, "git_dirty": dirty}


def build_run_manifest(
    run_id: str,
    command: str,
    seeds: Sequence[int],
    input_paths: Sequence[str | Path] = (),
    out_paths: Sequence[str | Path] = (),
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a portable, content-addressed run manifest with no private paths or hostnames."""
    in_digests = {}
    for raw in input_paths:
        p = Path(raw)
        in_digests[p.as_posix()] = _sha256_file(p)
    out_digests = {}
    for raw in out_paths:
        p = Path(raw)
        out_digests[p.as_posix()] = _sha256_file(p)
    manifest: dict[str, Any] = {
        "run_id": run_id,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        **_git_info(),
        "command": command,
        "seeds": [int(s) for s in seeds],
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "input_sha256": in_digests,
        "output_sha256": out_digests,
    }
    if extra:
        manifest["extra"] = extra
    return manifest
