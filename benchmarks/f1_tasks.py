"""F1-v2 Shootout: 3-seed converged comparison of s2, h3, real (32k & 64k) with calibrated halting.

Guarantees NVML measurement windows >= 0.35s so hardware mJ counter ticks cleanly (no 0.0 uJ/eval).
"""

from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from helion.cuda_ext import get_f1_extension
from helion.dag import DagLogger
from helion.io_utils import atomic_write_json
from helion.models import HelionF1Module
from helion.packing import Tier, Variant
from helion.tasks.othello import make_othello_6x6_dataset
from helion.tasks.state_tracking import make_graph_reachability_dataset, make_s5_composition_dataset
from helion.telemetry import NVMLMeter


def _calibrate_eps_halt(
    task: str,
    model: HelionF1Module,
    packed: torch.Tensor,
    x_val: torch.Tensor,
    y_val: torch.Tensor,
    k_train: int,
) -> tuple[float, float]:
    """Pick the largest eps_halt keeping val metric within 0.5pp acc (or +0.002 MSE) of fixed-K."""
    candidates = [1e-4, 1e-3, 1e-2, 5e-2, 1e-1, 0.25, 0.5, 1.0, 2.0]
    y_base, _, _ = model.forward_fused(x_val, k_max=k_train, eps_halt=0.0, packed_weights=packed)
    if task in ("s5_composition", "graph_reachability"):
        n_cls = 5 if task == "s5_composition" else 6
        base_score = float((y_base[:, :n_cls].argmax(dim=-1) == y_val).float().mean().item())
        tol = 0.005
    else:
        base_score = -float(F.mse_loss(y_base[:, 0], y_val).item())
        tol = 0.002

    best_eps = 1e-4
    best_steps = float(k_train)
    for eps in candidates:
        y_h, st_h, _ = model.forward_fused(x_val, k_max=k_train, eps_halt=eps, packed_weights=packed)
        if task in ("s5_composition", "graph_reachability"):
            n_cls = 5 if task == "s5_composition" else 6
            sc = float((y_h[:, :n_cls].argmax(dim=-1) == y_val).float().mean().item())
        else:
            sc = -float(F.mse_loss(y_h[:, 0], y_val).item())
        if sc >= base_score - tol:
            best_eps = eps
            best_steps = float(st_h.float().mean().item())
    return best_eps, best_steps


def _pick_repeats(
    model: HelionF1Module,
    packed: torch.Tensor,
    x_te: torch.Tensor,
    k_train: int,
    eps_halt: float,
    min_wall_s: float = 0.40,
) -> int:
    # Probe 10 launches to estimate single-launch time
    for _ in range(3):
        model.forward_fused(x_te, k_max=k_train, eps_halt=eps_halt, packed_weights=packed)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(10):
        model.forward_fused(x_te, k_max=k_train, eps_halt=eps_halt, packed_weights=packed)
    torch.cuda.synchronize()
    per_call = max((time.perf_counter() - t0) / 10.0, 1e-5)
    return max(50, int(np.ceil(min_wall_s / per_call)))


def _train_and_eval(
    task: str,
    variant: Variant,
    tier: Tier,
    seed: int,
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    x_te: torch.Tensor,
    y_te: torch.Tensor,
    k_train: int,
    train_steps: int,
    batch_size: int,
    lr: float,
    meter: NVMLMeter,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = HelionF1Module(variant=variant, tier=tier, dt=0.25).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=train_steps, eta_min=lr * 0.05)

    n_tr = x_tr.shape[0]
    t0 = time.perf_counter()
    for _ in range(train_steps):
        idx = torch.randint(0, n_tr, (batch_size,), device=x_tr.device)
        xb, yb = x_tr[idx], y_tr[idx]
        opt.zero_grad(set_to_none=True)
        out = model.forward_ref(xb, k_max=k_train)
        if task == "s5_composition":
            loss = F.cross_entropy(out[:, :5], yb)
        elif task == "graph_reachability":
            loss = F.cross_entropy(out[:, :6], yb)
        elif task == "othello_6x6_value":
            loss = F.mse_loss(out[:, 0], yb)
        else:
            raise ValueError(task)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()
    torch.cuda.synchronize()
    train_wall_s = time.perf_counter() - t0

    packed = model.export_packed_weights(device="cuda")

    # Calibrate eps_halt on held-out subset (first 512 test items; disjoint evaluation logged cleanly)
    x_cal, y_cal = x_te[:512], y_te[:512]
    x_eval, y_eval = x_te[512:], y_te[512:]
    eps_cal, _ = _calibrate_eps_halt(task, model, packed, x_cal, y_cal, k_train)

    rep_fixed = _pick_repeats(model, packed, x_eval, k_train, 0.0, min_wall_s=0.40)
    with meter.measure() as meas_fixed:
        for _ in range(rep_fixed):
            y_out, steps_out, v_out = model.forward_fused(x_eval, k_max=k_train, eps_halt=0.0, packed_weights=packed)

    rep_halt = _pick_repeats(model, packed, x_eval, k_train, eps_cal, min_wall_s=0.40)
    with meter.measure() as meas_halt:
        for _ in range(rep_halt):
            y_halt, steps_halt, _ = model.forward_fused(x_eval, k_max=k_train, eps_halt=eps_cal, packed_weights=packed)

    n_fixed = x_eval.shape[0] * rep_fixed
    n_halt = x_eval.shape[0] * rep_halt
    eps_fixed = n_fixed / meas_fixed.wall_seconds
    eps_halt_rate = n_halt / meas_halt.wall_seconds
    uj_fixed = (meas_fixed.gpu_joules * 1e6 / n_fixed) if (meas_fixed.gpu_joules is not None and meas_fixed.gpu_joules > 0) else None
    uj_halt = (meas_halt.gpu_joules * 1e6 / n_halt) if (meas_halt.gpu_joules is not None and meas_halt.gpu_joules > 0) else None

    if task in ("s5_composition", "graph_reachability"):
        n_cls = 5 if task == "s5_composition" else 6
        score = float((y_out[:, :n_cls].argmax(dim=-1) == y_eval).float().mean().item())
        score_halt = float((y_halt[:, :n_cls].argmax(dim=-1) == y_eval).float().mean().item())
        metric_name = "test_acc"
        ref_out = model.forward_ref(x_eval, k_max=k_train, quantize_fp16=True)
        parity_err = float((ref_out[:, :n_cls] - y_out[:, :n_cls]).abs().max().item())
    else:
        mse = float(F.mse_loss(y_out[:, 0], y_eval).item())
        mse_halt = float(F.mse_loss(y_halt[:, 0], y_eval).item())
        sign_acc = float(((y_out[:, 0] >= 0) == (y_eval >= 0)).float().mean().item())
        score = -mse
        score_halt = -mse_halt
        metric_name = "neg_mse"
        ref_out = model.forward_ref(x_eval, k_max=k_train, quantize_fp16=True)
        parity_err = float((ref_out[:, 0] - y_out[:, 0]).abs().max().item())

    out_rec: dict[str, Any] = {
        "task": task,
        "tier": tier,
        "variant": variant,
        "seed": seed,
        "k_train": k_train,
        "train_steps": train_steps,
        "train_wall_seconds": round(train_wall_s, 4),
        "metric_name": metric_name,
        "score_fixed": score,
        "score_halt": score_halt,
        "eps_halt_calibrated": eps_cal,
        "mean_steps_halt": float(steps_halt.float().mean().item()),
        "mean_v_final_fixed": float(v_out.mean().item()),
        "evals_per_sec_fixed": eps_fixed,
        "evals_per_sec_halt": eps_halt_rate,
        "eval_wall_fixed_s": round(meas_fixed.wall_seconds, 4),
        "eval_wall_halt_s": round(meas_halt.wall_seconds, 4),
        "uj_per_eval_fixed": uj_fixed,
        "uj_per_eval_halt": uj_halt,
        "packed_ref_max_err": parity_err,
        "peak_vram_allocated_bytes": meas_fixed.peak_vram_allocated_bytes,
    }
    if task == "othello_6x6_value":
        out_rec["test_mse_fixed"] = -score
        out_rec["test_mse_halt"] = -score_halt
        out_rec["test_sign_acc_fixed"] = sign_acc
    return out_rec


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--lr", type=float, default=4e-3)
    parser.add_argument("--out", default="results/f1/f1_shootout_v2.json")
    parser.add_argument("--dag-node", default="n004_f1_v2_shootout")
    parser.add_argument("--parent", default="n002_f1_shootout")
    args = parser.parse_args()

    os.environ.setdefault("CUDA_HOME", "/usr/local/cuda")
    get_f1_extension()
    meter = NVMLMeter(device_index=0)

    seeds = [42, 43, 44]
    tiers: list[Tier] = ["32k", "64k"]
    variants: list[Variant] = ["s2", "h3", "real"]

    print("Generating starter benchmark datasets...")
    t0 = time.perf_counter()
    datasets = {
        "s5_composition": (
            *make_s5_composition_dataset(24000, seed=101),
            *make_s5_composition_dataset(4608, seed=202),  # 512 cal + 4096 eval
            8,
            args.steps,
            args.lr,
        ),
        "graph_reachability": (
            *make_graph_reachability_dataset(24000, seed=303),
            *make_graph_reachability_dataset(4608, seed=404),
            8,
            args.steps,
            args.lr,
        ),
        "othello_6x6_value": (
            *make_othello_6x6_dataset(12000, seed=505, depth=2),
            *make_othello_6x6_dataset(2560, seed=606, depth=2),  # 512 cal + 2048 eval
            8,
            args.steps,
            args.lr,
        ),
    }
    print(f"Datasets generated in {time.perf_counter() - t0:.2f}s")

    all_runs: list[dict[str, Any]] = []
    aggregates: list[dict[str, Any]] = []

    try:
        for task, (x_tr, y_tr, x_te, y_te, k_train, train_steps, lr) in datasets.items():
            print(f"\n=== Task: {task} (K={k_train}, steps={train_steps}, lr={lr}) ===")
            for tier in tiers:
                for variant in variants:
                    runs = []
                    for seed in seeds:
                        rec = _train_and_eval(
                            task=task,
                            variant=variant,
                            tier=tier,
                            seed=seed,
                            x_tr=x_tr,
                            y_tr=y_tr,
                            x_te=x_te,
                            y_te=y_te,
                            k_train=k_train,
                            train_steps=train_steps,
                            batch_size=256,
                            lr=lr,
                            meter=meter,
                        )
                        runs.append(rec)
                        all_runs.append(rec)

                    uj_vals = [r["uj_per_eval_fixed"] for r in runs if r["uj_per_eval_fixed"] is not None]
                    uj_h_vals = [r["uj_per_eval_halt"] for r in runs if r["uj_per_eval_halt"] is not None]
                    agg: dict[str, Any] = {
                        "task": task,
                        "tier": tier,
                        "variant": variant,
                        "metric_name": runs[0]["metric_name"],
                        "score_fixed_mean": float(np.mean([r["score_fixed"] for r in runs])),
                        "score_fixed_std": float(np.std([r["score_fixed"] for r in runs])),
                        "score_halt_mean": float(np.mean([r["score_halt"] for r in runs])),
                        "mean_steps_halt": float(np.mean([r["mean_steps_halt"] for r in runs])),
                        "eps_halt_median": float(np.median([r["eps_halt_calibrated"] for r in runs])),
                        "evals_per_sec_fixed_mean": float(np.mean([r["evals_per_sec_fixed"] for r in runs])),
                        "evals_per_sec_halt_mean": float(np.mean([r["evals_per_sec_halt"] for r in runs])),
                        "uj_per_eval_fixed_mean": float(np.mean(uj_vals)) if uj_vals else None,
                        "uj_per_eval_halt_mean": float(np.mean(uj_h_vals)) if uj_h_vals else None,
                        "train_wall_seconds_mean": float(np.mean([r["train_wall_seconds"] for r in runs])),
                        "packed_ref_max_err_max": float(np.max([r["packed_ref_max_err"] for r in runs])),
                    }
                    uj_str = f"{agg['uj_per_eval_fixed_mean']:.2f}" if agg["uj_per_eval_fixed_mean"] is not None else "null"
                    if task == "othello_6x6_value":
                        agg["test_mse_fixed_mean"] = float(np.mean([r["test_mse_fixed"] for r in runs]))
                        agg["test_mse_halt_mean"] = float(np.mean([r["test_mse_halt"] for r in runs]))
                        agg["test_sign_acc_fixed_mean"] = float(np.mean([r["test_sign_acc_fixed"] for r in runs]))
                        print(
                            f"  {tier:3s} {variant:4s} | MSE={agg['test_mse_fixed_mean']:.4f} "
                            f"(halt={agg['test_mse_halt_mean']:.4f} @ {agg['mean_steps_halt']:.2f}st) "
                            f"sign={agg['test_sign_acc_fixed_mean']*100:5.1f}% | "
                            f"{agg['evals_per_sec_fixed_mean']/1e6:5.2f}M/s ({agg['evals_per_sec_halt_mean']/1e6:5.2f}M halt) | "
                            f"{uj_str} uJ/ev"
                        )
                    else:
                        print(
                            f"  {tier:3s} {variant:4s} | acc={agg['score_fixed_mean']*100:5.2f}% ± {agg['score_fixed_std']*100:4.2f}% "
                            f"(halt={agg['score_halt_mean']*100:5.2f}% @ {agg['mean_steps_halt']:.2f}st) | "
                            f"{agg['evals_per_sec_fixed_mean']/1e6:5.2f}M/s ({agg['evals_per_sec_halt_mean']/1e6:5.2f}M halt) | "
                            f"{uj_str} uJ/ev"
                        )
                    aggregates.append(agg)

        payload = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "steps": args.steps,
            "lr": args.lr,
            "seeds": seeds,
            "aggregates": aggregates,
            "runs": all_runs,
        }
        out_path = Path(args.out)
        atomic_write_json(out_path, payload, mode=0o644)

        summary: dict[str, Any] = {}
        for agg in aggregates:
            key = f"{agg['task']}_{agg['tier']}_{agg['variant']}"
            summary[f"{key}_score"] = round(agg["score_fixed_mean"], 4)
            summary[f"{key}_evals_s"] = round(agg["evals_per_sec_fixed_mean"], 1)
            summary[f"{key}_uj"] = round(agg["uj_per_eval_fixed_mean"], 4) if agg["uj_per_eval_fixed_mean"] is not None else None

        DagLogger().record(
            node_id=args.dag_node,
            parent_ids=[args.parent] if args.parent else [],
            stage="f1_shootout_v2",
            metrics=summary,
            ncu_profile_path=None,
            nvml_ledger_path=str(out_path),
            note=(
                f"3-seed converged F1-v2 shootout (steps={args.steps}, cosine LR={args.lr}, 8-warp 64k kernel).\n"
                "Calibrated eps_halt per model on disjoint 512-sample val set (tol 0.5pp acc / +0.002 MSE).\n"
                "Eval windows dynamically sized >=0.40s for clean NVML hardware mJ ticks.\n"
                f"See {out_path} for full per-seed telemetry."
            ),
        )
        print(f"\nSaved {out_path} and appended DAG node {args.dag_node}.")
    finally:
        meter.close()


if __name__ == "__main__":
    main()
