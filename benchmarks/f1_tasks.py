"""F1 Shootout: 3-seed comparison of s2, h3, and real (32k & 64k) across starter tasks.

Tasks:
  1. s5_composition     (5-class state tracking over S_5 group compositions)
  2. graph_reachability (6-class multi-hop directed shortest path distance)
  3. othello_6x6_value  (continuous depth-2 negamax value regression on 6x6 Othello)

All evaluations run through the PACKED FUSED CUDA KERNELS with NVML joule measurement.
"""

from __future__ import annotations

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
    eval_repeats: int = 50,
    eps_halt: float = 1e-4,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = HelionF1Module(variant=variant, tier=tier, dt=0.25).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    n_tr = x_tr.shape[0]
    t0 = time.perf_counter()
    for step in range(train_steps):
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
    torch.cuda.synchronize()
    train_wall_s = time.perf_counter() - t0

    packed = model.export_packed_weights(device="cuda")

    # Warmup fused kernel
    for _ in range(3):
        model.forward_fused(x_te, k_max=k_train, eps_halt=0.0, packed_weights=packed)
    torch.cuda.synchronize()

    # Fixed-K fused eval + NVML measurement
    with meter.measure() as meas_fixed:
        for _ in range(eval_repeats):
            y_out, steps_out, v_out = model.forward_fused(x_te, k_max=k_train, eps_halt=0.0, packed_weights=packed)

    # Adaptive-halting fused eval
    with meter.measure() as meas_halt:
        for _ in range(eval_repeats):
            y_halt, steps_halt, _ = model.forward_fused(x_te, k_max=k_train, eps_halt=eps_halt, packed_weights=packed)

    total_evals = x_te.shape[0] * eval_repeats
    eps_fixed = total_evals / meas_fixed.wall_seconds
    eps_halt_rate = total_evals / meas_halt.wall_seconds
    uj_fixed = (meas_fixed.gpu_joules * 1e6 / total_evals) if meas_fixed.gpu_joules is not None else None
    uj_halt = (meas_halt.gpu_joules * 1e6 / total_evals) if meas_halt.gpu_joules is not None else None

    if task in ("s5_composition", "graph_reachability"):
        n_cls = 5 if task == "s5_composition" else 6
        score = float((y_out[:, :n_cls].argmax(dim=-1) == y_te).float().mean().item())
        score_halt = float((y_halt[:, :n_cls].argmax(dim=-1) == y_te).float().mean().item())
        metric_name = "test_acc"
        ref_out = model.forward_ref(x_te, k_max=k_train, quantize_fp16=True)
        parity_err = float((ref_out[:, :n_cls] - y_out[:, :n_cls]).abs().max().item())
    else:
        mse = float(F.mse_loss(y_out[:, 0], y_te).item())
        mse_halt = float(F.mse_loss(y_halt[:, 0], y_te).item())
        sign_acc = float(((y_out[:, 0] >= 0) == (y_te >= 0)).float().mean().item())
        score = -mse  # higher is better for comparison
        score_halt = -mse_halt
        metric_name = "neg_mse"
        ref_out = model.forward_ref(x_te, k_max=k_train, quantize_fp16=True)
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
        "mean_steps_halt": float(steps_halt.float().mean().item()),
        "mean_v_final_fixed": float(v_out.mean().item()),
        "evals_per_sec_fixed": eps_fixed,
        "evals_per_sec_halt": eps_halt_rate,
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
            *make_s5_composition_dataset(16000, seed=101),
            *make_s5_composition_dataset(4096, seed=202),
            8,   # K_train
            600, # train_steps
            3e-3,
        ),
        "graph_reachability": (
            *make_graph_reachability_dataset(16000, seed=303),
            *make_graph_reachability_dataset(4096, seed=404),
            8,
            600,
            3e-3,
        ),
        "othello_6x6_value": (
            *make_othello_6x6_dataset(8000, seed=505, depth=2),
            *make_othello_6x6_dataset(2048, seed=606, depth=2),
            8,
            600,
            3e-3,
        ),
    }
    print(f"Datasets generated in {time.perf_counter() - t0:.2f}s")

    # Quick class balance / label stats
    data_stats = {
        "s5_composition": {
            "train_n": int(datasets["s5_composition"][0].shape[0]),
            "test_n": int(datasets["s5_composition"][2].shape[0]),
            "class_counts_test": torch.bincount(datasets["s5_composition"][3], minlength=5).tolist(),
        },
        "graph_reachability": {
            "train_n": int(datasets["graph_reachability"][0].shape[0]),
            "test_n": int(datasets["graph_reachability"][2].shape[0]),
            "class_counts_test": torch.bincount(datasets["graph_reachability"][3], minlength=6).tolist(),
        },
        "othello_6x6_value": {
            "train_n": int(datasets["othello_6x6_value"][0].shape[0]),
            "test_n": int(datasets["othello_6x6_value"][2].shape[0]),
            "target_mean_test": float(datasets["othello_6x6_value"][3].mean().item()),
            "target_std_test": float(datasets["othello_6x6_value"][3].std().item()),
        },
    }
    print("Dataset stats:", json.dumps(data_stats))

    all_runs: list[dict[str, Any]] = []
    aggregates: list[dict[str, Any]] = []

    try:
        for task, (x_tr, y_tr, x_te, y_te, k_train, train_steps, lr) in datasets.items():
            print(f"\n=== Task: {task} (K={k_train}, steps={train_steps}) ===")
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
                            eval_repeats=100,
                            eps_halt=1e-4,
                        )
                        runs.append(rec)
                        all_runs.append(rec)
                    agg: dict[str, Any] = {
                        "task": task,
                        "tier": tier,
                        "variant": variant,
                        "metric_name": runs[0]["metric_name"],
                        "score_fixed_mean": float(np.mean([r["score_fixed"] for r in runs])),
                        "score_fixed_std": float(np.std([r["score_fixed"] for r in runs])),
                        "score_halt_mean": float(np.mean([r["score_halt"] for r in runs])),
                        "mean_steps_halt": float(np.mean([r["mean_steps_halt"] for r in runs])),
                        "evals_per_sec_fixed_mean": float(np.mean([r["evals_per_sec_fixed"] for r in runs])),
                        "evals_per_sec_halt_mean": float(np.mean([r["evals_per_sec_halt"] for r in runs])),
                        "uj_per_eval_fixed_mean": float(np.mean([r["uj_per_eval_fixed"] for r in runs if r["uj_per_eval_fixed"] is not None])),
                        "train_wall_seconds_mean": float(np.mean([r["train_wall_seconds"] for r in runs])),
                        "packed_ref_max_err_max": float(np.max([r["packed_ref_max_err"] for r in runs])),
                    }
                    if task == "othello_6x6_value":
                        agg["test_mse_fixed_mean"] = float(np.mean([r["test_mse_fixed"] for r in runs]))
                        agg["test_sign_acc_fixed_mean"] = float(np.mean([r["test_sign_acc_fixed"] for r in runs]))
                        print(
                            f"  {tier:3s} {variant:4s} | MSE={agg['test_mse_fixed_mean']:.4f} "
                            f"sign_acc={agg['test_sign_acc_fixed_mean']*100:5.1f}% | "
                            f"halt_steps={agg['mean_steps_halt']:.2f} | "
                            f"{agg['evals_per_sec_fixed_mean']/1e6:5.2f}M evals/s | "
                            f"{agg['uj_per_eval_fixed_mean']:.4f} uJ/eval"
                        )
                    else:
                        print(
                            f"  {tier:3s} {variant:4s} | acc={agg['score_fixed_mean']*100:5.2f}% ± {agg['score_fixed_std']*100:4.2f}% "
                            f"(halt={agg['score_halt_mean']*100:5.2f}% @ {agg['mean_steps_halt']:.2f} steps) | "
                            f"{agg['evals_per_sec_fixed_mean']/1e6:5.2f}M evals/s | "
                            f"{agg['uj_per_eval_fixed_mean']:.4f} uJ/eval"
                        )
                    aggregates.append(agg)

        payload = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "seeds": seeds,
            "data_stats": data_stats,
            "aggregates": aggregates,
            "runs": all_runs,
        }
        out_path = Path("results/f1/f1_shootout.json")
        atomic_write_json(out_path, payload, mode=0o644)

        summary: dict[str, Any] = {}
        for agg in aggregates:
            key = f"{agg['task']}_{agg['tier']}_{agg['variant']}"
            summary[f"{key}_score"] = round(agg["score_fixed_mean"], 4)
            summary[f"{key}_evals_s"] = round(agg["evals_per_sec_fixed_mean"], 1)

        DagLogger().record(
            node_id="n002_f1_shootout",
            parent_ids=["n001_f1_residency"],
            stage="f1_shootout",
            metrics=summary,
            ncu_profile_path=None,
            nvml_ledger_path=str(out_path),
            note=(
                "3-seed F1 shootout (s2, h3, real) at equal 32k/64k SMEM byte budgets.\n"
                "Benchmarks: S_5 composition (5-cls), 8-node graph reachability (6-cls), 6x6 Othello negamax-2 value.\n"
                "All scores evaluated through packed fused CUDA kernels with NVML hardware joule telemetry.\n"
                "See results/f1/f1_shootout.json for full per-seed metrics and halting stats."
            ),
        )
        print(f"\nSaved {out_path} and appended DAG node n002_f1_shootout.")
    finally:
        meter.close()


if __name__ == "__main__":
    main()
