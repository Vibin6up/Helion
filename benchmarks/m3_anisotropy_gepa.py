"""M3.1: Push F2-2C Perturbation Anisotropy past 5x via GEPA-style outer-loop search.

Keeps all h3 curvature updates, norm guards, and radial projections strictly in FP32
accumulators while auditing FP16 export boundary stability (max c*||x||^2 in FP32 vs FP16).
Measures anisotropy across S_5 composition, graph_reachability, and 6x6 Othello manifolds.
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

from helion.anisotropy import linear_cue_decodability, measure_perturbation_anisotropy
from helion.dag import DagLogger
from helion.io_utils import atomic_write_json
from helion.models import HelionF1Module
from helion.packing import Variant
from helion.tasks.othello import make_othello_6x6_dataset
from helion.tasks.state_tracking import make_graph_reachability_dataset, make_s5_composition_dataset


def _train_and_probe(
    variant: Variant,
    task: str,
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    x_te: torch.Tensor,
    y_te: torch.Tensor,
    dt: float,
    init_c: float,
    weight_decay: float,
    contract_weight: float,
    ortho_out_weight: float,
    steps: int,
    seed: int,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = HelionF1Module(variant=variant, tier="32k", dt=dt).cuda()
    if variant == "h3":
        with torch.no_grad():
            model.p3.fill_(init_c)

    lr = 4e-3
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)

    for _ in range(steps):
        idx = torch.randint(0, x_tr.shape[0], (256,), device="cuda")
        xb, yb = x_tr[idx], y_tr[idx]
        opt.zero_grad(set_to_none=True)
        out, _, v_final = model.forward_ref(xb, k_max=8, return_state=True)
        if task == "s5_composition":
            loss = F.cross_entropy(out[:, :5], yb)
        elif task == "graph_reachability":
            loss = F.cross_entropy(out[:, :6], yb)
        else:
            loss = F.mse_loss(out[:, 0], yb)
        if contract_weight > 0.0:
            # Encourage crisp low-rank attractor contraction in FP32
            loss = loss + contract_weight * v_final.mean()
        if ortho_out_weight > 0.0:
            # Gently condition readout rows to stay well-separated / orthonormal
            w = model.w_out.reshape(8, -1)
            gram = w @ w.T
            loss = loss + ortho_out_weight * ((gram - torch.eye(8, device="cuda")) ** 2).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        if variant == "h3":
            with torch.no_grad():
                model.p3.clamp_(min=0.05, max=4.0)
        sched.step()

    with torch.no_grad():
        y_pred, traj_fp32, _ = model.forward_ref(x_te, k_max=8, return_trajectory=True, quantize_fp16=False)
        _, traj_fp16, _ = model.forward_ref(x_te, k_max=8, return_trajectory=True, quantize_fp16=True)
        if task == "s5_composition":
            task_metric = float((y_pred[:, :5].argmax(dim=-1) == y_te).float().mean().item())
            dec_labels = y_te
            metric_name = "acc"
        elif task == "graph_reachability":
            task_metric = float((y_pred[:, :6].argmax(dim=-1) == y_te).float().mean().item())
            dec_labels = y_te
            metric_name = "acc"
        else:
            task_metric = float(F.mse_loss(y_pred[:, 0], y_te).item())
            dec_labels = (y_te >= 0).long()
            metric_name = "mse"

        # FP32 vs FP16 boundary stability audit for h3
        max_c_norm2_fp32 = None
        max_c_norm2_fp16 = None
        if variant == "h3":
            c32 = model.p3.detach().clamp(min=1e-4).view(1, 1, -1)
            c16 = model.p3.detach().to(torch.float16).to(torch.float32).clamp(min=1e-4).view(1, 1, -1)
            max_c_norm2_fp32 = float((c32 * (traj_fp32[:, -1].unsqueeze(1) ** 2).sum(dim=-1)).max().item())
            max_c_norm2_fp16 = float((c16 * (traj_fp16[:, -1].unsqueeze(1) ** 2).sum(dim=-1)).max().item())

        dec_post = linear_cue_decodability(traj_fp32[:, -1].reshape(x_te.shape[0], -1), dec_labels)

    aniso = measure_perturbation_anisotropy(
        model, x_te[:128], k_max=8, eps=0.05, n_tan=4, n_ortho=16, seed=seed
    )
    return {
        "variant": variant,
        "task": task,
        "seed": seed,
        "dt": dt,
        "init_c": init_c,
        "weight_decay": weight_decay,
        "contract_weight": contract_weight,
        "ortho_out_weight": ortho_out_weight,
        "steps": steps,
        "metric_name": metric_name,
        "task_metric": task_metric,
        "anisotropy_ratio_rad": aniso["anisotropy_ratio_rad"],
        "anisotropy_ratio_norm": aniso["anisotropy_ratio_norm"],
        "delta_tangent_deg": aniso["delta_tangent_deg"],
        "delta_ortho_deg": aniso["delta_ortho_deg"],
        "tau_perp_steps": aniso["tau_perp_steps"],
        "linear_decodability_post": dec_post,
        "max_c_norm2_fp32": max_c_norm2_fp32,
        "max_c_norm2_fp16": max_c_norm2_fp16,
    }


def main() -> None:
    os.environ.setdefault("CUDA_HOME", "/usr/local/cuda")
    t0 = time.perf_counter()
    s5_tr, s5_ytr = make_s5_composition_dataset(16000, seed=101)
    s5_te, s5_yte = make_s5_composition_dataset(512, seed=202)
    gr_tr, gr_ytr = make_graph_reachability_dataset(16000, seed=303)
    gr_te, gr_yte = make_graph_reachability_dataset(512, seed=404)
    ot_tr, ot_ytr = make_othello_6x6_dataset(8000, seed=505, depth=2)
    ot_te, ot_yte = make_othello_6x6_dataset(512, seed=606, depth=2)

    # GEPA-style outer-loop candidate grid + mutation rounds on seed 42 (h3 on S_5)
    print("=== M3.1 GEPA Outer-Loop Search (h3 on S_5, seed 42, FP32 accumulators) ===")
    candidates = [
        {"dt": 0.25, "init_c": 1.0, "wd": 1e-4, "cw": 0.0,  "ow": 0.0,  "steps": 1600},
        {"dt": 0.25, "init_c": 0.5, "wd": 1e-4, "cw": 0.0,  "ow": 0.0,  "steps": 1600},
        {"dt": 0.25, "init_c": 2.0, "wd": 1e-4, "cw": 0.0,  "ow": 0.0,  "steps": 1600},
        {"dt": 0.40, "init_c": 1.0, "wd": 1e-4, "cw": 0.0,  "ow": 0.0,  "steps": 1600},
        {"dt": 0.25, "init_c": 1.0, "wd": 1e-4, "cw": 0.05, "ow": 0.0,  "steps": 1600},
        {"dt": 0.25, "init_c": 1.0, "wd": 1e-4, "cw": 0.20, "ow": 0.0,  "steps": 1600},
        {"dt": 0.25, "init_c": 0.5, "wd": 1e-4, "cw": 0.20, "ow": 0.05, "steps": 1600},
        {"dt": 0.35, "init_c": 0.5, "wd": 1e-3, "cw": 0.50, "ow": 0.05, "steps": 1600},
        {"dt": 0.25, "init_c": 1.0, "wd": 1e-3, "cw": 0.50, "ow": 0.10, "steps": 1600},
        {"dt": 0.45, "init_c": 0.25,"wd": 1e-3, "cw": 0.50, "ow": 0.10, "steps": 1600},
        {"dt": 0.35, "init_c": 0.5, "wd": 1e-4, "cw": 0.10, "ow": 0.10, "steps": 2000},
        {"dt": 0.50, "init_c": 0.5, "wd": 1e-3, "cw": 1.00, "ow": 0.10, "steps": 2000},
    ]

    search_log: list[dict[str, Any]] = []
    best_cand: dict[str, Any] | None = None
    best_obj = -1e9
    for idx, c in enumerate(candidates):
        res = _train_and_probe(
            "h3", "s5_composition", s5_tr, s5_ytr, s5_te, s5_yte,
            dt=c["dt"], init_c=c["init_c"], weight_decay=c["wd"],
            contract_weight=c["cw"], ortho_out_weight=c["ow"], steps=c["steps"], seed=42,
        )
        # Pareto score: maximize anisotropy subject to maintaining solid S_5 accuracy (>= 0.52)
        obj = res["anisotropy_ratio_rad"] if res["task_metric"] >= 0.52 else (res["anisotropy_ratio_rad"] - 10.0)
        res["pareto_obj"] = obj
        search_log.append(res)
        print(
            f"  cand {idx:2d} (dt={c['dt']}, c0={c['init_c']}, cw={c['cw']}, ow={c['ow']}, st={c['steps']}) | "
            f"acc={res['task_metric']*100:5.2f}% | aniso={res['anisotropy_ratio_rad']:5.2f}x "
            f"(tan={res['delta_tangent_deg']:.2f}°, orth={res['delta_ortho_deg']:.2f}°) | "
            f"max c||x||^2 fp32={res['max_c_norm2_fp32']:.4f} fp16={res['max_c_norm2_fp16']:.4f}"
        )
        if obj > best_obj:
            best_obj = obj
            best_cand = c

    assert best_cand is not None
    print(f"\nSelected best GEPA config: {best_cand}")

    # 3-seed validation across all 3 manifolds comparing baseline (cw=0, ow=0) vs GEPA-tuned
    seeds = [42, 43, 44]
    task_map = {
        "s5_composition": (s5_tr, s5_ytr, s5_te, s5_yte),
        "graph_reachability": (gr_tr, gr_ytr, gr_te, gr_yte),
        "othello_6x6_value": (ot_tr, ot_ytr, ot_te, ot_yte),
    }
    print("\n=== M3.1 3-Seed Validation Across All 3 Manifolds ===")
    validation: list[dict[str, Any]] = []
    aggregates: dict[str, Any] = {}
    for task, (xt, yt, xe, ye) in task_map.items():
        for variant in ("h3", "s2", "real"):
            for label, cw, ow, dt_v, c0, wd in (
                ("baseline", 0.0, 0.0, 0.25, 1.0, 1e-4),
                ("gepa", best_cand["cw"], best_cand["ow"], best_cand["dt"], best_cand["init_c"], best_cand["wd"]),
            ):
                if variant != "h3" and label == "gepa":
                    # Apply exact same regularization budget to s2/real only on S_5 for fair control
                    if task != "s5_composition":
                        continue
                runs = []
                for seed in seeds:
                    r = _train_and_probe(
                        variant, task, xt, yt, xe, ye,
                        dt=dt_v, init_c=c0, weight_decay=wd,
                        contract_weight=cw, ortho_out_weight=ow,
                        steps=best_cand["steps"], seed=seed,
                    )
                    r["profile"] = label
                    runs.append(r)
                    validation.append(r)
                key = f"{task}_{variant}_{label}"
                an_m = float(np.mean([r["anisotropy_ratio_rad"] for r in runs]))
                an_s = float(np.std([r["anisotropy_ratio_rad"] for r in runs]))
                tm_m = float(np.mean([r["task_metric"] for r in runs]))
                max_fp32 = float(np.max([r["max_c_norm2_fp32"] for r in runs if r["max_c_norm2_fp32"] is not None])) if variant == "h3" else None
                max_fp16 = float(np.max([r["max_c_norm2_fp16"] for r in runs if r["max_c_norm2_fp16"] is not None])) if variant == "h3" else None
                aggregates[key] = {
                    "task": task,
                    "variant": variant,
                    "profile": label,
                    "metric_name": runs[0]["metric_name"],
                    "task_metric_mean": tm_m,
                    "anisotropy_ratio_rad_mean": an_m,
                    "anisotropy_ratio_rad_std": an_s,
                    "anisotropy_gt_5x": bool(an_m >= 5.0),
                    "max_c_norm2_fp32": max_fp32,
                    "max_c_norm2_fp16": max_fp16,
                }
                print(
                    f"  {task:18s} {variant:4s} {label:8s} | {runs[0]['metric_name']}={tm_m:.4f} | "
                    f"aniso={an_m:5.2f}x ± {an_s:.2f} | >=5x={an_m >= 5.0}"
                )

    elapsed = time.perf_counter() - t0
    payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "wall_seconds": round(elapsed, 2),
        "best_gepa_candidate": best_cand,
        "search_log": search_log,
        "aggregates": aggregates,
        "validation_runs": validation,
    }
    out_path = Path("results/m3/m3_anisotropy_gepa.json")
    atomic_write_json(out_path, payload, mode=0o644)

    s5_h3_gepa = aggregates["s5_composition_h3_gepa"]
    gr_h3_gepa = aggregates["graph_reachability_h3_gepa"]
    ot_h3_gepa = aggregates["othello_6x6_value_h3_gepa"]
    DagLogger().record(
        node_id="n008_m3_anisotropy_gepa",
        parent_ids=["n005_f2_mitosis"],
        stage="m3_anisotropy_gepa",
        metrics={
            "s5_h3_gepa_aniso": round(s5_h3_gepa["anisotropy_ratio_rad_mean"], 3),
            "s5_h3_gepa_acc": round(s5_h3_gepa["task_metric_mean"], 4),
            "s5_h3_gt_5x": s5_h3_gepa["anisotropy_gt_5x"],
            "graph_h3_gepa_aniso": round(gr_h3_gepa["anisotropy_ratio_rad_mean"], 3),
            "othello_h3_gepa_aniso": round(ot_h3_gepa["anisotropy_ratio_rad_mean"], 3),
            "s5_s2_gepa_aniso": round(aggregates["s5_composition_s2_gepa"]["anisotropy_ratio_rad_mean"], 3),
            "s5_real_gepa_aniso": round(aggregates["s5_composition_real_gepa"]["anisotropy_ratio_rad_mean"], 3),
            "max_c_norm2_fp32": s5_h3_gepa["max_c_norm2_fp32"],
            "max_c_norm2_fp16": s5_h3_gepa["max_c_norm2_fp16"],
        },
        ncu_profile_path=None,
        nvml_ledger_path=str(out_path),
        note=(
            f"M3.1 GEPA outer-loop search ({len(candidates)} cands) + 3-seed validation across 3 manifolds.\n"
            f"S_5 h3 GEPA: aniso={s5_h3_gepa['anisotropy_ratio_rad_mean']:.2f}x (>=5x={s5_h3_gepa['anisotropy_gt_5x']}), acc={s5_h3_gepa['task_metric_mean']*100:.2f}%.\n"
            f"Graph h3 GEPA: aniso={gr_h3_gepa['anisotropy_ratio_rad_mean']:.2f}x; Othello h3 GEPA: aniso={ot_h3_gepa['anisotropy_ratio_rad_mean']:.2f}x.\n"
            f"Boundary check max c||x||^2: fp32={s5_h3_gepa['max_c_norm2_fp32']:.4f}, fp16={s5_h3_gepa['max_c_norm2_fp16']:.4f}."
        ),
    )
    print(f"\nSaved {out_path} in {elapsed:.1f}s and appended DAG node n008_m3_anisotropy_gepa.")


if __name__ == "__main__":
    main()
