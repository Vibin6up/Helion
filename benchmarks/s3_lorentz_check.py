"""Stage-3 Quick Check: Lorentz Hyperboloid H^3 vs Poincare h3 Anisotropy & Stability."""

from __future__ import annotations

import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from helion.anisotropy import measure_perturbation_anisotropy
from helion.dag import DagLogger
from helion.io_utils import atomic_write_json
from helion.lorentz_core import LorentzH3Core
from helion.models import HelionF1Module
from helion.tasks.state_tracking import make_graph_reachability_dataset, make_s5_composition_dataset


def _run_one(kind: str, task: str, x_tr, y_tr, x_te, y_te, cw: float, seed: int, steps: int = 1600) -> dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if kind == "lorentz":
        m: Any = LorentzH3Core(n_spinors=32, d_in=64, d_out=8, dt=0.25, init_c=1.0).cuda()
    else:
        m = HelionF1Module(variant="h3", tier="32k", dt=0.25).cuda()
    opt = torch.optim.AdamW(m.parameters(), lr=4e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=2e-4)
    n_cls = 5 if task == "s5_composition" else 6

    t0 = time.perf_counter()
    for _ in range(steps):
        idx = torch.randint(0, x_tr.shape[0], (256,), device="cuda")
        opt.zero_grad(set_to_none=True)
        out, _, v_final = m.forward_ref(x_tr[idx], k_max=8, return_state=True)
        loss = F.cross_entropy(out[:, :n_cls], y_tr[idx])
        if cw > 0.0:
            loss = loss + cw * v_final.mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 2.0)
        opt.step()
        if kind == "poincare":
            with torch.no_grad():
                m.p3.clamp_(min=0.05, max=4.0)
        else:
            with torch.no_grad():
                m.curv_c.clamp_(min=0.05, max=4.0)
        sched.step()
    torch.cuda.synchronize()
    wall_s = time.perf_counter() - t0

    with torch.no_grad():
        pred, state_end, _ = m.forward_ref(x_te, k_max=8, return_state=True)
        acc = float((pred[:, :n_cls].argmax(dim=-1) == y_te).float().mean().item())
        inv_err = m.max_invariant_error(state_end) if kind == "lorentz" else None

    # Compatible wrapper for measure_perturbation_anisotropy (expects m.spec.n_spinors, d_state, d_out)
    if kind == "lorentz":
        class _Spec:
            n_spinors = 32
            d_state = 96
            d_out = 8
        m.spec = _Spec()
    aniso = measure_perturbation_anisotropy(m, x_te[:128], k_max=8, eps=0.05, n_tan=4, n_ortho=16, seed=seed)
    return {
        "kind": kind,
        "task": task,
        "cw": cw,
        "seed": seed,
        "acc": acc,
        "anisotropy_ratio_rad": aniso["anisotropy_ratio_rad"],
        "delta_tangent_deg": aniso["delta_tangent_deg"],
        "delta_ortho_deg": aniso["delta_ortho_deg"],
        "tau_perp_steps": aniso["tau_perp_steps"],
        "max_lorentz_inv_err": inv_err,
        "train_wall_s": round(wall_s, 2),
    }


def main() -> None:
    os.environ.setdefault("CUDA_HOME", "/usr/local/cuda")
    seeds = [42, 43, 44]
    s5_tr, s5_ytr = make_s5_composition_dataset(16000, seed=101)
    s5_te, s5_yte = make_s5_composition_dataset(512, seed=202)
    gr_tr, gr_ytr = make_graph_reachability_dataset(16000, seed=303)
    gr_te, gr_yte = make_graph_reachability_dataset(512, seed=404)

    summary: dict[str, Any] = {}
    all_runs: list[dict[str, Any]] = []
    print("=== Stage-3 Check: Lorentz Hyperboloid H^3 vs Poincare h3 ===")
    for task, (xt, yt, xe, ye) in (("graph_reachability", (gr_tr, gr_ytr, gr_te, gr_yte)), ("s5_composition", (s5_tr, s5_ytr, s5_te, s5_yte))):
        for kind in ("poincare", "lorentz"):
            for cw in (0.0, 0.05):
                runs = [_run_one(kind, task, xt, yt, xe, ye, cw=cw, seed=s) for s in seeds]
                all_runs.extend(runs)
                key = f"{task}_{kind}_cw{cw}"
                an_m = float(np.mean([r["anisotropy_ratio_rad"] for r in runs]))
                ac_m = float(np.mean([r["acc"] for r in runs]))
                wl_m = float(np.mean([r["train_wall_s"] for r in runs]))
                inv_m = float(np.max([r["max_lorentz_inv_err"] for r in runs])) if kind == "lorentz" else None
                summary[key] = {
                    "acc_mean": round(ac_m, 4),
                    "anisotropy_ratio_rad_mean": round(an_m, 3),
                    "anisotropy_gt_5x": bool(an_m >= 5.0),
                    "train_wall_s_mean": round(wl_m, 2),
                    "max_lorentz_inv_err": inv_m,
                }
                inv_s = f" | inv_err={inv_m:.2e}" if inv_m is not None else ""
                print(f"  {task:18s} {kind:8s} cw={cw:.2f} | acc={ac_m*100:5.2f}% | aniso={an_m:5.2f}x (>=5x={an_m>=5.0}) | {wl_m:.1f}s{inv_s}")

    payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "seeds": seeds,
        "summary": summary,
        "runs": all_runs,
    }
    out_path = Path("results/s3/s3_lorentz_check.json")
    atomic_write_json(out_path, payload, mode=0o644)

    DagLogger().record(
        node_id="n017_s3_lorentz",
        parent_ids=["n008_m3_anisotropy_gepa"],
        stage="s3_lorentz_check",
        metrics={
            "graph_poincare_cw005_aniso": summary["graph_reachability_poincare_cw0.05"]["anisotropy_ratio_rad_mean"],
            "graph_lorentz_cw005_aniso": summary["graph_reachability_lorentz_cw0.05"]["anisotropy_ratio_rad_mean"],
            "graph_lorentz_cw005_acc": summary["graph_reachability_lorentz_cw0.05"]["acc_mean"],
            "s5_poincare_cw005_aniso": summary["s5_composition_poincare_cw0.05"]["anisotropy_ratio_rad_mean"],
            "s5_lorentz_cw005_aniso": summary["s5_composition_lorentz_cw0.05"]["anisotropy_ratio_rad_mean"],
            "s5_lorentz_cw005_acc": summary["s5_composition_lorentz_cw0.05"]["acc_mean"],
            "lorentz_max_inv_err": summary["graph_reachability_lorentz_cw0.05"]["max_lorentz_inv_err"],
        },
        ncu_profile_path=None,
        nvml_ledger_path=str(out_path),
        note=(
            "Stage-3 Lorentz hyperboloid H^3 vs Poincare h3 (3 seeds, zero boundary clipping).\n"
            f"Graph cw=0.05: Poincare {summary['graph_reachability_poincare_cw0.05']['anisotropy_ratio_rad_mean']:.2f}x vs Lorentz {summary['graph_reachability_lorentz_cw0.05']['anisotropy_ratio_rad_mean']:.2f}x ({summary['graph_reachability_lorentz_cw0.05']['acc_mean']*100:.2f}% acc).\n"
            f"S_5 cw=0.05: Poincare {summary['s5_composition_poincare_cw0.05']['anisotropy_ratio_rad_mean']:.2f}x vs Lorentz {summary['s5_composition_lorentz_cw0.05']['anisotropy_ratio_rad_mean']:.2f}x ({summary['s5_composition_lorentz_cw0.05']['acc_mean']*100:.2f}% acc)."
        ),
    )
    print(f"\nSaved {out_path} and appended DAG node n017_s3_lorentz.")


if __name__ == "__main__":
    main()
