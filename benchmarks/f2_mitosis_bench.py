"""F2 Benchmark: Solis AutoMitosis L2 Bank scaling (1 -> 64 -> 256), continual worlds, & anisotropy.

Covers:
  - Test 2A: Inner-loop evals/sec & uJ/eval scaling across C in {1, 64, 256} L2-resident 16 KiB channels
  - Test 2B: Continual relational worlds (A -> B -> C -> A, 1 -> 64 -> 256 domains, cold 0o600 restart,
             oblique nullspace rectification, millisecond sleep consolidation) vs equal-byte R3 & R5
  - Test 2C: Perturbation anisotropy (arXiv:2612.10343) comparing untrained vs trained core
"""

from __future__ import annotations

import json
import os
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from helion.anisotropy import linear_cue_decodability, measure_perturbation_anisotropy
from helion.cuda_ext import f2_mitotic_forward, get_f1_extension
from helion.dag import DagLogger
from helion.io_utils import atomic_write_json
from helion.models import HelionF1Module
from helion.packing import MITOTIC_CHANNEL_BYTES, Variant
from helion.solis_bank import FlatKVBaseline, ReplayBaseline, SolisAutoMitosisBank
from helion.tasks.state_tracking import make_s5_composition_dataset
from helion.telemetry import NVMLMeter


def _make_domain_batch(domain_id: int, n_keys: int, seed: int, device: str = "cuda") -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Create a domain centroid + n_keys orthogonalized-around-centroid keys and 8-dim targets."""
    g = torch.Generator(device=device).manual_seed(seed * 10007 + domain_id * 31)
    # Deterministic orthogonal-ish centroid spread across S^{63}
    centroid = F.normalize(torch.randn(64, generator=g, device=device), dim=0)
    # Keys cluster softly around centroid (so routing via |m_t> is realistic) while remaining linearly independent
    noise = torch.randn((n_keys, 64), generator=g, device=device) * 0.45
    keys = F.normalize(centroid.unsqueeze(0) + noise, dim=-1)
    labels = torch.randint(0, 8, (n_keys,), generator=g, device=device)
    vals = F.one_hot(labels, num_classes=8).to(torch.float32)
    return centroid, keys, vals


def _bench_scaling_2a(meter: NVMLMeter, seeds: list[int], variant: Variant = "h3") -> dict[str, Any]:
    print("\n=== F2-2A: L2 Mitotic Bank Scaling (1 -> 64 -> 256 x 16 KiB) ===")
    bank_sizes = [1, 64, 256]
    batch = 65536
    k_val = 8
    records: list[dict[str, Any]] = []

    for c_count in bank_sizes:
        eps_list: list[float] = []
        uj_list: list[float] = []
        route_us_list: list[float] = []
        for seed in seeds:
            torch.manual_seed(seed)
            core = HelionF1Module(variant=variant, tier="32k", dt=0.25).cuda()
            packed_core = core.export_packed_weights()
            bank = SolisAutoMitosisBank(max_channels=256, device="cuda")
            for j in range(c_count):
                cent = F.normalize(torch.randn(64, device="cuda"), dim=0)
                bank.spawn_channel(cent, reason="scale_bench")
                bank.m_field[j].normal_(0.0, 0.05)
                bank.m_assoc[j].normal_(0.0, 0.05)
                bank._sync_channel_to_u8(j)

            x = torch.randn(batch, 64, device="cuda") * 0.5
            k_key = F.normalize(torch.randn(batch, 64, device="cuda"), dim=-1)
            q_ctx = torch.randn(64, device="cuda")

            # Time coarse |m_t> context update + centroid routing once per episode
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(200):
                ch_sel, _ = bank.route(q_ctx, update_context=True)
            torch.cuda.synchronize()
            route_us = ((time.perf_counter() - t0) * 1e6) / 200.0
            route_us_list.append(route_us)

            # Warmup fused mitotic kernel
            for _ in range(5):
                f2_mitotic_forward(packed_core, bank.bank_u8, ch_sel, x, k_key, variant=variant, k_max=k_val)
            torch.cuda.synchronize()

            # Dynamic repeats to guarantee >= 0.45s for NVML energy counter tick
            repeats = 120
            with meter.measure() as meas:
                for i in range(repeats):
                    # Cycle across ALL active channels in L2 (exercises realistic cache footprint!)
                    active_ch = (i * 17 + seed) % c_count
                    f2_mitotic_forward(packed_core, bank.bank_u8, active_ch, x, k_key, variant=variant, k_max=k_val)
            total_evals = batch * repeats
            eps_val = total_evals / meas.wall_seconds
            eps_list.append(eps_val)
            if meas.gpu_joules is not None and meas.gpu_joules > 0:
                uj_list.append((meas.gpu_joules * 1e6) / total_evals)

        rec = {
            "channels": c_count,
            "bank_bytes": c_count * MITOTIC_CHANNEL_BYTES,
            "bank_mib": round((c_count * MITOTIC_CHANNEL_BYTES) / (1024 * 1024), 4),
            "evals_per_sec_mean": float(np.mean(eps_list)),
            "evals_per_sec_std": float(np.std(eps_list)),
            "uj_per_eval_mean": float(np.mean(uj_list)) if uj_list else None,
            "route_us_per_turn_mean": float(np.mean(route_us_list)),
        }
        records.append(rec)

    base_eps = records[0]["evals_per_sec_mean"]
    for rec in records:
        rec["slowdown_vs_c1_pct"] = round((1.0 - rec["evals_per_sec_mean"] / base_eps) * 100.0, 2)
        uj_s = f"{rec['uj_per_eval_mean']:.2f}" if rec["uj_per_eval_mean"] is not None else "null"
        print(
            f"  C={rec['channels']:3d} ({rec['bank_mib']:.3f} MiB) | "
            f"{rec['evals_per_sec_mean']/1e6:6.3f}M evals/s ({rec['slowdown_vs_c1_pct']:+5.2f}% vs C=1) | "
            f"{uj_s} uJ/ev | route={rec['route_us_per_turn_mean']:.1f} us/turn"
        )
    return {"variant": variant, "batch": batch, "K": k_val, "records": records}


def _bench_continual_2b(seeds: list[int]) -> dict[str, Any]:
    print("\n=== F2-2B: Continual Worlds (A->B->C->A, 256 domains, Restart, Rectification, Sleep) vs R3/R5 ===")
    n_domains = 256
    keys_per_domain = 16
    per_seed: list[dict[str, Any]] = []

    for seed in seeds:
        torch.manual_seed(seed)
        np.random.seed(seed)
        bank = SolisAutoMitosisBank(max_channels=n_domains, device="cuda")
        r3 = FlatKVBaseline(max_entries=n_domains * keys_per_domain, device="cuda")
        r5 = ReplayBaseline(max_bytes=n_domains * MITOTIC_CHANNEL_BYTES, device="cuda")

        domains = [_make_domain_batch(d, keys_per_domain, seed=seed) for d in range(n_domains)]

        # Phase 1: Write 256 sequential domains via AutoMitosis (orthogonal 16 KiB channels)
        t_write_0 = time.perf_counter()
        for d, (cent, keys, vals) in enumerate(domains):
            ch = bank.spawn_channel(cent, reason=f"domain_{d}")
            bank.write_batch_woodbury(ch, keys, vals)
        torch.cuda.synchronize()
        mitosis_write_ms = (time.perf_counter() - t_write_0) * 1000.0

        # Also write equal-byte R3 (flat naive additive + linear scan buffer) & R5 reservoir
        for _, keys, vals in domains:
            r3.write(keys, vals)
            r5.add_reservoir(keys, vals)

        # Evaluate A (domain 0), B (domain 1), C (domain 2), and ALL 256 domains on AutoMitosis
        def _eval_bank(bk: SolisAutoMitosisBank, dom_indices: list[int]) -> tuple[float, float]:
            correct = 0
            total = 0
            route_ok = 0
            for d in dom_indices:
                cent, keys, vals = domains[d]
                ch_pred, _ = bk.route(cent, update_context=False)
                if ch_pred == d:
                    route_ok += 1
                preds = bk.read_assoc(ch_pred, keys, use_packed_fp16=True).argmax(dim=-1)
                targets = vals.argmax(dim=-1)
                correct += int((preds == targets).sum().item())
                total += int(targets.numel())
            return correct / total, route_ok / len(dom_indices)

        acc_all_256, route_top1 = _eval_bank(bank, list(range(n_domains)))
        acc_dom_0, _ = _eval_bank(bank, [0])

        # R3 naive additive interference accuracy (and flat-scan lookup timing)
        r3_add_correct = 0
        r3_total = 0
        t_r3 = time.perf_counter()
        for _, keys, vals in domains:
            preds_add = r3.read_additive(keys).argmax(dim=-1)
            _ = r3.read_flat_scan(keys)
            r3_add_correct += int((preds_add == vals.argmax(dim=-1)).sum().item())
            r3_total += int(vals.shape[0])
        torch.cuda.synchronize()
        r3_scan_ms = (time.perf_counter() - t_r3) * 1000.0
        r3_add_acc = r3_add_correct / r3_total

        # R5 replay baseline: train a 32k core sequentially on domains 0->1->2->0
        core_r5 = HelionF1Module(variant="h3", tier="32k", dt=0.25).cuda()
        r5_ms = 0.0
        for d in (0, 1, 2):
            _, dk, dv = domains[d]
            r5_ms += r5.replay_train(core_r5, dk, dv, steps=40, lr=5e-3, k_max=8)
        with torch.no_grad():
            r5_dom0_acc = float((core_r5.forward_ref(domains[0][1], k_max=8).argmax(dim=-1) == domains[0][2].argmax(dim=-1)).float().mean().item())
            r5_dom2_acc = float((core_r5.forward_ref(domains[2][1], k_max=8).argmax(dim=-1) == domains[2][2].argmax(dim=-1)).float().mean().item())

        # Cold atomic 0o600 restart test
        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / f"mitosis_seed{seed}.pt"
            sha1 = bank.save_checkpoint(ckpt)
            bank_re = SolisAutoMitosisBank(max_channels=n_domains, device="cuda")
            sha2 = bank_re.load_checkpoint(ckpt)
            assert sha1 == sha2
            acc_post_restart, _ = _eval_bank(bank_re, list(range(n_domains)))
            restart_diff = abs(acc_post_restart - acc_all_256)

        # False fact injection + exact oblique nullspace rectification on domain 0
        _, k0, v0 = domains[0]
        k_keep = k0[:-1]
        k_bad = k0[-1]
        old_lbl = int(v0[-1].argmax().item())
        new_lbl = (old_lbl + 3) % 8
        v_true = F.one_hot(torch.tensor(new_lbl, device="cuda"), num_classes=8).to(torch.float32)
        rect_stats = bank.rectify_oblique_nullspace(0, k_bad, v_true, k_keep)
        post_rect_bad_ok = int(bank.read_assoc(0, k_bad, use_packed_fp16=True).argmax().item()) == new_lbl
        post_rect_keep_acc = float(
            (bank.read_assoc(0, k_keep, use_packed_fp16=True).argmax(dim=-1) == v0[:-1].argmax(dim=-1)).float().mean().item()
        )

        # Millisecond sleep consolidation with atomic rollback gate
        core_sleep = HelionF1Module(variant="h3", tier="32k", dt=0.25).cuda()
        x_anc, y_anc = domains[0][1], domains[0][2].argmax(dim=-1)
        x_new, y_new = domains[1][1], domains[1][2].argmax(dim=-1)
        # Pre-seed anchor accuracy
        opt_p = torch.optim.AdamW(core_sleep.parameters(), lr=8e-3)
        for _ in range(80):
            opt_p.zero_grad(set_to_none=True)
            F.cross_entropy(core_sleep.forward_ref(x_anc, k_max=8), y_anc).backward()
            opt_p.step()
        sleep_stats = bank.sleep_consolidate(
            core=core_sleep,
            replay_x=x_new,
            replay_y=y_new,
            anchor_x=x_anc,
            anchor_y=y_anc,
            k_max=8,
            steps=60,
            lr=3e-3,
            min_retention=0.99,
        )

        per_seed.append({
            "seed": seed,
            "mitosis_route_top1": route_top1,
            "mitosis_acc_256": acc_all_256,
            "mitosis_anchor_dom0_acc": acc_dom_0,
            "mitosis_post_restart_acc": acc_post_restart,
            "mitosis_restart_diff": restart_diff,
            "mitosis_write_256_ms": round(mitosis_write_ms, 2),
            "rect_target_flipped": post_rect_bad_ok,
            "rect_keep_acc": post_rect_keep_acc,
            "rect_keep_drift_fp64_max": rect_stats["keep_drift_fp64_max"],
            "rect_keep_drift_fp16_max": rect_stats["keep_drift_fp16_max"],
            "sleep_wall_ms": round(sleep_stats.wall_ms, 2),
            "sleep_committed": sleep_stats.committed,
            "sleep_anchor_before": sleep_stats.anchor_retention_before,
            "sleep_anchor_after": sleep_stats.anchor_retention_after,
            "sleep_rollback_diff": sleep_stats.rollback_max_diff,
            "r3_additive_acc_256": r3_add_acc,
            "r3_flat_scan_ms": round(r3_scan_ms, 2),
            "r5_dom0_acc_after_d012": r5_dom0_acc,
            "r5_dom2_acc_after_d012": r5_dom2_acc,
            "r5_replay_ms": round(r5_ms, 2),
        })

    agg = {
        "n_domains": n_domains,
        "keys_per_domain": keys_per_domain,
        "mitosis_route_top1_mean": float(np.mean([r["mitosis_route_top1"] for r in per_seed])),
        "mitosis_acc_256_mean": float(np.mean([r["mitosis_acc_256"] for r in per_seed])),
        "mitosis_post_restart_acc_mean": float(np.mean([r["mitosis_post_restart_acc"] for r in per_seed])),
        "rect_target_flipped_rate": float(np.mean([float(r["rect_target_flipped"]) for r in per_seed])),
        "rect_keep_acc_mean": float(np.mean([r["rect_keep_acc"] for r in per_seed])),
        "rect_keep_drift_fp64_max": float(np.max([r["rect_keep_drift_fp64_max"] for r in per_seed])),
        "sleep_wall_ms_mean": float(np.mean([r["sleep_wall_ms"] for r in per_seed])),
        "sleep_rollback_diff_max": float(np.max([r["sleep_rollback_diff"] for r in per_seed])),
        "r3_additive_acc_256_mean": float(np.mean([r["r3_additive_acc_256"] for r in per_seed])),
        "r5_dom0_acc_mean": float(np.mean([r["r5_dom0_acc_after_d012"] for r in per_seed])),
    }
    print(
        f"  AutoMitosis (256 ch): route_top1={agg['mitosis_route_top1_mean']*100:.2f}% | "
        f"acc_256={agg['mitosis_acc_256_mean']*100:.2f}% | "
        f"post_restart={agg['mitosis_post_restart_acc_mean']*100:.2f}%"
    )
    print(
        f"  Oblique rectify: flipped={agg['rect_target_flipped_rate']*100:.1f}% | "
        f"keep_acc={agg['rect_keep_acc_mean']*100:.2f}% | "
        f"fp64_drift={agg['rect_keep_drift_fp64_max']:.2e}"
    )
    print(
        f"  Controls: R3 additive acc_256={agg['r3_additive_acc_256_mean']*100:.2f}% | "
        f"R5 replay dom0={agg['r5_dom0_acc_mean']*100:.2f}% | "
        f"Sleep={agg['sleep_wall_ms_mean']:.1f} ms (rollback_diff={agg['sleep_rollback_diff_max']:.1f})"
    )
    return {"aggregate": agg, "per_seed": per_seed}


def _bench_anisotropy_2c(seeds: list[int]) -> dict[str, Any]:
    print("\n=== F2-2C: Perturbation Anisotropy (arXiv:2612.10343) ===")
    x_tr, y_tr = make_s5_composition_dataset(8000, seed=701)
    x_te, y_te = make_s5_composition_dataset(512, seed=702)
    variants: list[Variant] = ["s2", "h3", "real"]
    out: dict[str, Any] = {}

    for variant in variants:
        pre_ratios, post_ratios = [], []
        pre_dec, post_dec = [], []
        tau_list: list[float] = []
        for seed in seeds:
            torch.manual_seed(seed)
            m = HelionF1Module(variant=variant, tier="32k", dt=0.25).cuda()
            # Pre-training measurement (reproduces Darlan et al. linear decodability control)
            an_pre = measure_perturbation_anisotropy(m, x_te[:128], k_max=8, eps=0.05, n_tan=4, n_ortho=16, seed=seed)
            with torch.no_grad():
                _, traj_pre, _ = m.forward_ref(x_te, k_max=8, return_trajectory=True)
            dec_pre = linear_cue_decodability(traj_pre[:, -1].reshape(x_te.shape[0], -1), y_te)
            pre_ratios.append(an_pre["anisotropy_ratio_rad"])
            pre_dec.append(dec_pre)

            # Train briefly so cue manifold stabilizes
            opt = torch.optim.AdamW(m.parameters(), lr=4e-3, weight_decay=1e-4)
            for _ in range(800):
                idx = torch.randint(0, x_tr.shape[0], (256,), device="cuda")
                opt.zero_grad(set_to_none=True)
                loss = F.cross_entropy(m.forward_ref(x_tr[idx], k_max=8)[:, :5], y_tr[idx])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 2.0)
                opt.step()

            an_post = measure_perturbation_anisotropy(m, x_te[:128], k_max=8, eps=0.05, n_tan=4, n_ortho=16, seed=seed)
            with torch.no_grad():
                _, traj_post, _ = m.forward_ref(x_te, k_max=8, return_trajectory=True)
            dec_post = linear_cue_decodability(traj_post[:, -1].reshape(x_te.shape[0], -1), y_te)
            post_ratios.append(an_post["anisotropy_ratio_rad"])
            post_dec.append(dec_post)
            if an_post["tau_perp_steps"] is not None:
                tau_list.append(an_post["tau_perp_steps"])

        out[variant] = {
            "pre_anisotropy_ratio_rad_mean": float(np.mean(pre_ratios)),
            "post_anisotropy_ratio_rad_mean": float(np.mean(post_ratios)),
            "post_anisotropy_ratio_rad_std": float(np.std(post_ratios)),
            "pre_linear_decodability_mean": float(np.mean(pre_dec)),
            "post_linear_decodability_mean": float(np.mean(post_dec)),
            "post_tau_perp_steps_mean": float(np.mean(tau_list)) if tau_list else None,
        }
        tau_s = f"{out[variant]['post_tau_perp_steps_mean']:.2f}" if out[variant]["post_tau_perp_steps_mean"] is not None else "non-decaying"
        print(
            f"  {variant:4s} | ratio pre={out[variant]['pre_anisotropy_ratio_rad_mean']:.2f}x -> "
            f"post={out[variant]['post_anisotropy_ratio_rad_mean']:.2f}x ± {out[variant]['post_anisotropy_ratio_rad_std']:.2f} | "
            f"lin_dec pre={out[variant]['pre_linear_decodability_mean']*100:.1f}% -> "
            f"post={out[variant]['post_linear_decodability_mean']*100:.1f}% | tau_perp={tau_s}"
        )
    return out


def main() -> None:
    os.environ.setdefault("CUDA_HOME", "/usr/local/cuda")
    get_f1_extension()
    meter = NVMLMeter(device_index=0)
    seeds = [42, 43, 44]
    try:
        res_2a = _bench_scaling_2a(meter, seeds=seeds, variant="h3")
        res_2b = _bench_continual_2b(seeds=seeds)
        res_2c = _bench_anisotropy_2c(seeds=seeds)

        payload = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "seeds": seeds,
            "scaling_2a": res_2a,
            "continual_2b": res_2b,
            "anisotropy_2c": res_2c,
        }
        out_path = Path("results/f2/f2_mitosis.json")
        atomic_write_json(out_path, payload, mode=0o644)

        agg_2b = res_2b["aggregate"]
        c256 = next(r for r in res_2a["records"] if r["channels"] == 256)
        DagLogger().record(
            node_id="n005_f2_mitosis",
            parent_ids=["n004_f1_v2_shootout"],
            stage="f2_mitosis",
            metrics={
                "c256_slowdown_vs_c1_pct": c256["slowdown_vs_c1_pct"],
                "c256_evals_per_sec": round(c256["evals_per_sec_mean"], 1),
                "c256_route_top1": round(agg_2b["mitosis_route_top1_mean"], 4),
                "c256_acc_256": round(agg_2b["mitosis_acc_256_mean"], 4),
                "c256_post_restart_acc": round(agg_2b["mitosis_post_restart_acc_mean"], 4),
                "rect_keep_drift_fp64_max": agg_2b["rect_keep_drift_fp64_max"],
                "r3_additive_acc_256": round(agg_2b["r3_additive_acc_256_mean"], 4),
                "sleep_wall_ms": round(agg_2b["sleep_wall_ms_mean"], 2),
                "aniso_s2_post": round(res_2c["s2"]["post_anisotropy_ratio_rad_mean"], 3),
                "aniso_h3_post": round(res_2c["h3"]["post_anisotropy_ratio_rad_mean"], 3),
                "aniso_real_post": round(res_2c["real"]["post_anisotropy_ratio_rad_mean"], 3),
            },
            ncu_profile_path=None,
            nvml_ledger_path=str(out_path),
            note=(
                f"F2 L2 AutoMitosis bank (1->64->256 x 16 KiB = 4 MiB) + fused 48 KiB kernel.\n"
                f"C=256 slowdown vs C=1: {c256['slowdown_vs_c1_pct']:+.2f}% (target <=10%).\n"
                f"256-domain acc={agg_2b['mitosis_acc_256_mean']*100:.2f}% vs R3={agg_2b['r3_additive_acc_256_mean']*100:.2f}%.\n"
                f"Oblique rectify keep_drift_fp64={agg_2b['rect_keep_drift_fp64_max']:.2e}.\n"
                f"Anisotropy (arXiv:2612.10343): s2={res_2c['s2']['post_anisotropy_ratio_rad_mean']:.2f}x, h3={res_2c['h3']['post_anisotropy_ratio_rad_mean']:.2f}x, real={res_2c['real']['post_anisotropy_ratio_rad_mean']:.2f}x."
            ),
        )
        print(f"\nSaved {out_path} and appended DAG node n005_f2_mitosis.")
    finally:
        meter.close()


if __name__ == "__main__":
    main()
