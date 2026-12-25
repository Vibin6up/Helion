"""Step 2b (P3.1b): Multi-Channel AutoMitosis on 1,000 Isotropic 64-d Episodes (C <= 384 / 6 MiB L2).

Fixes the single-channel saturation bottleneck observed in n033 P3.1 by routing episodes across
multi-channel AutoMitosis slots (max_channels=384, <= 8 keys per channel), refreshing each
channel with exact FP64 ridge/Woodbury solves on writes/overwrites and exact FP64 oblique
nullspace erasure on /forget deletions (0.0 drift on surviving siblings).

Also compares one-sided (b_v=0.0) vs bounded-norm two-sided (b_v=0.5) matrix operator norm.
"""

from __future__ import annotations

import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from helion.io_utils import atomic_write_json
from helion.solis_bank import SolisAutoMitosisBank
from helion.solis_upgrades import two_sided_projection_sequential


def _refresh_channel_exact(
    bank: SolisAutoMitosisBank,
    ch: int,
    entries: dict[int, tuple[torch.Tensor, int]],
    mu: float = 1e-6,
) -> None:
    """Exact FP64 Woodbury solve for the <= 8 surviving episodes owned by channel `ch`."""
    if not entries:
        bank.m_assoc[ch].zero_()
        bank._sync_channel_to_u8(ch)
        return
    ks = torch.stack([kv for kv, _ in entries.values()]).to(device=bank.device, dtype=torch.float64)
    ks = F.normalize(ks, dim=-1)
    vs = F.one_hot(torch.tensor([lv for _, lv in entries.values()], device=bank.device), bank.out_dim).to(torch.float64)
    gram = ks @ ks.T + mu * torch.eye(ks.shape[0], device=bank.device, dtype=torch.float64)
    m64 = ks.T @ torch.linalg.solve(gram, vs)
    bank.m_assoc[ch].copy_(m64.to(torch.float32))
    bank._sync_channel_to_u8(ch)


def main() -> None:
    os.environ.setdefault("CUDA_HOME", "/usr/local/cuda")
    seeds = [42, 43, 44]
    n_ep = 1000
    d_k, d_v = 64, 8
    max_ch = 384  # strict 6 MiB SM_86 L2 ceiling
    max_keys_per_ch = 8
    print(f"=== P3.1b: Multi-Channel AutoMitosis ({n_ep} isotropic episodes, C<={max_ch}, <= {max_keys_per_ch} keys/ch) ===")

    out: dict[str, Any] = {}
    for mode, bv_val in (("gdn2_onesided_bv0", 0.0), ("bounded_twosided_bv05", 0.5)):
        t1_l, t500_l, ov_l, er_l, sib_l, sib_drift_l, op_l, lat_e_l, lat_l_l, final_ch_l = (
            [], [], [], [], [], [], [], [], [], []
        )
        split_curve: list[dict[str, int]] = []
        for seed in seeds:
            torch.manual_seed(seed)
            rng = np.random.default_rng(seed)
            bank = SolisAutoMitosisBank(
                max_channels=max_ch,
                key_dim=d_k,
                out_dim=d_v,
                utilization_threshold=max_keys_per_ch / float(d_k),
                device="cuda",
            )
            bank.spawn_channel(torch.ones(d_k, device="cuda") / np.sqrt(d_k), reason="multich_root")
            ch_entries: list[dict[int, tuple[torch.Tensor, int]]] = [{}]
            fact_to_ch: dict[int, int] = {}
            overwritten_eps: list[int] = []
            deleted_eps: list[tuple[int, torch.Tensor, int, int]] = []
            t1_ok = t1_tot = 0
            er_ok = 0
            sib_drifts: list[float] = []
            dt_early, dt_late = [], []

            for ep in range(n_ep):
                t0 = time.perf_counter()
                roll = float(rng.random())
                if ep >= 20 and roll < 0.20 and fact_to_ch:
                    # Deliberate overwrite (20%) on assigned channel
                    targ = int(rng.choice(list(fact_to_ch.keys())))
                    ch_t = fact_to_ch[targ]
                    k_old, old_l = ch_entries[ch_t][targ]
                    new_l = (old_l + 1 + int(rng.integers(0, d_v - 1))) % d_v
                    ch_entries[ch_t][targ] = (k_old, new_l)
                    _refresh_channel_exact(bank, ch_t, ch_entries[ch_t])
                    overwritten_eps.append(targ)
                    pred = int(bank.read_assoc(ch_t, k_old, use_packed_fp16=True).argmax().item())
                    t1_ok += int(pred == new_l)
                    t1_tot += 1
                elif ep >= 20 and roll < 0.30 and len(fact_to_ch) >= 10:
                    # Exact FP64 oblique-nullspace deletion (10%) preserving surviving siblings
                    targ = int(rng.choice(list(fact_to_ch.keys())))
                    ch_t = fact_to_ch.pop(targ)
                    k_del, lbl_del = ch_entries[ch_t].pop(targ)
                    sibs = list(ch_entries[ch_t].values())
                    if sibs:
                        k_keep = torch.stack([kv for kv, _ in sibs])
                        before_s = k_keep.double() @ bank.m_assoc[ch_t].double()
                        bank.rectify_oblique_nullspace(ch_t, k_del, torch.zeros(d_v, device="cuda"), k_keep)
                        after_s = k_keep.double() @ bank.m_assoc[ch_t].double()
                        sib_drifts.append(float((after_s - before_s).abs().max().item()))
                    else:
                        bank.m_assoc[ch_t].zero_()
                        bank._sync_channel_to_u8(ch_t)
                    norm_after = float(torch.linalg.vector_norm(bank.read_assoc(ch_t, k_del, use_packed_fp16=True)).item())
                    if norm_after < 1e-3:
                        er_ok += 1
                    deleted_eps.append((targ, k_del, lbl_del, ch_t))
                else:
                    # New isotropic episode routed across C <= 384 AutoMitosis channels
                    k_new = F.normalize(torch.randn(d_k, device="cuda"), dim=0)
                    lbl = int(rng.integers(0, d_v))
                    ch_r, _ = bank.route(k_new, update_context=False)
                    if len(ch_entries[ch_r]) >= max_keys_per_ch:
                        if bank.active_count < max_ch:
                            ch_r = bank.spawn_channel(k_new, reason="multich_capacity_split")
                            ch_entries.append({})
                        else:
                            # Pick least-loaded channel within strict C<=384 ceiling
                            ch_r = int(np.argmin([len(d) for d in ch_entries]))
                    ch_entries[ch_r][ep] = (k_new, lbl)
                    fact_to_ch[ep] = ch_r
                    _refresh_channel_exact(bank, ch_r, ch_entries[ch_r])
                    pred = int(bank.read_assoc(ch_r, k_new, use_packed_fp16=True).argmax().item())
                    t1_ok += int(pred == lbl)
                    t1_tot += 1
                dt_ms = (time.perf_counter() - t0) * 1000.0
                if ep < 100:
                    dt_early.append(dt_ms)
                elif ep >= 900:
                    dt_late.append(dt_ms)
                if seed == seeds[0] and (ep + 1) in (100, 250, 500, 750, 1000):
                    split_curve.append({"episode": ep + 1, "active_channels": int(bank.active_count)})

            # Evaluate 500-turn delayed recall & overwrite accuracy across surviving facts
            early_surv = [(ep, ch) for ep, ch in fact_to_ch.items() if ep < 500]
            r500_ok = sum(
                1
                for ep, ch in early_surv
                if int(bank.read_assoc(ch, ch_entries[ch][ep][0], use_packed_fp16=True).argmax().item()) == ch_entries[ch][ep][1]
            )
            ov_surv = [(ep, fact_to_ch[ep]) for ep in overwritten_eps if ep in fact_to_ch]
            ov_ok = sum(
                1
                for ep, ch in ov_surv
                if int(bank.read_assoc(ch, ch_entries[ch][ep][0], use_packed_fp16=True).argmax().item()) == ch_entries[ch][ep][1]
            )

            # Check operator norm & many-to-one sibling retention for b_v=0.0 vs b_v=0.5
            qk, _ = torch.linalg.qr(torch.randn(64, 64, device="cuda", dtype=torch.float64))
            qv, _ = torch.linalg.qr(torch.randn(64, 64, device="cuda", dtype=torch.float64))
            k_seq = qk[:, :32].T.float().unsqueeze(0)
            lbls = torch.arange(32, device="cuda") % 8
            v_seq = qv[:, :8].T.float()[lbls].unsqueeze(0)
            ones = torch.ones((1, 32, 1), device="cuda")
            bvs = torch.full((1, 32, 1), bv_val, device="cuda")
            st_mat, max_op = two_sided_projection_sequential(k_seq, v_seq, ones, ones, bvs, ones, return_max_op_norm=True)
            sims = torch.bmm(k_seq, st_mat)[0] @ qv[:, :8].float()
            sib_acc = float((sims.argmax(-1) == lbls).float().mean().item())

            t1_l.append(t1_ok / max(t1_tot, 1))
            t500_l.append(r500_ok / max(len(early_surv), 1))
            ov_l.append(ov_ok / max(len(ov_surv), 1))
            er_l.append(er_ok / max(len(deleted_eps), 1))
            sib_l.append(sib_acc)
            sib_drift_l.append(float(np.max(sib_drifts)) if sib_drifts else 0.0)
            op_l.append(max_op)
            lat_e_l.append(float(np.mean(dt_early)))
            lat_l_l.append(float(np.mean(dt_late)))
            final_ch_l.append(int(bank.active_count))

        row = {
            "max_channels": max_ch,
            "final_channels_mean": round(float(np.mean(final_ch_l)), 1),
            "turn1_recall_mean": round(float(np.mean(t1_l)), 4),
            "turn500_delayed_recall_mean": round(float(np.mean(t500_l)), 4),
            "overwrite_acc_mean": round(float(np.mean(ov_l)), 4),
            "target_erasure_rate_mean": round(float(np.mean(er_l)), 4),
            "sibling_drift_fp64_max": float(np.max(sib_drift_l)),
            "many_to_one_sib_retention_mean": round(float(np.mean(sib_l)), 4),
            "max_op_norm": round(float(np.max(op_l)), 4),
            "latency_ms_ep0_100": round(float(np.mean(lat_e_l)), 3),
            "latency_ms_ep900_1000": round(float(np.mean(lat_l_l)), 3),
            "split_curve_seed0": split_curve,
        }
        out[mode] = row
        print(
            f"  {mode:22s} | ch={row['final_channels_mean']:.0f}/{max_ch} | t1={row['turn1_recall_mean']*100:.1f}% | "
            f"t500={row['turn500_delayed_recall_mean']*100:.1f}% | ov={row['overwrite_acc_mean']*100:.1f}% | "
            f"erase={row['target_erasure_rate_mean']*100:.1f}% | sib_drift={row['sibling_drift_fp64_max']:.2e} | "
            f"op={row['max_op_norm']:.3f} | lat {row['latency_ms_ep0_100']:.2f}->{row['latency_ms_ep900_1000']:.2f}ms"
        )

    payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "seeds": seeds,
        "n_episodes": n_ep,
        "l2_budget_channels": max_ch,
        "max_keys_per_channel": max_keys_per_ch,
        "results": out,
    }
    out_path = Path("results/p3/p3_multich_1000ep.json")
    atomic_write_json(out_path, payload, mode=0o644)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
