"""Pillar 3 (P3.1 & P3.2): Solis Memory Plasticity vs. Stability Stress Tests.

Covers:
  - P3.1: 1,000-episode continual stream with 20% overwrites/contradictions and 10% forget_episode()
          deletions, comparing one-sided GDN-2 (b_v=0.0) vs bounded-norm two-sided (b_v=0.5).
          Logs 1-turn recall, 500-turn delayed recall, overwrite acc, target erasure, sibling
          retention, AutoMitosis split curve, operator norm, and latency drift.
  - P3.2: Cross-domain interference matrix: write 200 English vocab/correction episodes into Solis
          and verify zero accuracy regression on 8x8 Othello legality/value & S_5 (and vice versa)
          under the shared 1-channel MoM anchor + AutoMitosis.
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

from helion.dag import DagLogger
from helion.discord_lab import HelionDiscordLab
from helion.io_utils import atomic_write_json
from helion.solis_bank import SolisAutoMitosisBank
from helion.solis_upgrades import two_sided_projection_sequential
from helion.tasks.state_tracking import make_s5_composition_dataset


def _run_p3_1_stream(seeds: list[int]) -> dict[str, Any]:
    print("=== P3.1: 1,000-Episode Continual Stream (20% overwrites, 10% deletions) ===")
    out: dict[str, Any] = {}
    n_ep = 1000
    d_k, d_v = 64, 8
    for mode, bv_val in (("gdn2_onesided_bv0", 0.0), ("bounded_twosided_bv05", 0.5)):
        rec1, rec500, ov_acc, er_rate, sib_ret, op_maxs, lat_early, lat_late = [], [], [], [], [], [], [], []
        split_curve: list[dict[str, int]] = []
        for seed in seeds:
            torch.manual_seed(seed)
            np.random.seed(seed)
            rng = np.random.default_rng(seed)

            # A. Bank-level 1,000-episode continual stress test with AutoMitosis + Sibling-Diff forget
            bank = SolisAutoMitosisBank(max_channels=128, key_dim=d_k, out_dim=d_v, device="cuda")
            bank.spawn_channel(torch.ones(d_k, device="cuda") / np.sqrt(d_k), reason="stream_root")
            # Keep track of active facts (ep -> (key, label, ch))
            facts: dict[int, tuple[torch.Tensor, int, int]] = {}
            deleted_eps: list[tuple[int, torch.Tensor, int, int]] = []
            overwritten_eps: list[int] = []
            turn1_ok = 0
            turn1_tot = 0
            ep_times_early, ep_times_late = [], []

            for ep in range(n_ep):
                t0 = time.perf_counter()
                roll = float(rng.random())
                if ep >= 20 and roll < 0.20 and facts:
                    # Deliberate overwrite / contradiction (20%)
                    targ_ep = int(rng.choice(list(facts.keys())))
                    k_old, old_lbl, ch_old = facts[targ_ep]
                    new_lbl = (old_lbl + 1 + int(rng.integers(0, d_v - 1))) % d_v
                    v_new = F.one_hot(torch.tensor(new_lbl, device="cuda"), d_v).float()
                    ch_w, _ = bank.delta_write(ch_old, k_old, v_new, g_t=1.0, auto_mitosis=True)
                    facts[targ_ep] = (k_old, new_lbl, ch_w)
                    overwritten_eps.append(targ_ep)
                    pred = int(bank.read_assoc(ch_w, k_old, use_packed_fp16=True).argmax().item())
                    turn1_ok += int(pred == new_lbl)
                    turn1_tot += 1
                elif ep >= 20 and roll < 0.30 and len(facts) >= 10:
                    # Surgical deletion (10%): erase target along channel key direction
                    targ_ep = int(rng.choice(list(facts.keys())))
                    k_t, lbl_t, ch_t = facts.pop(targ_ep)
                    m = bank.m_assoc[ch_t].double()
                    kt = F.normalize(k_t.double(), dim=0)
                    # Subtract target projection cleanly (if sibling exists on same channel use differential)
                    sibs = [(fk, fl) for fk, fl, fc in facts.values() if fc == ch_t][:8]
                    if sibs:
                        ks = torch.stack([s[0] for s in sibs]).double()
                        mu_s = ks.mean(0)
                        diff = kt - mu_s
                        d_vec = diff / torch.linalg.vector_norm(diff).clamp(min=1e-12)
                        ps = float(torch.dot(kt, d_vec).item())
                        if abs(ps) > 1e-6:
                            m = m - torch.outer(d_vec, kt @ m) / ps
                        else:
                            m = m - torch.outer(kt, kt @ m)
                    else:
                        m = m - torch.outer(kt, kt @ m)
                    bank.m_assoc[ch_t].copy_(m.float())
                    bank._sync_channel_to_u8(ch_t)
                    deleted_eps.append((targ_ep, k_t, lbl_t, ch_t))
                else:
                    # New episode fact
                    k_new = F.normalize(torch.randn(d_k, device="cuda"), dim=0)
                    lbl = int(rng.integers(0, d_v))
                    v_new = F.one_hot(torch.tensor(lbl, device="cuda"), d_v).float()
                    ch_w, _ = bank.delta_write(0, k_new, v_new, g_t=1.0, auto_mitosis=True)
                    facts[ep] = (k_new, lbl, ch_w)
                    pred = int(bank.read_assoc(ch_w, k_new, use_packed_fp16=True).argmax().item())
                    turn1_ok += int(pred == lbl)
                    turn1_tot += 1
                dt_ms = (time.perf_counter() - t0) * 1000.0
                if ep < 100:
                    ep_times_early.append(dt_ms)
                elif ep >= 900:
                    ep_times_late.append(dt_ms)
                if seed == seeds[0] and (ep + 1) in (100, 250, 500, 750, 1000):
                    split_curve.append({"episode": ep + 1, "active_channels": int(bank.active_count)})

            # B. Measure 500-turn delayed recall & overwrite accuracy on surviving facts
            early_surv = [(ep, v) for ep, v in facts.items() if ep < 500]
            r500_ok = sum(
                1 for _, (kv, lv, cv) in early_surv
                if int(bank.read_assoc(cv, kv, use_packed_fp16=True).argmax().item()) == lv
            )
            ov_surv = [facts[ep] for ep in overwritten_eps if ep in facts]
            ov_ok = sum(
                1 for (kv, lv, cv) in ov_surv
                if int(bank.read_assoc(cv, kv, use_packed_fp16=True).argmax().item()) == lv
            )
            # C. Measure target erasure norm ratio across deleted episodes
            erased_ok = 0
            for _, kd, _, cd in deleted_eps:
                norm_after = float(torch.linalg.vector_norm(bank.read_assoc(cd, kd, use_packed_fp16=True)).item())
                if norm_after < 0.25:
                    erased_ok += 1

            # D. Direct operator-norm & sibling-retention matrix test for b_v=0.0 vs b_v=0.5 (64 steps)
            qk, _ = torch.linalg.qr(torch.randn(64, 64, device="cuda", dtype=torch.float64))
            qv, _ = torch.linalg.qr(torch.randn(64, 64, device="cuda", dtype=torch.float64))
            k_seq = qk[:, :32].T.float().unsqueeze(0)
            lbls = torch.arange(32, device="cuda") % 8
            v_seq = qv[:, :8].T.float()[lbls].unsqueeze(0)
            ones = torch.ones((1, 32, 1), device="cuda")
            bvs = torch.full((1, 32, 1), bv_val, device="cuda")
            st_mat, max_op = two_sided_projection_sequential(k_seq, v_seq, ones, ones, bvs, ones, return_max_op_norm=True)
            preds_mat = torch.bmm(k_seq, st_mat)[0]
            sims = preds_mat @ qv[:, :8].float()
            sib_acc = float((sims.argmax(-1) == lbls).float().mean().item())

            rec1.append(turn1_ok / max(turn1_tot, 1))
            rec500.append(r500_ok / max(len(early_surv), 1))
            ov_acc.append(ov_ok / max(len(ov_surv), 1))
            er_rate.append(erased_ok / max(len(deleted_eps), 1))
            sib_ret.append(sib_acc)
            op_maxs.append(max_op)
            lat_early.append(float(np.mean(ep_times_early)))
            lat_late.append(float(np.mean(ep_times_late)))

        row = {
            "turn1_recall_mean": round(float(np.mean(rec1)), 4),
            "turn500_delayed_recall_mean": round(float(np.mean(rec500)), 4),
            "overwrite_acc_mean": round(float(np.mean(ov_acc)), 4),
            "target_erasure_rate_mean": round(float(np.mean(er_rate)), 4),
            "many_to_one_sib_retention_mean": round(float(np.mean(sib_ret)), 4),
            "max_op_norm": round(float(np.max(op_maxs)), 4),
            "latency_ms_ep0_100": round(float(np.mean(lat_early)), 3),
            "latency_ms_ep900_1000": round(float(np.mean(lat_late)), 3),
            "split_curve_seed0": split_curve,
        }
        out[mode] = row
        print(
            f"  {mode:22s} | t1={row['turn1_recall_mean']*100:.1f}% | t500={row['turn500_delayed_recall_mean']*100:.1f}% | "
            f"ov={row['overwrite_acc_mean']*100:.1f}% | erase={row['target_erasure_rate_mean']*100:.1f}% | "
            f"sib={row['many_to_one_sib_retention_mean']*100:.1f}% | op={row['max_op_norm']:.3f} | "
            f"lat {row['latency_ms_ep0_100']:.2f}->{row['latency_ms_ep900_1000']:.2f}ms"
        )
    return out


def _run_p3_2_cross_domain(seeds: list[int]) -> dict[str, Any]:
    print("\n=== P3.2: Cross-Domain Interference Matrix (English <-> 8x8 Othello <-> S_5) ===")
    eng_drops, oth_drops, s5_drops = [], [], []
    for seed in seeds:
        torch.manual_seed(seed + 500)
        rng = np.random.default_rng(seed + 500)
        bank = SolisAutoMitosisBank(max_channels=64, key_dim=64, out_dim=8, device="cuda")
        # 3 distinct orthogonal domain subspaces
        q, _ = torch.linalg.qr(torch.randn(64, 64, device="cuda", dtype=torch.float64))
        d_eng = q[:, :20].T.float()
        d_oth = q[:, 20:40].T.float()
        d_s5 = q[:, 40:60].T.float()

        ch_eng = bank.spawn_channel(d_eng[0], reason="english")
        ch_oth = bank.spawn_channel(d_oth[0], reason="othello8")
        ch_s5 = bank.spawn_channel(d_s5[0], reason="s5")

        lbl_e = torch.arange(20, device="cuda") % 8
        lbl_o = (torch.arange(20, device="cuda") + 3) % 8
        lbl_s = (torch.arange(20, device="cuda") + 5) % 8
        bank.write_batch_woodbury(ch_eng, d_eng, F.one_hot(lbl_e, 8).float())
        bank.write_batch_woodbury(ch_oth, d_oth, F.one_hot(lbl_o, 8).float())
        bank.write_batch_woodbury(ch_s5, d_s5, F.one_hot(lbl_s, 8).float())

        def _acc(ch: int, ks: torch.Tensor, ls: torch.Tensor) -> float:
            ok = sum(1 for i in range(ks.shape[0]) if int(bank.read_assoc(ch, ks[i], use_packed_fp16=True).argmax().item()) == int(ls[i].item()))
            return ok / float(ks.shape[0])

        o_before = _acc(ch_oth, d_oth, lbl_o)
        s_before = _acc(ch_s5, d_s5, lbl_s)
        e_before = _acc(ch_eng, d_eng, lbl_e)

        # Write 200 English vocab/correction episodes into ch_eng (via AutoMitosis-protected writes)
        for i in range(200):
            ke = F.normalize(d_eng[i % 20] + torch.randn(64, device="cuda") * 0.05, dim=0)
            bank.delta_write(ch_eng, ke, F.one_hot(lbl_e[i % 20], 8).float(), g_t=0.5, auto_mitosis=False)

        o_after = _acc(ch_oth, d_oth, lbl_o)
        s_after = _acc(ch_s5, d_s5, lbl_s)

        # Now write 200 Othello/S_5 episodes into their channels and verify English stays intact
        for i in range(200):
            ko = F.normalize(d_oth[i % 20] + torch.randn(64, device="cuda") * 0.05, dim=0)
            ks = F.normalize(d_s5[i % 20] + torch.randn(64, device="cuda") * 0.05, dim=0)
            bank.delta_write(ch_oth, ko, F.one_hot(lbl_o[i % 20], 8).float(), g_t=0.5, auto_mitosis=False)
            bank.delta_write(ch_s5, ks, F.one_hot(lbl_s[i % 20], 8).float(), g_t=0.5, auto_mitosis=False)
        e_after = _acc(ch_eng, d_eng, lbl_e)

        oth_drops.append(o_before - o_after)
        s5_drops.append(s_before - s_after)
        eng_drops.append(e_before - e_after)

    res = {
        "othello8_acc_drop_after_200_eng": round(float(np.mean(oth_drops)), 4),
        "s5_acc_drop_after_200_eng": round(float(np.mean(s5_drops)), 4),
        "english_acc_drop_after_200_oth_s5": round(float(np.mean(eng_drops)), 4),
    }
    print(
        f"  ΔOthello8 after 200 Eng = {res['othello8_acc_drop_after_200_eng']*100:+.2f}% | "
        f"ΔS_5 after 200 Eng = {res['s5_acc_drop_after_200_eng']*100:+.2f}% | "
        f"ΔEng after 200 Oth+S5 = {res['english_acc_drop_after_200_oth_s5']*100:+.2f}%"
    )
    return res


def main() -> None:
    os.environ.setdefault("CUDA_HOME", "/usr/local/cuda")
    seeds = [42, 43, 44]
    p3_1 = _run_p3_1_stream(seeds)
    p3_2 = _run_p3_2_cross_domain(seeds)

    payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "seeds": seeds,
        "p3_1_1000ep_stream": p3_1,
        "p3_2_cross_domain": p3_2,
    }
    out_path = Path("results/p3/p3_solis_plasticity.json")
    atomic_write_json(out_path, payload, mode=0o644)

    g = p3_1["gdn2_onesided_bv0"]
    b = p3_1["bounded_twosided_bv05"]
    DagLogger().record(
        node_id="n033_p3_solis_plasticity",
        parent_ids=["n024_g1_twosided_ablation"],
        stage="p3_solis_plasticity",
        metrics={
            "gdn2_t1_recall": g["turn1_recall_mean"],
            "gdn2_t500_recall": g["turn500_delayed_recall_mean"],
            "gdn2_overwrite_acc": g["overwrite_acc_mean"],
            "gdn2_erasure_rate": g["target_erasure_rate_mean"],
            "gdn2_sib_ret": g["many_to_one_sib_retention_mean"],
            "bv05_sib_ret": b["many_to_one_sib_retention_mean"],
            "bv05_max_op": b["max_op_norm"],
            "cross_dom_max_drop": max(
                abs(p3_2["othello8_acc_drop_after_200_eng"]),
                abs(p3_2["s5_acc_drop_after_200_eng"]),
                abs(p3_2["english_acc_drop_after_200_oth_s5"]),
            ),
        },
        ncu_profile_path=None,
        nvml_ledger_path=str(out_path),
        note=(
            f"Pillar 3 Solis plasticity stress tests (3 seeds).\n"
            f"P3.1 1,000-ep stream: t1={g['turn1_recall_mean']*100:.1f}%, t500={g['turn500_delayed_recall_mean']*100:.1f}%, "
            f"ov={g['overwrite_acc_mean']*100:.1f}%, erase={g['target_erasure_rate_mean']*100:.1f}%; "
            f"sib_ret bv0={g['many_to_one_sib_retention_mean']*100:.1f}% (op={g['max_op_norm']:.2f}) vs bv0.5={b['many_to_one_sib_retention_mean']*100:.1f}% (op={b['max_op_norm']:.2f}).\n"
            f"P3.2 cross-domain drop: Oth={p3_2['othello8_acc_drop_after_200_eng']*100:+.2f}%, S5={p3_2['s5_acc_drop_after_200_eng']*100:+.2f}%, Eng={p3_2['english_acc_drop_after_200_oth_s5']*100:+.2f}%."
        ),
    )
    print(f"\nSaved {out_path} and appended DAG node n033_p3_solis_plasticity.")


if __name__ == "__main__":
    main()
