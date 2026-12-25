"""Gate 1 Solis Trials: GDN-2 Chunkwise WY, MoM+MoRAM 1,024-ch routing, & AlphaEdit rank-guard."""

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

from helion.dag import DagLogger
from helion.io_utils import atomic_write_json
from helion.solis_bank import SolisAutoMitosisBank
from helion.solis_upgrades import MoRAMBank, gdn2_chunkwise_wy, gdn2_sequential, rank_guarded_forget


def _bench_gdn2_wy(seeds: list[int]) -> dict[str, Any]:
    print("=== G1-Solis A: GDN-2 / KDA Decoupled Erase & Write + Chunkwise WY (C=64) ===")
    b_sz, t_len, d_k, d_v = 16, 512, 64, 64
    errs, speedups, recall_gdn2, recall_plain = [], [], [], []
    for seed in seeds:
        torch.manual_seed(seed)
        k = F.normalize(torch.randn(b_sz, t_len, d_k, device="cuda", dtype=torch.float32), dim=-1)
        v = torch.randn(b_sz, t_len, d_v, device="cuda", dtype=torch.float32)
        alpha = torch.full((b_sz, t_len, 1), 0.995, device="cuda", dtype=torch.float32)
        b_erase = torch.sigmoid(torch.randn(b_sz, t_len, 1, device="cuda", dtype=torch.float32) * 0.5)
        w_write = torch.sigmoid(torch.randn(b_sz, t_len, 1, device="cuda", dtype=torch.float32) * 0.5 + 0.5)

        # Warmup
        _ = gdn2_chunkwise_wy(k, v, alpha, b_erase, w_write, chunk_size=64)
        torch.cuda.synchronize()

        t0 = time.perf_counter()
        s_seq = gdn2_sequential(k, v, alpha, b_erase, w_write)
        torch.cuda.synchronize()
        seq_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        s_wy = gdn2_chunkwise_wy(k, v, alpha, b_erase, w_write, chunk_size=64)
        torch.cuda.synchronize()
        wy_ms = (time.perf_counter() - t1) * 1000.0

        err = float((s_seq - s_wy).abs().max().item())
        errs.append(err)
        speedups.append(seq_ms / max(wy_ms, 1e-6))

        # Long-horizon associative recall: write 32 orthonormal facts early, then 224 distractor tokens
        q, _ = torch.linalg.qr(torch.randn(d_k, d_k, device="cuda", dtype=torch.float64))
        basis = q.to(torch.float32)
        k_facts = basis[:32].unsqueeze(0).expand(b_sz, -1, -1)
        v_facts = torch.randn(b_sz, 32, d_v, device="cuda")
        k_dist = basis[32:].unsqueeze(0).repeat(b_sz, 7, 1)  # 224 orthogonal distractors
        v_dist = torch.randn(b_sz, 224, d_v, device="cuda")
        k_all = torch.cat([k_facts, k_dist], dim=1)
        v_all = torch.cat([v_facts, v_dist], dim=1)
        # GDN-2: high write/erase on facts, lower write/erase & slow decay on distractors
        a_g = torch.ones((b_sz, 256, 1), device="cuda") * 0.999
        b_g = torch.cat([torch.ones((b_sz, 32, 1), device="cuda"), torch.full((b_sz, 224, 1), 0.1, device="cuda")], dim=1)
        w_g = torch.cat([torch.ones((b_sz, 32, 1), device="cuda"), torch.full((b_sz, 224, 1), 0.1, device="cuda")], dim=1)
        s_g = gdn2_chunkwise_wy(k_all, v_all, a_g, b_g, w_g, chunk_size=64)
        pred_g = torch.bmm(k_facts, s_g)
        cos_g = float(F.cosine_similarity(pred_g.reshape(-1, d_v), v_facts.reshape(-1, d_v), dim=-1).mean().item())
        recall_gdn2.append(cos_g)

        # Plain DeltaNet (coupled b=w=1.0, alpha=0.985 uncoupled decay)
        a_p = torch.ones((b_sz, 256, 1), device="cuda") * 0.985
        b_p = torch.ones((b_sz, 256, 1), device="cuda")
        w_p = torch.ones((b_sz, 256, 1), device="cuda")
        s_p = gdn2_chunkwise_wy(k_all, v_all, a_p, b_p, w_p, chunk_size=64)
        pred_p = torch.bmm(k_facts, s_p)
        cos_p = float(F.cosine_similarity(pred_p.reshape(-1, d_v), v_facts.reshape(-1, d_v), dim=-1).mean().item())
        recall_plain.append(cos_p)

    res = {
        "max_abs_err_vs_seq": float(np.max(errs)),
        "wy_speedup_mean": float(np.mean(speedups)),
        "recall_cos_gdn2_mean": float(np.mean(recall_gdn2)),
        "recall_cos_plain_mean": float(np.mean(recall_plain)),
    }
    print(
        f"  WY C=64 parity max_err={res['max_abs_err_vs_seq']:.2e} | "
        f"speedup={res['wy_speedup_mean']:.2f}x over seq | "
        f"long-horizon recall cos: GDN-2={res['recall_cos_gdn2_mean']:.4f} vs plain={res['recall_cos_plain_mean']:.4f}"
    )
    return res


def _bench_moram_1024(seeds: list[int]) -> dict[str, Any]:
    print("\n=== G1-Solis B: MoM + MoRAM Sparse Routing (1,024 ch, 128 KiB table, 384-ch L2 LRU) ===")
    total_ch = 1024
    k_per_ch = 8
    per_seed = []
    for seed in seeds:
        torch.manual_seed(seed)
        np.random.seed(seed)
        bank = MoRAMBank(total_channels=total_ch, key_dim=64, out_dim=8, l2_hot_capacity=384, device="cuda")
        cents = F.normalize(torch.randn(total_ch, 64, device="cuda"), dim=-1)
        all_keys, all_lbls = [], []
        for ch in range(total_ch):
            ks = F.normalize(cents[ch].unsqueeze(0) + torch.randn(k_per_ch, 64, device="cuda") * 0.25, dim=-1)
            lb = torch.randint(0, 8, (k_per_ch,), device="cuda")
            bank.populate_channel(ch, cents[ch], ks, F.one_hot(lb, 8).to(torch.float32))
            all_keys.append(ks[0])
            all_lbls.append(int(lb[0].item()))

        # Recall & Zipfian access pattern (realistic Discord/topic skew)
        rng = np.random.default_rng(seed)
        ranks = np.arange(1, total_ch + 1, dtype=np.float64)
        probs = (ranks ** -1.1)
        probs /= probs.sum()
        order = rng.permutation(total_ch)
        zipf_chs = order[rng.choice(total_ch, size=1000, p=probs)]

        bank.reset_cache_stats()
        t0 = time.perf_counter()
        correct = 0
        route_top1 = 0
        for ch in zipf_chs:
            pred_v, pred_ch = bank.read_with_lru(cents[int(ch)], k_top=1)
            if pred_ch == int(ch):
                route_top1 += 1
            pred_lbl = int(bank.read_with_lru(all_keys[int(ch)], k_top=1)[0].argmax().item())
            if pred_lbl == all_lbls[int(ch)]:
                correct += 1
        torch.cuda.synchronize()
        route_us = ((time.perf_counter() - t0) * 1e6) / 2000.0
        zipf_hit_rate = bank.l2_hits / max(bank.l2_hits + bank.l2_misses, 1)

        # Uniform access control
        bank.reset_cache_stats()
        unif_chs = rng.integers(0, total_ch, size=1000)
        for ch in unif_chs:
            bank.read_with_lru(cents[int(ch)], k_top=1)
        unif_hit_rate = bank.l2_hits / max(bank.l2_hits + bank.l2_misses, 1)

        per_seed.append({
            "centroid_table_bytes": bank.centroid_table_bytes,
            "route_top1_acc": route_top1 / 1000.0,
            "recall_acc": correct / 1000.0,
            "route_us_per_query": route_us,
            "zipf_l2_hit_rate": zipf_hit_rate,
            "uniform_l2_hit_rate": unif_hit_rate,
        })

    agg = {
        "total_channels": total_ch,
        "l2_hot_capacity": 384,
        "centroid_table_bytes": per_seed[0]["centroid_table_bytes"],
        "route_top1_mean": float(np.mean([r["route_top1_acc"] for r in per_seed])),
        "recall_acc_mean": float(np.mean([r["recall_acc"] for r in per_seed])),
        "route_us_mean": float(np.mean([r["route_us_per_query"] for r in per_seed])),
        "zipf_l2_hit_rate_mean": float(np.mean([r["zipf_l2_hit_rate"] for r in per_seed])),
        "uniform_l2_hit_rate_mean": float(np.mean([r["uniform_l2_hit_rate"] for r in per_seed])),
    }
    print(
        f"  table={agg['centroid_table_bytes']//1024} KiB | top1={agg['route_top1_mean']*100:.2f}% | "
        f"recall={agg['recall_acc_mean']*100:.2f}% | route={agg['route_us_mean']:.1f} us/q | "
        f"L2 LRU hit: Zipf={agg['zipf_l2_hit_rate_mean']*100:.1f}%, Uniform={agg['uniform_l2_hit_rate_mean']*100:.1f}%"
    )
    return agg


def _bench_alphaedit_rank_guard(seeds: list[int]) -> dict[str, Any]:
    print("\n=== G1-Solis C: AlphaEdit FP64 Rank-Guarded Nullspace Pre-Split ===")
    records = []
    for n_keep in (48, 56, 62, 64):
        unguarded_fails = 0
        guarded_splits = 0
        guarded_ok = 0
        guarded_drifts = []
        for seed in seeds:
            torch.manual_seed(seed + n_keep)
            q, _ = torch.linalg.qr(torch.randn(64, 64, device="cuda", dtype=torch.float64))
            k_keep = q[:, :n_keep].T.to(torch.float32)
            v_keep = torch.randn(n_keep, 8, device="cuda")
            k_bad = q[:, n_keep].to(torch.float32) if n_keep < 64 else q[:, 0].to(torch.float32)
            v_true = torch.randn(8, device="cuda")

            bank_u = SolisAutoMitosisBank(max_channels=8, device="cuda")
            bank_u.spawn_channel(k_keep[0], reason="base")
            bank_u.write_batch_woodbury(0, k_keep, v_keep)
            try:
                st = bank_u.rectify_oblique_nullspace(0, k_bad, v_true, k_keep)
                if st["target_err_after_fp64"] > 1e-3 or st["keep_drift_fp64_max"] > 1e-3:
                    unguarded_fails += 1
            except RuntimeError:
                unguarded_fails += 1

            bank_g = SolisAutoMitosisBank(max_channels=8, device="cuda")
            bank_g.spawn_channel(k_keep[0], reason="base")
            bank_g.write_batch_woodbury(0, k_keep, v_keep)
            res = rank_guarded_forget(bank_g, 0, k_bad, v_true, k_keep, rank_guard_ratio=0.85)
            if res["did_split"]:
                guarded_splits += 1
            if res["target_err_after_fp64"] < 1e-5 and res["keep_drift_fp64_max"] < 1e-5:
                guarded_ok += 1
            guarded_drifts.append(res["keep_drift_fp64_max"])

        rec = {
            "n_keep": n_keep,
            "unguarded_fail_rate": unguarded_fails / len(seeds),
            "guarded_split_rate": guarded_splits / len(seeds),
            "guarded_success_rate": guarded_ok / len(seeds),
            "guarded_max_drift_fp64": float(np.max(guarded_drifts)),
        }
        records.append(rec)
        print(
            f"  n_keep={n_keep:2d}/64 | unguarded_fail={rec['unguarded_fail_rate']*100:5.1f}% | "
            f"guarded_split={rec['guarded_split_rate']*100:5.1f}% | "
            f"guarded_ok={rec['guarded_success_rate']*100:5.1f}% | drift={rec['guarded_max_drift_fp64']:.2e}"
        )
    return {"records": records}


def main() -> None:
    os.environ.setdefault("CUDA_HOME", "/usr/local/cuda")
    seeds = [42, 43, 44]
    res_gdn2 = _bench_gdn2_wy(seeds)
    res_moram = _bench_moram_1024(seeds)
    res_ae = _bench_alphaedit_rank_guard(seeds)

    payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "seeds": seeds,
        "gdn2_wy": res_gdn2,
        "moram_1024": res_moram,
        "alphaedit_rank_guard": res_ae,
    }
    out_path = Path("results/g1/g1_solis_trials.json")
    atomic_write_json(out_path, payload, mode=0o644)

    n64 = next(r for r in res_ae["records"] if r["n_keep"] == 64)
    DagLogger().record(
        node_id="n011_g1_solis_trials",
        parent_ids=["n005_f2_mitosis"],
        stage="g1_solis_trials",
        metrics={
            "gdn2_wy_max_err": res_gdn2["max_abs_err_vs_seq"],
            "gdn2_wy_speedup": round(res_gdn2["wy_speedup_mean"], 2),
            "gdn2_recall_cos": round(res_gdn2["recall_cos_gdn2_mean"], 4),
            "plain_dn_recall_cos": round(res_gdn2["recall_cos_plain_mean"], 4),
            "moram_1024_table_bytes": res_moram["centroid_table_bytes"],
            "moram_1024_recall": round(res_moram["recall_acc_mean"], 4),
            "moram_zipf_l2_hit": round(res_moram["zipf_l2_hit_rate_mean"], 4),
            "ae_n64_unguarded_fail": n64["unguarded_fail_rate"],
            "ae_n64_guarded_ok": n64["guarded_success_rate"],
        },
        ncu_profile_path=None,
        nvml_ledger_path=str(out_path),
        note=(
            f"G1 Solis trials: GDN-2 WY C=64 err={res_gdn2['max_abs_err_vs_seq']:.2e}, speedup={res_gdn2['wy_speedup_mean']:.1f}x, recall={res_gdn2['recall_cos_gdn2_mean']:.3f} vs plain {res_gdn2['recall_cos_plain_mean']:.3f}.\n"
            f"MoRAM 1,024-ch (128 KiB table, 384-ch L2 LRU): recall={res_moram['recall_acc_mean']*100:.1f}%, Zipf L2 hit={res_moram['zipf_l2_hit_rate_mean']*100:.1f}%.\n"
            f"AlphaEdit rank-guard @ n_keep=64/64: unguarded fail={n64['unguarded_fail_rate']*100:.0f}%, guarded ok={n64['guarded_success_rate']*100:.0f}%."
        ),
    )
    print(f"\nSaved {out_path} and appended DAG node n011_g1_solis_trials.")


if __name__ == "__main__":
    main()
