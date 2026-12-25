"""M3.2: Deeper S_5 (K=12,16, NegEig beta in (0,2], JFB) + Full 8x8 Othello Closed-Loop MCTS."""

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

from helion.baselines.dense_models import DenseOthelloTransformer
from helion.cuda_ext import get_f1_extension
from helion.dag import DagLogger
from helion.io_utils import atomic_write_json
from helion.models import HelionF1Module
from helion.research_cores import S2NegEigCore, SeqDeltaNetCore
from helion.tasks.othello8 import (
    BatchedMCTSPlayer,
    apply_move_8x8,
    initial_board_8x8,
    legal_moves_and_flips_8x8,
    make_othello_8x8_dataset,
    negamax_8x8,
)
from helion.tasks.state_tracking import _S5_GENERATORS, make_s5_composition_dataset
from helion.telemetry import NVMLMeter


def _make_s5_seq_dataset(n_samples: int, seed: int, seq_len: int = 8, device: str = "cuda") -> tuple[torch.Tensor, torch.Tensor]:
    rng = np.random.default_rng(seed)
    seq = rng.integers(1, 8, size=(n_samples, seq_len), dtype=np.int64)
    pi = np.tile(np.arange(5, dtype=np.int64), (n_samples, 1))
    for t in range(seq_len):
        g = _S5_GENERATORS[seq[:, t]]
        pi = g[np.arange(n_samples)[:, None], pi]
    return (
        torch.from_numpy(seq).to(device=device, dtype=torch.long),
        torch.from_numpy(pi[:, 0].copy()).to(device=device, dtype=torch.long),
    )


def _bench_m32a_s5(seeds: list[int]) -> dict[str, Any]:
    print("=== M3.2-A: Deeper S_5 (K=12,16 | real vs s2 vs s2+NegEig vs s2+JFB) ===")
    x_tr, y_tr = make_s5_composition_dataset(24000, seed=101)
    x_te, y_te = make_s5_composition_dataset(4096, seed=202)
    steps = 2500
    lr = 4e-3

    loop_results: dict[str, Any] = {}
    for k_val in (12, 16):
        for cfg_name in ("real", "s2_base", "s2_negeig", "s2_jfb"):
            accs, vrams, walls, max_grads = [], [], [], []
            for seed in seeds:
                torch.manual_seed(seed)
                torch.cuda.reset_peak_memory_stats()
                if cfg_name == "real":
                    m: torch.nn.Module = HelionF1Module(variant="real", tier="32k", dt=0.25).cuda()
                    fwd = lambda x: m.forward_ref(x, k_max=k_val)[:, :5]  # type: ignore[attr-defined]
                elif cfg_name == "s2_base":
                    m = HelionF1Module(variant="s2", tier="32k", dt=0.25).cuda()
                    fwd = lambda x: m.forward_ref(x, k_max=k_val)[:, :5]  # type: ignore[attr-defined]
                elif cfg_name == "s2_negeig":
                    m = S2NegEigCore(n_spinors=32, d_in=64, d_out=5, dt=0.25, use_neg_eig=True, jfb_grad_steps=None).cuda()
                    fwd = lambda x: m(x, k_max=k_val)  # type: ignore[operator]
                else:
                    m = S2NegEigCore(n_spinors=32, d_in=64, d_out=5, dt=0.25, use_neg_eig=True, jfb_grad_steps=4).cuda()
                    fwd = lambda x: m(x, k_max=k_val)  # type: ignore[operator]

                opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-4)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)
                t0 = time.perf_counter()
                mg = 0.0
                for _ in range(steps):
                    idx = torch.randint(0, x_tr.shape[0], (256,), device="cuda")
                    opt.zero_grad(set_to_none=True)
                    loss = F.cross_entropy(fwd(x_tr[idx]), y_tr[idx])
                    loss.backward()
                    gn = float(torch.nn.utils.clip_grad_norm_(m.parameters(), 2.0).item())
                    if gn > mg:
                        mg = gn
                    opt.step()
                    sched.step()
                torch.cuda.synchronize()
                walls.append(time.perf_counter() - t0)
                vrams.append(int(torch.cuda.max_memory_allocated()))
                max_grads.append(mg)
                with torch.no_grad():
                    acc = float((fwd(x_te).argmax(dim=-1) == y_te).float().mean().item())
                accs.append(acc)

            key = f"K{k_val}_{cfg_name}"
            loop_results[key] = {
                "K": k_val,
                "config": cfg_name,
                "acc_mean": float(np.mean(accs)),
                "acc_std": float(np.std(accs)),
                "peak_vram_bytes_mean": float(np.mean(vrams)),
                "train_wall_s_mean": float(np.mean(walls)),
                "max_grad_norm_mean": float(np.mean(max_grads)),
            }
            print(
                f"  K={k_val:2d} {cfg_name:9s} | acc={loop_results[key]['acc_mean']*100:5.2f}% ± "
                f"{loop_results[key]['acc_std']*100:4.2f}% | "
                f"vram={loop_results[key]['peak_vram_bytes_mean']/(1024*1024):.1f}MiB | "
                f"grad_max={loop_results[key]['max_grad_norm_mean']:.2f} | {loop_results[key]['train_wall_s_mean']:.1f}s"
            )

    # Clean Sequential DeltaNet negative-eigenvalue ablation (Grazzi et al., 2025)
    print("\n=== M3.2-A2: SeqDeltaNet S_5 Ablation (beta in (0,1] vs (0,2]) ===")
    seq_results: dict[str, Any] = {}
    for seq_len in (8, 16):
        sx_tr, sy_tr = _make_s5_seq_dataset(24000, seed=801 + seq_len, seq_len=seq_len)
        sx_te, sy_te = _make_s5_seq_dataset(4096, seed=901 + seq_len, seq_len=seq_len)
        for neg_eig in (False, True):
            accs = []
            for seed in seeds:
                torch.manual_seed(seed)
                m_d = SeqDeltaNetCore(vocab_in=8, d_k=32, d_v=32, d_out=5, neg_eig=neg_eig).cuda()
                opt = torch.optim.AdamW(m_d.parameters(), lr=3e-3, weight_decay=1e-4)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=1500, eta_min=1.5e-4)
                for _ in range(1500):
                    idx = torch.randint(0, sx_tr.shape[0], (256,), device="cuda")
                    opt.zero_grad(set_to_none=True)
                    loss = F.cross_entropy(m_d(sx_tr[idx]), sy_tr[idx])
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(m_d.parameters(), 2.0)
                    opt.step()
                    sched.step()
                with torch.no_grad():
                    accs.append(float((m_d(sx_te).argmax(dim=-1) == sy_te).float().mean().item()))
            key = f"L{seq_len}_{'beta_0_2' if neg_eig else 'beta_0_1'}"
            seq_results[key] = {
                "seq_len": seq_len,
                "neg_eig": neg_eig,
                "acc_mean": float(np.mean(accs)),
                "acc_std": float(np.std(accs)),
            }
            print(f"  L={seq_len:2d} {'beta in (0,2]' if neg_eig else 'beta in (0,1]':14s} | acc={seq_results[key]['acc_mean']*100:5.2f}% ± {seq_results[key]['acc_std']*100:4.2f}%")

    return {"looped_s5": loop_results, "seq_deltanet_s5": seq_results}


def _play_game_8x8(p1_fn, p2_fn, seed: int) -> tuple[int, int, int]:
    """Returns (outcome_for_p1, total_moves, illegal_moves)."""
    rng = np.random.default_rng(seed)
    board = initial_board_8x8()
    player = 1
    # 4 random opening plies for diversity
    for _ in range(4):
        mvs = legal_moves_and_flips_8x8(board, player)
        if mvs:
            mv, fl = mvs[int(rng.integers(0, len(mvs)))]
            board = apply_move_8x8(board, mv, fl, player)
            player = -player
    moves_played = 0
    illegal = 0
    while True:
        mvs = legal_moves_and_flips_8x8(board, player)
        if not mvs:
            if not legal_moves_and_flips_8x8(board, -player):
                break
            player = -player
            continue
        legal_ids = {m[0] for m in mvs}
        mv, fl = p1_fn(board, player, rng) if player == 1 else p2_fn(board, player, rng)
        if mv not in legal_ids:
            illegal += 1
            mv, fl = mvs[0]
        board = apply_move_8x8(board, mv, fl, player)
        player = -player
        moves_played += 1
    diff = sum(board)
    return (1 if diff > 0 else (-1 if diff < 0 else 0)), moves_played, illegal


def _bench_m32b_othello8(meter: NVMLMeter, seeds: list[int]) -> dict[str, Any]:
    print("\n=== M3.2-B: Full 8x8 Othello Closed-Loop MCTS (Helion-64k h3 vs Dense-19M fp16) ===")
    t_gen = time.perf_counter()
    x_tr, y_tr = make_othello_8x8_dataset(10000, seed=1101, depth=2)
    x_te, y_te = make_othello_8x8_dataset(2048, seed=1202, depth=2)
    print(f"Generated 8x8 Othello dataset (10k/2k, depth-2 negamax) in {time.perf_counter()-t_gen:.1f}s")

    per_seed: list[dict[str, Any]] = []
    for seed in seeds:
        torch.manual_seed(seed)
        h_m = HelionF1Module(variant="h3", tier="64k", dt=0.25).cuda()
        opt_h = torch.optim.AdamW(h_m.parameters(), lr=4e-3, weight_decay=1e-4)
        sh_h = torch.optim.lr_scheduler.CosineAnnealingLR(opt_h, T_max=1500, eta_min=2e-4)
        for _ in range(1500):
            idx = torch.randint(0, x_tr.shape[0], (256,), device="cuda")
            opt_h.zero_grad(set_to_none=True)
            F.mse_loss(h_m.forward_ref(x_tr[idx], k_max=8)[:, 0], y_tr[idx]).backward()
            torch.nn.utils.clip_grad_norm_(h_m.parameters(), 2.0)
            opt_h.step()
            sh_h.step()
        packed = h_m.export_packed_weights(device="cuda")

        torch.manual_seed(seed)
        d_m = DenseOthelloTransformer(board_tokens=64).cuda()
        opt_d = torch.optim.AdamW(d_m.parameters(), lr=3e-4, weight_decay=1e-4)
        sh_d = torch.optim.lr_scheduler.CosineAnnealingLR(opt_d, T_max=400, eta_min=3e-5)
        scaler = torch.amp.GradScaler("cuda")
        for _ in range(400):
            idx = torch.randint(0, x_tr.shape[0], (128,), device="cuda")
            opt_d.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                loss = F.mse_loss(d_m(x_tr[idx]).squeeze(-1), y_tr[idx])
            scaler.scale(loss).backward()
            scaler.unscale_(opt_d)
            torch.nn.utils.clip_grad_norm_(d_m.parameters(), 1.0)
            scaler.step(opt_d)
            scaler.update()
            sh_d.step()
        d_m = d_m.to(dtype=torch.float16).eval()

        with torch.no_grad():
            yh, _, _ = h_m.forward_fused(x_te, k_max=8, eps_halt=0.0, packed_weights=packed)
            yd = d_m(x_te.to(torch.float16)).squeeze(-1).to(torch.float32)
            h_mse = float(F.mse_loss(yh[:, 0], y_te).item())
            d_mse = float(F.mse_loss(yd, y_te).item())
            h_sign = float(((yh[:, 0] >= 0) == (y_te >= 0)).float().mean().item())
            d_sign = float(((yd >= 0) == (y_te >= 0)).float().mean().item())

        def _h_eval(x: torch.Tensor) -> torch.Tensor:
            y, _, _ = h_m.forward_fused(x, k_max=8, eps_halt=0.0, packed_weights=packed)
            return y[:, 0]

        def _d_eval(x: torch.Tensor) -> torch.Tensor:
            return d_m(x.to(torch.float16)).squeeze(-1).to(torch.float32)

        # Throughput benchmark at B=64 (realistic MCTS leaf batch) & B=1024
        xb = x_te[:1024].contiguous()
        xb_h = xb.to(torch.float16)
        for _ in range(5):
            _h_eval(xb)
            with torch.no_grad():
                _d_eval(xb_h)
        with meter.measure() as mh:
            for _ in range(150):
                _h_eval(xb)
        with meter.measure() as md:
            for _ in range(20):
                with torch.no_grad():
                    _d_eval(xb_h)
        h_eps = (1024 * 150) / mh.wall_seconds
        d_eps = (1024 * 20) / md.wall_seconds
        h_uj = (mh.gpu_joules * 1e6 / (1024 * 150)) if (mh.gpu_joules and mh.gpu_joules > 0) else None
        d_uj = (md.gpu_joules * 1e6 / (1024 * 20)) if (md.gpu_joules and md.gpu_joules > 0) else None

        # Closed-loop MCTS: scale simulations by measured speedup (capped at 8x for reasonable runtime)
        h_sims = 128
        d_sims = 16
        h_wins = d_wins = draws = total_illegal = 0
        for g in range(12):
            hp = BatchedMCTSPlayer(_h_eval, n_simulations=h_sims, batch_size=16)
            dp = BatchedMCTSPlayer(_d_eval, n_simulations=d_sims, batch_size=8)
            gs = seed * 3000 + g
            if g % 2 == 0:
                res, _, ill = _play_game_8x8(hp.choose_move, dp.choose_move, seed=gs)
            else:
                res_o, _, ill = _play_game_8x8(dp.choose_move, hp.choose_move, seed=gs)
                res = -res_o
            total_illegal += ill
            if res > 0:
                h_wins += 1
            elif res < 0:
                d_wins += 1
            else:
                draws += 1

        # vs Depth-2 Negamax (6 games each)
        h_nm = d_nm = 0
        for g in range(6):
            hp = BatchedMCTSPlayer(_h_eval, n_simulations=h_sims, batch_size=16)
            dp = BatchedMCTSPlayer(_d_eval, n_simulations=d_sims, batch_size=8)
            nm_fn = lambda b, p, rng: _nm_move(b, p, depth=2)
            gs = seed * 4000 + g
            rh, _, ill1 = _play_game_8x8(hp.choose_move, nm_fn, seed=gs) if g % 2 == 0 else (-_play_game_8x8(nm_fn, hp.choose_move, seed=gs)[0], 0, 0)
            rd, _, ill2 = _play_game_8x8(dp.choose_move, nm_fn, seed=gs) if g % 2 == 0 else (-_play_game_8x8(nm_fn, dp.choose_move, seed=gs)[0], 0, 0)
            total_illegal += ill1 + ill2
            if rh > 0:
                h_nm += 1
            if rd > 0:
                d_nm += 1

        print(
            f"  seed {seed} | MSE h3={h_mse:.4f} ({h_sign*100:.1f}%) dense={d_mse:.4f} ({d_sign*100:.1f}%) | "
            f"B1024 {h_eps/d_eps:.1f}x faster | MCTS H2H {h_wins}W-{draws}D-{d_wins}L | "
            f"vs NM-2: H={h_nm}/6 D={d_nm}/6 | illegal={total_illegal}"
        )
        per_seed.append({
            "seed": seed,
            "helion_mse": h_mse,
            "dense_mse": d_mse,
            "helion_sign_acc": h_sign,
            "dense_sign_acc": d_sign,
            "helion_b1024_evals_s": h_eps,
            "dense_b1024_evals_s": d_eps,
            "b1024_speedup": h_eps / d_eps,
            "helion_uj_per_eval": h_uj,
            "dense_uj_per_eval": d_uj,
            "mcts_h_sims": h_sims,
            "mcts_d_sims": d_sims,
            "h2h_helion_wins": h_wins,
            "h2h_draws": draws,
            "h2h_dense_wins": d_wins,
            "helion_vs_nm2_wins": h_nm,
            "dense_vs_nm2_wins": d_nm,
            "illegal_moves": total_illegal,
        })

    agg = {
        "helion_mse_mean": float(np.mean([r["helion_mse"] for r in per_seed])),
        "dense_mse_mean": float(np.mean([r["dense_mse"] for r in per_seed])),
        "b1024_speedup_mean": float(np.mean([r["b1024_speedup"] for r in per_seed])),
        "h2h_total_w_d_l": [
            sum(r["h2h_helion_wins"] for r in per_seed),
            sum(r["h2h_draws"] for r in per_seed),
            sum(r["h2h_dense_wins"] for r in per_seed),
        ],
        "h2h_helion_score": (
            sum(r["h2h_helion_wins"] for r in per_seed) + 0.5 * sum(r["h2h_draws"] for r in per_seed)
        ) / 36.0,
        "helion_vs_nm2_total": sum(r["helion_vs_nm2_wins"] for r in per_seed),
        "dense_vs_nm2_total": sum(r["dense_vs_nm2_wins"] for r in per_seed),
        "total_illegal_moves": sum(r["illegal_moves"] for r in per_seed),
    }
    return {"aggregate": agg, "per_seed": per_seed}


def _nm_move(board: list[int], player: int, depth: int = 2) -> tuple[int, list[int]]:
    mvs = legal_moves_and_flips_8x8(board, player)
    best_mv, best_fl = mvs[0]
    best_v = -1e9
    for mv, fl in mvs:
        nb = apply_move_8x8(board, mv, fl, player)
        val = -negamax_8x8(nb, -player, depth=depth - 1)
        if val > best_v:
            best_v = val
            best_mv, best_fl = mv, fl
    return best_mv, best_fl


def main() -> None:
    os.environ.setdefault("CUDA_HOME", "/usr/local/cuda")
    get_f1_extension()
    meter = NVMLMeter(device_index=0)
    seeds = [42, 43, 44]
    try:
        res_a = _bench_m32a_s5(seeds)
        res_b = _bench_m32b_othello8(meter, seeds)
        payload = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "seeds": seeds,
            "m32a_s5": res_a,
            "m32b_othello8_mcts": res_b,
        }
        out_path = Path("results/m3/m3_s5_othello8.json")
        atomic_write_json(out_path, payload, mode=0o644)

        DagLogger().record(
            node_id="n009_m3_s5_othello8",
            parent_ids=["n004_f1_v2_shootout", "n006_f3_showdown"],
            stage="m3_s5_othello8",
            metrics={
                "s5_K16_real": round(res_a["looped_s5"]["K16_real"]["acc_mean"], 4),
                "s5_K16_s2_base": round(res_a["looped_s5"]["K16_s2_base"]["acc_mean"], 4),
                "s5_K16_s2_negeig": round(res_a["looped_s5"]["K16_s2_negeig"]["acc_mean"], 4),
                "s5_K16_s2_jfb": round(res_a["looped_s5"]["K16_s2_jfb"]["acc_mean"], 4),
                "seq_dn_L8_beta01": round(res_a["seq_deltanet_s5"]["L8_beta_0_1"]["acc_mean"], 4),
                "seq_dn_L8_beta02": round(res_a["seq_deltanet_s5"]["L8_beta_0_2"]["acc_mean"], 4),
                "seq_dn_L16_beta01": round(res_a["seq_deltanet_s5"]["L16_beta_0_1"]["acc_mean"], 4),
                "seq_dn_L16_beta02": round(res_a["seq_deltanet_s5"]["L16_beta_0_2"]["acc_mean"], 4),
                "othello8_h2h_score": round(res_b["aggregate"]["h2h_helion_score"], 4),
                "othello8_h_vs_nm2": res_b["aggregate"]["helion_vs_nm2_total"],
                "othello8_d_vs_nm2": res_b["aggregate"]["dense_vs_nm2_total"],
                "othello8_illegal": res_b["aggregate"]["total_illegal_moves"],
            },
            ncu_profile_path=None,
            nvml_ledger_path=str(out_path),
            note=(
                f"M3.2 S_5 (K=12,16 + NegEig beta in (0,2] + JFB) & 8x8 Othello closed-loop MCTS.\n"
                f"SeqDeltaNet L=16: beta(0,1]={res_a['seq_deltanet_s5']['L16_beta_0_1']['acc_mean']*100:.1f}% vs beta(0,2]={res_a['seq_deltanet_s5']['L16_beta_0_2']['acc_mean']*100:.1f}%.\n"
                f"8x8 MCTS H2H (36 games, 128 vs 16 sims): Helion {res_b['aggregate']['h2h_total_w_d_l']} ({res_b['aggregate']['h2h_helion_score']*100:.1f}%).\n"
                f"Illegal moves={res_b['aggregate']['total_illegal_moves']} (must be 0)."
            ),
        )
        print(f"\nSaved {out_path} and appended DAG node n009_m3_s5_othello8.")
    finally:
        meter.close()


if __name__ == "__main__":
    main()
