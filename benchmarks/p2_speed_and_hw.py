"""Pillar 2: Speed & SM_86 Hardware Optimization Suite.

Covers:
  - P2.1: Eager vs fused/compiled HelionSolisLM training throughput vs PlainCausalGPT SDPA
  - P2.2: Profile B=1 decode latency breakdown + O(1) recurrent step_b1 + CUDA-Graph B=1 decode
  - P2.3: Solis MoRAM channel-scaling L2 cliff sweep (k=4,8 across 64..1000 channels)
  - P2.4: W8A16 N_S=64 register-dequant SMEM-doubling kernel parity, regs, & throughput vs FP16 64k s2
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

from helion.cuda_ext import capture_ptxas_report, f1_forward, f1_w8a16_forward, query_w8a16_attrs
from helion.dag import DagLogger
from helion.discord_lab import HelionDiscordLab
from helion.english_lm import TinyBPETokenizer, build_english_lm, compile_helion_lm
from helion.io_utils import atomic_write_json
from helion.models import HelionF1Module
from helion.packing import W8A16_64K_D_IN, W8A16_64K_D_OUT, W8A16_64K_D_STATE, W8A16_64K_N_S, pack_weights_w8a16_64k
from helion.solis_upgrades import MoRAMBank


def _bench_p2_1_fusion() -> dict[str, Any]:
    print("=== P2.1: HelionSolisLM Fused/Compiled Training Throughput vs PlainCausalGPT ===")
    b_sz, seq_len = 64, 128
    tok_per_step = b_sz * seq_len
    n_iters = 40
    out: dict[str, Any] = {}
    for name, ck, do_compile in (
        ("s2_eager_fused_ops", "s2", False),
        ("s2_torch_compile", "s2", True),
        ("rg_lru_eager_fused_ops", "rg_lru", False),
        ("gpt_sdpa_eager", "gpt", False),
    ):
        torch.manual_seed(42)
        model = build_english_lm(512, ck, d_model=64, k_inner=2).cuda()
        run_m = compile_helion_lm(model) if do_compile else model
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
        x = torch.randint(0, 512, (b_sz, seq_len + 1), device="cuda")
        status = "ok"
        try:
            for _ in range(5):
                opt.zero_grad(set_to_none=True)
                lg = run_m(x[:, :-1])
                loss = F.cross_entropy(lg.reshape(-1, 512), x[:, 1:].reshape(-1))
                loss.backward()
                opt.step()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(n_iters):
                opt.zero_grad(set_to_none=True)
                lg = run_m(x[:, :-1])
                loss = F.cross_entropy(lg.reshape(-1, 512), x[:, 1:].reshape(-1))
                loss.backward()
                opt.step()
            torch.cuda.synchronize()
            wall_s = time.perf_counter() - t0
            tps = (n_iters * tok_per_step) / max(wall_s, 1e-6)
        except Exception as exc:
            status = f"fallback:{type(exc).__name__}"
            tps = 0.0
            wall_s = 0.0
        out[name] = {"tokens_per_sec": round(tps, 1), "wall_s": round(wall_s, 4), "status": status}
        print(f"  {name:24s} | {tps/1e3:8.1f}K tok/s | status={status}")
    return out


def _bench_p2_2_cudagraph_b1() -> dict[str, Any]:
    print("\n=== P2.2: B=1 Single-Stream Latency Breakdown & CUDA-Graph Decode ===")
    tok = TinyBPETokenizer.load("checkpoints/g2/tokenizer_bpe512.json") if Path("checkpoints/g2/tokenizer_bpe512.json").exists() else None
    model = build_english_lm(512, "s2", d_model=64, k_inner=2).cuda().eval()
    ckpt = Path("checkpoints/g2/s2_bpe512_seed42.pt")
    if ckpt.exists():
        model.load_state_dict(torch.load(ckpt, map_location="cuda", weights_only=True))
    lab = HelionDiscordLab(max_channels=64, device="cuda")
    if tok is not None:
        lab.attach_lm(model, tok)
        rng = np.random.default_rng(42)
        lab.fit_abstention(rng.normal(size=(32, 64)), rng.uniform(0.5, 2.0, size=32))
        prompt_str = "On the way, Mommy stopped at the store. She boug"
        prompt_ids = tok.encode(prompt_str)
    else:
        prompt_str = "hello world"
        prompt_ids = [1, 2, 3, 4, 5, 6]

    # 1. Profile existing naive generate() breakdown (recomputes [1, T] every token!)
    if tok is not None:
        t0 = time.perf_counter()
        for _ in range(50):
            _ = tok.encode(prompt_str)
        tok_ms = (time.perf_counter() - t0) * 1000.0 / 50.0

        for _ in range(3):
            lab.extract_lm_features(prompt_str)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(30):
            ft, ent = lab.extract_lm_features(prompt_str)
        torch.cuda.synchronize()
        feat_ms = (time.perf_counter() - t0) * 1000.0 / 30.0

        t0 = time.perf_counter()
        for _ in range(200):
            lab.abstention.should_abstain(ft, ent)
        gate_ms = (time.perf_counter() - t0) * 1000.0 / 200.0

        k_t = F.normalize(torch.from_numpy(ft.astype(np.float32)).cuda(), dim=0)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(100):
            lab.bank.route(k_t, update_context=False)
        torch.cuda.synchronize()
        route_ms = (time.perf_counter() - t0) * 1000.0 / 100.0
    else:
        tok_ms = feat_ms = gate_ms = route_ms = 0.0

    # Naive 48-token generate()
    for _ in range(3):
        model.generate(prompt_ids, max_new_tokens=48, temperature=0.7, rep_penalty=1.5)
    torch.cuda.synchronize()
    lats_naive = []
    for _ in range(10):
        t0 = time.perf_counter()
        model.generate(prompt_ids, max_new_tokens=48, temperature=0.7, rep_penalty=1.5)
        torch.cuda.synchronize()
        lats_naive.append((time.perf_counter() - t0) * 1000.0)
    naive_48_ms = float(np.mean(lats_naive))

    # 2. Check O(1) recurrent step_b1 numerical parity vs full forward
    test_ids = torch.tensor([prompt_ids[:16]], dtype=torch.long, device="cuda")
    with torch.no_grad():
        lg_full = model(test_ids)
        st = model.init_b1_state("cuda", torch.float32)
        for ti in range(test_ids.shape[1]):
            lg_step, _, st = model.step_b1(test_ids[0, ti : ti + 1], st)
        step_parity_err = float((lg_full[0, -1] - lg_step[0]).abs().max().item())

    # 3. Eager O(1) recurrent step_b1 timing (1 token & 48 tokens)
    tok_buf = torch.tensor([prompt_ids[-1]], dtype=torch.long, device="cuda")
    st_eager = model.init_b1_state("cuda", torch.float32)
    for _ in range(20):
        _, _, st_eager = model.step_b1(tok_buf, st_eager)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(200):
        lg_e, _, st_eager = model.step_b1(tok_buf, st_eager)
    torch.cuda.synchronize()
    eager_step_ms = (time.perf_counter() - t0) * 1000.0 / 200.0

    # 4. CUDA-Graph captured full B=1 decode step: step_b1 + Solis bank read + argmax
    s_in = torch.zeros((1, 64, 64), dtype=torch.float32, device="cuda")
    t_in = torch.tensor([prompt_ids[-1]], dtype=torch.long, device="cuda")
    s_out = torch.empty_like(s_in)
    lg_out = torch.empty((1, 512), dtype=torch.float32, device="cuda")
    solis_out = torch.empty((8,), dtype=torch.float32, device="cuda")
    nxt_out = torch.empty((1,), dtype=torch.long, device="cuda")
    bank_m0 = lab.bank.m_assoc[0]

    def _graph_step() -> None:
        lg_g, h_g, ns = model.step_b1(t_in, s_in)
        lg_out.copy_(lg_g)
        s_out.copy_(ns)
        # Include Solis bank matrix read inside the captured CUDA graph
        q_norm = F.normalize(h_g[0], dim=0)
        solis_out.copy_(q_norm @ bank_m0)
        nxt_out.copy_(lg_g[0].argmax().view(1))

    # Warmup on side stream before capture
    cap_stream = torch.cuda.Stream()
    cap_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(cap_stream):
        for _ in range(5):
            _graph_step()
    torch.cuda.current_stream().wait_stream(cap_stream)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=cap_stream):
        _graph_step()
    torch.cuda.synchronize()

    # Timed 48-token replay loop & single-step replay
    t0 = time.perf_counter()
    for _ in range(1000):
        g.replay()
    torch.cuda.synchronize()
    cg_step_ms = (time.perf_counter() - t0) * 1000.0 / 1000.0

    t0 = time.perf_counter()
    for _ in range(100):
        for _ in range(48):
            g.replay()
            s_in.copy_(s_out)
            t_in.copy_(nxt_out)
    torch.cuda.synchronize()
    cg_48_ms = (time.perf_counter() - t0) * 1000.0 / 100.0

    # Also measure bare CUDA-graph-chained 1-step copy overhead
    res = {
        "breakdown_ms": {
            "tokenize": round(tok_ms, 4),
            "extract_lm_features": round(feat_ms, 4),
            "conformal_gate": round(gate_ms, 4),
            "solis_route": round(route_ms, 4),
            "naive_generate_48tok": round(naive_48_ms, 3),
        },
        "step_b1_parity_max_err": round(step_parity_err, 6),
        "eager_step_b1_ms": round(eager_step_ms, 4),
        "eager_48tok_est_ms": round(eager_step_ms * 48.0, 3),
        "cudagraph_step_ms": round(cg_step_ms, 4),
        "cudagraph_48tok_with_copy_ms": round(cg_48_ms, 3),
        "cudagraph_toks_per_sec": round(48000.0 / max(cg_48_ms, 1e-6), 1),
        "speedup_48tok_vs_naive": round(naive_48_ms / max(cg_48_ms, 1e-6), 2),
    }
    print(f"  Breakdown: tok={tok_ms:.3f}ms feat={feat_ms:.3f}ms gate={gate_ms:.4f}ms route={route_ms:.3f}ms naive_gen48={naive_48_ms:.2f}ms")
    print(f"  step_b1 parity={step_parity_err:.2e} | eager_step={eager_step_ms:.3f}ms | CG_step={cg_step_ms:.4f}ms")
    print(f"  48-tok decode: naive={naive_48_ms:.2f}ms -> CG={cg_48_ms:.2f}ms ({res['speedup_48tok_vs_naive']:.2f}x, {res['cudagraph_toks_per_sec']:.0f} tok/s)")
    return res


def _bench_p2_3_l2_cliff() -> dict[str, Any]:
    print("\n=== P2.3: Solis MoRAM Channel-Scaling L2 Cliff Sweep (k=4, 8; C=64..1000) ===")
    channels = (64, 192, 384, 512, 1000)
    rows = []
    for c_tot in channels:
        torch.manual_seed(42)
        bank = MoRAMBank(total_channels=c_tot, key_dim=64, out_dim=8, l2_hot_capacity=min(384, c_tot), device="cuda")
        cents = F.normalize(torch.randn(c_tot, 64, device="cuda"), dim=-1)
        for ch in range(c_tot):
            ks = F.normalize(cents[ch].unsqueeze(0) + torch.randn(4, 64, device="cuda") * 0.2, dim=-1)
            vs = F.one_hot(torch.randint(0, 8, (4,), device="cuda"), 8).float()
            bank.populate_channel(ch, cents[ch], ks, vs)

        rng = np.random.default_rng(42)
        ranks = np.arange(1, c_tot + 1, dtype=np.float64)
        p_zipf = ranks ** -1.1
        p_zipf /= p_zipf.sum()
        order = rng.permutation(c_tot)
        zipf_qs = order[rng.choice(c_tot, size=500, p=p_zipf)]
        unif_qs = rng.integers(0, c_tot, size=500)

        for k_top in (4, 8):
            bank.reset_cache_stats()
            t0 = time.perf_counter()
            for ch in zipf_qs:
                bank.read_with_lru(cents[int(ch)], k_top=k_top)
            torch.cuda.synchronize()
            z_us = ((time.perf_counter() - t0) * 1e6) / 500.0
            z_hit = bank.l2_hits / max(bank.l2_hits + bank.l2_misses, 1)

            bank.reset_cache_stats()
            t0 = time.perf_counter()
            for ch in unif_qs:
                bank.read_with_lru(cents[int(ch)], k_top=k_top)
            torch.cuda.synchronize()
            u_us = ((time.perf_counter() - t0) * 1e6) / 500.0
            u_hit = bank.l2_hits / max(bank.l2_hits + bank.l2_misses, 1)

            row = {
                "channels": c_tot,
                "k_top": k_top,
                "footprint_mib_16k_slots": round((c_tot * 16384) / (1024 * 1024), 2),
                "zipf_l2_hit_pct": round(z_hit * 100.0, 2),
                "uniform_l2_hit_pct": round(u_hit * 100.0, 2),
                "zipf_us_per_q": round(z_us, 1),
                "uniform_us_per_q": round(u_us, 1),
            }
            rows.append(row)
            print(
                f"  C={c_tot:4d} ({row['footprint_mib_16k_slots']:5.2f} MiB) k={k_top} | "
                f"L2 hit Zipf={row['zipf_l2_hit_pct']:5.1f}% Unif={row['uniform_l2_hit_pct']:5.1f}% | "
                f"lat Zipf={z_us:5.1f}us Unif={u_us:5.1f}us"
            )
    cliff_unif = next((r["channels"] for r in rows if r["k_top"] == 4 and r["uniform_l2_hit_pct"] < 75.0), None)
    return {
        "rows": rows,
        "uniform_cliff_below_75pct_channels_k4": cliff_unif,
        "ncu_command_template": (
            'sudo env PYTHONPATH=".:$HOME/.local/lib/python3.14/site-packages" /usr/local/cuda/bin/ncu '
            '--metrics lts__t_sector_hit_rate.pct,dram__bytes.sum '
            '--csv python3 benchmarks/p2_solis_l2_ncu_target.py --channels 1000 --k-top 8 > ncu_l2_cliff.csv'
        ),
    }


def _w8a16_py_ref(
    blob: torch.Tensor,
    scales: dict[str, float],
    x: torch.Tensor,
    k_max: int = 8,
    dt: float = 0.25,
) -> torch.Tensor:
    n_s, d_s, d_in, d_out = W8A16_64K_N_S, W8A16_64K_D_STATE, W8A16_64K_D_IN, W8A16_64K_D_OUT
    u8 = blob.cpu()
    off = 0
    wc = u8[off : off + d_s * 3 * n_s].view(torch.int8).view(d_s, 3, n_s).float().cuda() * scales["s_core"]
    off += d_s * 3 * n_s
    wi = u8[off : off + d_in * 3 * n_s].view(torch.int8).view(d_in, 3, n_s).float().cuda() * scales["s_in"]
    off += d_in * 3 * n_s
    wo = u8[off : off + d_out * 3 * n_s].view(torch.int8).view(d_out, 3, n_s).float().cuda() * scales["s_out"]
    off += d_out * 3 * n_s
    bc = u8[off : off + 3 * n_s * 2].view(torch.float16).view(3, n_s).float().cuda()
    off += 3 * n_s * 2
    p1 = u8[off : off + 3 * n_s * 2].view(torch.float16).view(3, n_s).float().cuda()
    off += 3 * n_s * 2
    p2 = u8[off : off + n_s * 2].view(torch.float16).view(n_s).float().cuda()
    off += n_s * 2
    p3 = u8[off : off + n_s * 2].view(torch.float16).view(n_s).float().cuda()
    off += n_s * 2
    ob = u8[off : off + d_out * 2].view(torch.float16).view(d_out).float().cuda()

    b_sz = x.shape[0]
    # Note layout in kernel: u_c[s] = sum_j x[j] * w_in[j, c, s]
    u = torch.einsum("bj,jcs->bsc", x, wi)  # [B, N_S, 3]
    s = torch.zeros((b_sz, n_s, 3), device="cuda", dtype=torch.float32)
    s[..., 2] = 1.0
    b_t = bc.T.unsqueeze(0)
    o_t = p1.T.unsqueeze(0)
    g_t = p2.view(1, n_s, 1)
    a_t = p3.view(1, n_s, 1)
    wc_mat = wc.view(d_s, 3, n_s).permute(0, 2, 1).reshape(d_s, d_s)  # [src*3+c, dst*3+c]
    for _ in range(k_max):
        h = (s.reshape(b_sz, d_s) @ wc_mat).view(b_sz, n_s, 3) + b_t + u + o_t
        sxh = torch.linalg.cross(s, h, dim=-1)
        d = (0.5 * dt) * (g_t * h + a_t * sxh)
        d2 = (d * d).sum(dim=-1, keepdim=True)
        ds = (d * s).sum(dim=-1, keepdim=True)
        dxs = torch.linalg.cross(d, s, dim=-1)
        s = ((1.0 - d2) * s + 2.0 * ds * d + 2.0 * dxs) / (1.0 + d2)
    return torch.einsum("bsc,ocs->bo", s, wo) + ob.unsqueeze(0)


def _bench_p2_4_w8a16() -> dict[str, Any]:
    print("\n=== P2.4: W8A16 N_S=64 Register-Dequant SMEM-Doubling S^2 Kernel ===")
    ptx = capture_ptxas_report(force_rebuild=False)
    attrs = query_w8a16_attrs()
    k_rep = next((k for k in ptx["kernels"] if k.get("family") == "f1_w8a16"), {})
    torch.manual_seed(42)
    n_s, d_s, d_in, d_out = W8A16_64K_N_S, W8A16_64K_D_STATE, W8A16_64K_D_IN, W8A16_64K_D_OUT
    wc = torch.randn(d_s, 3, n_s, device="cuda") * (1.0 / np.sqrt(d_s))
    wi = torch.randn(d_in, 3, n_s, device="cuda") * (1.0 / np.sqrt(d_in))
    wo = torch.randn(d_out, 3, n_s, device="cuda") * (1.0 / np.sqrt(d_s))
    bc = torch.randn(3, n_s, device="cuda") * 0.05
    p1 = torch.randn(3, n_s, device="cuda") * 0.1
    p2 = torch.ones(n_s, device="cuda")
    p3 = torch.full((n_s,), 0.2, device="cuda")
    ob = torch.randn(d_out, device="cuda") * 0.05

    blob, scales = pack_weights_w8a16_64k(wc, wi, wo, bc, p1, p2, p3, ob, device="cuda")
    x_par = torch.randn(32, d_in, device="cuda") * 0.5
    y_cu, st_cu, _ = f1_w8a16_forward(blob, x_par, k_max=8, dt=0.25, eps_halt=0.0)
    y_ref = _w8a16_py_ref(blob, scales, x_par, k_max=8, dt=0.25)
    parity_err = float((y_cu - y_ref).abs().max().item())

    # Compare throughput against FP16 64k s2 (N_S=48, 32,256 matrix weights)
    m_fp16 = HelionF1Module(variant="s2", tier="64k").cuda()
    p_fp16 = m_fp16.export_packed_weights()
    x_b1 = torch.randn(1, 64, device="cuda") * 0.5
    x_big = torch.randn(16384, 64, device="cuda") * 0.5
    for _ in range(10):
        f1_w8a16_forward(blob, x_b1, k_max=16)
        f1_forward(p_fp16, x_b1, "s2", "64k", k_max=16)
        f1_w8a16_forward(blob, x_big, k_max=16)
        f1_forward(p_fp16, x_big, "s2", "64k", k_max=16)
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    for _ in range(200):
        f1_w8a16_forward(blob, x_b1, k_max=16)
    torch.cuda.synchronize()
    w8_b1_us = ((time.perf_counter() - t0) * 1e6) / 200.0

    t0 = time.perf_counter()
    for _ in range(200):
        f1_forward(p_fp16, x_b1, "s2", "64k", k_max=16)
    torch.cuda.synchronize()
    fp16_b1_us = ((time.perf_counter() - t0) * 1e6) / 200.0

    t0 = time.perf_counter()
    for _ in range(30):
        f1_w8a16_forward(blob, x_big, k_max=16)
    torch.cuda.synchronize()
    w8_mps = (30 * 16384) / max(time.perf_counter() - t0, 1e-6) / 1e6

    t0 = time.perf_counter()
    for _ in range(30):
        f1_forward(p_fp16, x_big, "s2", "64k", k_max=16)
    torch.cuda.synchronize()
    fp16_mps = (30 * 16384) / max(time.perf_counter() - t0, 1e-6) / 1e6

    res = {
        "total_kernels_compiled": len(ptx["kernels"]),
        "any_spill": bool(ptx["any_spill"]),
        "w8a16_regs": attrs["registers_per_thread"],
        "w8a16_local_bytes": attrs["local_bytes_per_thread"],
        "w8a16_spill_st": k_rep.get("spill_stores", 0),
        "w8a16_spill_ld": k_rep.get("spill_loads", 0),
        "matrix_weight_params_w8a16": 52224,
        "matrix_weight_params_fp16_64k": 32256,
        "param_ratio_vs_fp16_64k": round(52224 / 32256, 3),
        "parity_max_abs_err": round(parity_err, 6),
        "b1_k16_w8a16_us": round(w8_b1_us, 2),
        "b1_k16_fp16_us": round(fp16_b1_us, 2),
        "b16384_k16_w8a16_mps": round(w8_mps, 3),
        "b16384_k16_fp16_mps": round(fp16_mps, 3),
        "b16384_param_weighted_throughput_ratio": round((w8_mps * 52224) / (fp16_mps * 32256), 3),
    }
    print(
        f"  kernels={res['total_kernels_compiled']} spill={res['any_spill']} | "
        f"regs={res['w8a16_regs']} local={res['w8a16_local_bytes']}B | parity={parity_err:.2e}"
    )
    print(
        f"  params: 52,224 vs 32,256 ({res['param_ratio_vs_fp16_64k']:.2f}x) | "
        f"B=1 K=16: {w8_b1_us:.1f}us vs {fp16_b1_us:.1f}us | "
        f"B=16384 K=16: {w8_mps:.2f}M/s vs {fp16_mps:.2f}M/s (param-weighted {res['b16384_param_weighted_throughput_ratio']:.2f}x)"
    )
    return res


def main() -> None:
    os.environ.setdefault("CUDA_HOME", "/usr/local/cuda")
    p2_1 = _bench_p2_1_fusion()
    p2_2 = _bench_p2_2_cudagraph_b1()
    p2_3 = _bench_p2_3_l2_cliff()
    p2_4 = _bench_p2_4_w8a16()

    payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "p2_1_fusion": p2_1,
        "p2_2_cudagraph_b1": p2_2,
        "p2_3_l2_cliff": p2_3,
        "p2_4_w8a16": p2_4,
    }
    out_path = Path("results/p2/p2_speed_and_hw.json")
    atomic_write_json(out_path, payload, mode=0o644)

    DagLogger().record(
        node_id="n030_p2_fusion_cudagraph_w8a16",
        parent_ids=["n020_g1_ncu_b1", "n023_g2_outlier_int8_audit"],
        stage="p2_speed_and_hw",
        metrics={
            "p2_1_s2_eager_tps": p2_1["s2_eager_fused_ops"]["tokens_per_sec"],
            "p2_1_s2_compile_tps": p2_1["s2_torch_compile"]["tokens_per_sec"],
            "p2_1_gpt_tps": p2_1["gpt_sdpa_eager"]["tokens_per_sec"],
            "p2_2_naive_48tok_ms": p2_2["breakdown_ms"]["naive_generate_48tok"],
            "p2_2_cudagraph_step_ms": p2_2["cudagraph_step_ms"],
            "p2_2_cudagraph_48tok_ms": p2_2["cudagraph_48tok_with_copy_ms"],
            "p2_2_speedup_48tok": p2_2["speedup_48tok_vs_naive"],
            "p2_3_cliff_ch_k4": p2_3["uniform_cliff_below_75pct_channels_k4"],
            "p2_4_kernels": p2_4["total_kernels_compiled"],
            "p2_4_any_spill": p2_4["any_spill"],
            "p2_4_w8a16_regs": p2_4["w8a16_regs"],
            "p2_4_parity_err": p2_4["parity_max_abs_err"],
            "p2_4_w8a16_mps": p2_4["b16384_k16_w8a16_mps"],
            "p2_4_fp16_mps": p2_4["b16384_k16_fp16_mps"],
        },
        ncu_profile_path=None,
        nvml_ledger_path=str(out_path),
        note=(
            f"Pillar 2 speed & SM_86 HW suite.\n"
            f"P2.1: s2 eager={p2_1['s2_eager_fused_ops']['tokens_per_sec']/1e3:.1f}K, compile={p2_1['s2_torch_compile']['tokens_per_sec']/1e3:.1f}K vs gpt={p2_1['gpt_sdpa_eager']['tokens_per_sec']/1e3:.1f}K tok/s.\n"
            f"P2.2: B=1 48-tok naive={p2_2['breakdown_ms']['naive_generate_48tok']:.2f}ms -> CUDA-Graph={p2_2['cudagraph_48tok_with_copy_ms']:.2f}ms ({p2_2['speedup_48tok_vs_naive']:.1f}x; {p2_2['cudagraph_step_ms']:.3f}ms/step).\n"
            f"P2.3: L2 uniform cliff <75% @ C={p2_3['uniform_cliff_below_75pct_channels_k4']}.\n"
            f"P2.4: W8A16 N_S=64 ({p2_4['total_kernels_compiled']} kernels, spill={p2_4['any_spill']}, regs={p2_4['w8a16_regs']}, err={p2_4['parity_max_abs_err']:.2e}, {p2_4['b16384_k16_w8a16_mps']:.2f} vs {p2_4['b16384_k16_fp16_mps']:.2f} M/s)."
        ),
    )
    print(f"\nSaved {out_path} and appended DAG node n030_p2_fusion_cudagraph_w8a16.")


if __name__ == "__main__":
    main()
