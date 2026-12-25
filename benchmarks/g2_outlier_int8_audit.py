"""Phase 2: Activation Outlier Ratio & Honest 2-Scope Symmetric INT8 PTQ Audit.

Measures across all 4 parameter-matched BPE-512 models (s2, h3, rg_lru, gpt) x 3 seeds:
  1. Peak-to-RMS activation outlier ratio: max(|a|) / RMS(a)
     - core_state_outlier_ratio (spinor state s, LRU h, or GPT attn/FFN activations)
     - readout_hidden_outlier_ratio (final residual activation entering the LM head)
  2. Naive per-tensor symmetric INT8 post-training quantization (zero QAT, zero calibration):
     - Scope A (w8_readout_a8_fp32_loop): all weight matrices + final readout activation h in INT8;
       recurrent/attention inner loop remains FP32.
     - Scope B (full_w8a8_per_tensor): all weight matrices + all linear-layer inputs + internal
       core state (s/h) quantized per-tensor symmetric INT8. Only elementwise norms/softmax/exp/
       Cayley scalar division remain FP32.
"""

from __future__ import annotations

import argparse
import math
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from helion.dag import DagLogger
from helion.english_lm import (
    TinyBPETokenizer,
    _apply_rope,
    build_english_lm,
    load_real_corpus,
)
from helion.io_utils import atomic_write_json
from helion.solis_upgrades import gdn2_chunkwise_wy


def _q_int8(x: Tensor) -> Tensor:
    """Naive per-tensor symmetric INT8 fake quantization (zero calibration / zero QAT)."""
    max_abs = x.abs().max()
    if max_abs.item() == 0.0:
        return x
    scale = max_abs / 127.0
    return torch.clamp(torch.round(x / scale), -127.0, 127.0) * scale


def _peak_to_rms(x: Tensor) -> float:
    xf = x.detach().to(torch.float32)
    rms = torch.sqrt(torch.mean(xf * xf)).clamp(min=1e-12)
    return float((xf.abs().max() / rms).item())


def _to_seq_tensor(ids: list[int], seq_len: int = 128, max_seqs: int = 512) -> Tensor:
    arr = np.asarray(ids, dtype=np.int64)
    n_seqs = min((len(arr) - 1) // seq_len, max_seqs)
    arr = arr[: n_seqs * seq_len + 1]
    return torch.from_numpy(
        np.stack([arr[i * seq_len : (i + 1) * seq_len + 1] for i in range(n_seqs)], axis=0).copy()
    )


def _forward_with_audit(
    model: nn.Module,
    tok_ids: Tensor,
    scope: str = "fp32",
    collect_outliers: bool = False,
) -> tuple[Tensor, dict[str, list[float]]]:
    """Run model forward in 'fp32', 'w8_readout_a8_fp32_loop', or 'full_w8a8_per_tensor'."""
    q_w = scope in ("w8_readout_a8_fp32_loop", "full_w8a8_per_tensor")
    q_readout_a = scope in ("w8_readout_a8_fp32_loop", "full_w8a8_per_tensor")
    q_all_a = scope == "full_w8a8_per_tensor"
    stats: dict[str, list[float]] = {
        "core_state": [],
        "readout_hidden": [],
        "attn_out": [],
        "ffn_mid": [],
    }

    def _lin(x: Tensor, mod: nn.Linear) -> Tensor:
        xi = _q_int8(x) if q_all_a else x
        wi = _q_int8(mod.weight) if q_w else mod.weight
        return F.linear(xi, wi, mod.bias)

    emb_w = _q_int8(model.emb.weight) if q_w else model.emb.weight
    x = F.embedding(tok_ids, emb_w)
    b, t, d = x.shape

    if model.core_kind == "gpt":
        h1 = model.ln1(x)
        qkv = _lin(h1, model.qkv).view(b, t, 3, model.n_heads, model.head_dim)
        q = qkv[:, :, 0].transpose(1, 2)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)
        cos, sin = model._rope_cos_sin(t, x.device, q.dtype)
        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        attn = attn.transpose(1, 2).contiguous().view(b, t, d)
        if collect_outliers:
            stats["attn_out"].append(_peak_to_rms(attn))
        x = x + _lin(attn, model.proj)
        h2 = model.ln2(x)
        ff_mid = F.gelu(_lin(h2, model.fc1))
        if collect_outliers:
            stats["ffn_mid"].append(_peak_to_rms(ff_mid))
            stats["core_state"].append(max(stats["attn_out"][-1], stats["ffn_mid"][-1]))
        x = x + _lin(ff_mid, model.fc2)
        h = model.ln_f(x)
    else:
        # GDN-2 causal sequence layer
        k = F.normalize(_lin(x, model.w_k), dim=-1)
        v = _lin(x, model.w_v)
        q = F.normalize(_lin(x, model.w_q), dim=-1)
        alpha = torch.sigmoid(_lin(x, model.w_alpha)).clamp(0.5, 0.999)
        b_erase = 2.0 * torch.sigmoid(_lin(x, model.w_erase))
        w_write = torch.sigmoid(_lin(x, model.w_write))
        chunk_size = 32
        outs = []
        state = torch.zeros((b, d, d), dtype=x.dtype, device=x.device)
        tril = torch.tril(torch.ones((chunk_size, chunk_size), dtype=x.dtype, device=x.device))
        for start in range(0, t, chunk_size):
            end = min(t, start + chunk_size)
            c = end - start
            kc, vc, qc = k[:, start:end, :], v[:, start:end, :], q[:, start:end, :]
            ac, bc, wc = alpha[:, start:end, :], b_erase[:, start:end, :], w_write[:, start:end, :]
            log_g = torch.cumsum(torch.log(ac.squeeze(-1).clamp(min=1e-6)), dim=1)
            g_q = torch.exp(log_g).unsqueeze(-1)
            y_inter = g_q * torch.bmm(qc, state)
            diff = (log_g.unsqueeze(2) - log_g.unsqueeze(1)).clamp(-30.0, 30.0)
            attn = torch.bmm(qc, kc.transpose(1, 2)) * torch.exp(diff) * tril[:c, :c].unsqueeze(0)
            y_intra = torch.bmm(attn, wc * vc)
            outs.append(y_inter + y_intra)
            state = gdn2_chunkwise_wy(kc, vc, ac, bc, wc, chunk_size=c, s0=state)
            if q_all_a:
                state = _q_int8(state)
        h_mix = x + torch.cat(outs, dim=1)

        # Looped Helion core
        u_flat = h_mix.reshape(b * t, d)
        n = u_flat.shape[0]
        u_in = _lin(u_flat, model.in_proj)
        w_core = _q_int8(model.w_core) if q_w else model.w_core
        if model.core_kind == "rg_lru":
            h_core = torch.zeros_like(u_in)
            r = torch.sigmoid(_lin(u_in, model.w_r))
            ig = torch.sigmoid(_lin(u_in, model.w_i))
            a_t = torch.pow(torch.sigmoid(model.a_param), 4.0 * r)
            sc = torch.sqrt((1.0 - a_t * a_t).clamp(min=1e-6))
            for _ in range(model.k_inner):
                h_core = a_t * h_core + sc * (ig * u_in)
                if collect_outliers:
                    stats["core_state"].append(_peak_to_rms(h_core))
                if q_all_a:
                    h_core = _q_int8(h_core)
            core_out = _lin(h_core, model.out_proj)
        else:
            u = u_in.view(n, 16, 3)
            s = torch.zeros((n, 16, 3), dtype=u.dtype, device=u.device)
            if model.core_kind == "s2":
                s[..., 2] = 1.0
            for _ in range(model.k_inner):
                s_flat = s.reshape(n, 48)
                s_in = _q_int8(s_flat) if q_all_a else s_flat
                hc = (s_in @ w_core).view(n, 16, 3) + model.b_core.unsqueeze(0) + u
                if model.core_kind == "s2":
                    hc = hc + model.omega.unsqueeze(0)
                    sxh = torch.linalg.cross(s, hc, dim=-1)
                    dd = (0.5 * model.dt) * (model.p2.unsqueeze(0) * hc + model.p3.unsqueeze(0) * sxh)
                    d2 = (dd * dd).sum(dim=-1, keepdim=True)
                    ds = (dd * s).sum(dim=-1, keepdim=True)
                    dxs = torch.linalg.cross(dd, s, dim=-1)
                    s = ((1.0 - d2) * s + 2.0 * ds * dd + 2.0 * dxs) / (1.0 + d2)
                else:
                    cc = model.p3.clamp(min=0.05, max=4.0).unsqueeze(0)
                    tt = (0.5 * model.dt * model.p2.unsqueeze(0)) * hc
                    t2 = (tt * tt).sum(dim=-1, keepdim=True)
                    dd = tt / (1.0 + cc * t2)
                    x2 = (s * s).sum(dim=-1, keepdim=True)
                    d2 = (dd * dd).sum(dim=-1, keepdim=True)
                    xd = (s * dd).sum(dim=-1, keepdim=True)
                    den = 1.0 + 2.0 * cc * xd + cc * cc * x2 * d2
                    y = ((1.0 + 2.0 * cc * xd + cc * d2) * s + (1.0 - cc * x2) * dd) / den
                    c_y2 = cc * (y * y).sum(dim=-1, keepdim=True)
                    g = torch.where(c_y2 > 0.995, 0.995 / c_y2.clamp(min=1e-12), torch.ones_like(c_y2))
                    y = y * g
                    aa = 0.5 * model.omega.unsqueeze(0)
                    a2 = (aa * aa).sum(dim=-1, keepdim=True)
                    ay = (aa * y).sum(dim=-1, keepdim=True)
                    axy = torch.linalg.cross(aa, y, dim=-1)
                    s = ((1.0 - a2) * y + 2.0 * ay * aa + 2.0 * axy) / (1.0 + a2)
                if collect_outliers:
                    stats["core_state"].append(_peak_to_rms(s))
                if q_all_a:
                    s = _q_int8(s)
            core_out = _lin(s.reshape(n, 48), model.out_proj)
        h = h_mix + core_out.view(b, t, d)

    if collect_outliers:
        stats["readout_hidden"].append(_peak_to_rms(h))
    h_head = _q_int8(h) if q_readout_a else h
    logits = F.linear(h_head, emb_w, model.out_bias)
    return logits, stats


@torch.no_grad()
def _eval_scope(
    model: nn.Module,
    seq_t: Tensor,
    raw_bytes: int,
    total_ids: int,
    scope: str,
    collect_outliers: bool = False,
) -> tuple[float, dict[str, float]]:
    seq_len = seq_t.shape[1] - 1
    eff_toks = seq_t.shape[0] * seq_len
    eff_bytes = max(raw_bytes * (eff_toks / max(total_ids, 1)), 1.0)
    total_nll = 0.0
    total_toks = 0
    all_stats: dict[str, list[float]] = {
        "core_state": [],
        "readout_hidden": [],
        "attn_out": [],
        "ffn_mid": [],
    }
    model.eval()
    for i in range(0, seq_t.shape[0], 64):
        batch = seq_t[i : i + 64].to("cuda", non_blocking=True)
        logits, st = _forward_with_audit(model, batch[:, :-1], scope=scope, collect_outliers=collect_outliers)
        nll = F.cross_entropy(logits.reshape(-1, model.vocab_size), batch[:, 1:].reshape(-1), reduction="sum")
        total_nll += float(nll.item())
        total_toks += int(batch[:, 1:].numel())
        if collect_outliers:
            for k, vals in st.items():
                all_stats[k].extend(vals)
    bpt = (total_nll / max(total_toks, 1)) / math.log(2.0)
    bpb = float(bpt * (eff_toks / eff_bytes))
    out_summary: dict[str, float] = {}
    if collect_outliers:
        for k, vals in all_stats.items():
            if vals:
                out_summary[f"{k}_max"] = round(float(np.max(vals)), 4)
                out_summary[f"{k}_mean"] = round(float(np.mean(vals)), 4)
    return bpb, out_summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--val-file", default="data/tinystories_valid.txt")
    parser.add_argument("--tokenizer-file", default="checkpoints/g2/tokenizer_bpe512.json")
    parser.add_argument("--ckpt-dir", default="checkpoints/g2")
    parser.add_argument("--ckpt-prefix", default="")
    parser.add_argument("--models", default="s2,h3,rg_lru,gpt")
    parser.add_argument("--seeds", default="42,43,44")
    parser.add_argument("--max-seqs", type=int, default=512)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--out", default="results/g2/g2_outlier_int8_audit.json")
    parser.add_argument("--dag-node", default="n023_g2_outlier_int8_audit")
    args = parser.parse_args()

    os.environ.setdefault("CUDA_HOME", "/usr/local/cuda")
    tok = TinyBPETokenizer.load(args.tokenizer_file)
    # Read val file directly via load_real_corpus using val_file=val_file to keep exact cleaning
    _, val_text, c_meta = load_real_corpus(args.val_file, val_file=args.val_file)
    val_ids = tok.encode(val_text)
    seq_t = _to_seq_tensor(val_ids, seq_len=args.seq_len, max_seqs=args.max_seqs)
    raw_bytes = c_meta["val_bytes"]

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    ckpt_dir = Path(args.ckpt_dir)

    print(f"=== Phase 2: Activation Outlier Cap & 2-Scope INT8 PTQ Audit (seqs={seq_t.shape[0]}, seq_len={args.seq_len}) ===")
    results: dict[str, Any] = {}
    for ck in models:
        runs = []
        for seed in seeds:
            ckpt_path = ckpt_dir / f"{args.ckpt_prefix}{ck}_bpe{tok.vocab_size}_seed{seed}.pt"
            model = build_english_lm(tok.vocab_size, ck, d_model=64, k_inner=2).cuda()
            model.load_state_dict(torch.load(ckpt_path, map_location="cuda", weights_only=True))
            model.eval()

            bpb_fp32, outliers = _eval_scope(model, seq_t, raw_bytes, len(val_ids), scope="fp32", collect_outliers=True)
            bpb_a, _ = _eval_scope(model, seq_t, raw_bytes, len(val_ids), scope="w8_readout_a8_fp32_loop")
            bpb_b, _ = _eval_scope(model, seq_t, raw_bytes, len(val_ids), scope="full_w8a8_per_tensor")

            runs.append({
                "seed": seed,
                "fp32_bpb": round(bpb_fp32, 4),
                "scope_a_w8_readout_a8_bpb": round(bpb_a, 4),
                "scope_a_delta_bpb": round(bpb_a - bpb_fp32, 4),
                "scope_b_full_w8a8_bpb": round(bpb_b, 4),
                "scope_b_delta_bpb": round(bpb_b - bpb_fp32, 4),
                "outliers": outliers,
            })

        agg = {
            "core_kind": ck,
            "fp32_bpb_mean": round(float(np.mean([r["fp32_bpb"] for r in runs])), 4),
            "scope_a_delta_bpb_mean": round(float(np.mean([r["scope_a_delta_bpb"] for r in runs])), 4),
            "scope_b_delta_bpb_mean": round(float(np.mean([r["scope_b_delta_bpb"] for r in runs])), 4),
            "core_state_outlier_max": round(float(np.max([r["outliers"]["core_state_max"] for r in runs])), 4),
            "core_state_outlier_mean": round(float(np.mean([r["outliers"]["core_state_mean"] for r in runs])), 4),
            "readout_hidden_outlier_max": round(float(np.max([r["outliers"]["readout_hidden_max"] for r in runs])), 4),
            "readout_hidden_outlier_mean": round(float(np.mean([r["outliers"]["readout_hidden_mean"] for r in runs])), 4),
            "runs": runs,
        }
        if ck == "gpt":
            agg["gpt_attn_out_outlier_max"] = round(float(np.max([r["outliers"]["attn_out_max"] for r in runs])), 4)
            agg["gpt_ffn_mid_outlier_max"] = round(float(np.max([r["outliers"]["ffn_mid_max"] for r in runs])), 4)
        results[f"{ck}_bpe{tok.vocab_size}"] = agg
        print(
            f"  {ck:6s} | fp32={agg['fp32_bpb_mean']:.4f} | "
            f"core_out={agg['core_state_outlier_max']:.3f}x (mean {agg['core_state_outlier_mean']:.3f}x) | "
            f"readout_out={agg['readout_hidden_outlier_max']:.3f}x | "
            f"ScopeA ΔBPB={agg['scope_a_delta_bpb_mean']:+.4f} | ScopeB ΔBPB={agg['scope_b_delta_bpb_mean']:+.4f}"
        )

    payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "vocab_size": tok.vocab_size,
        "seeds": seeds,
        "val_seqs": int(seq_t.shape[0]),
        "seq_len": args.seq_len,
        "s2_theoretical_cap_sqrt3": round(math.sqrt(3.0), 4),
        "quantization_scopes": {
            "scope_a_w8_readout_a8_fp32_loop": (
                "All linear/embedding/w_core weights quantized per-tensor symmetric INT8 + "
                "final readout activation h quantized per-tensor symmetric INT8; "
                "recurrent/attention inner loop, biases, LayerNorms, and core scalars stay FP32."
            ),
            "scope_b_full_w8a8_per_tensor": (
                "All linear/embedding/w_core weights + all linear-layer input activations + "
                "internal core state (s/h) quantized per-tensor symmetric INT8; "
                "only elementwise norms, softmax, exp/tanh/sin/cos, and Cayley scalar division stay FP32."
            ),
        },
        "results": results,
    }
    out_path = Path(args.out)
    atomic_write_json(out_path, payload, mode=0o644)

    flat: dict[str, Any] = {}
    for k, v in results.items():
        flat[f"{k}_core_out_max"] = v["core_state_outlier_max"]
        flat[f"{k}_readout_out_max"] = v["readout_hidden_outlier_max"]
        flat[f"{k}_scope_a_dbpb"] = v["scope_a_delta_bpb_mean"]
        flat[f"{k}_scope_b_dbpb"] = v["scope_b_delta_bpb_mean"]

    DagLogger().record(
        node_id=args.dag_node,
        parent_ids=["n021_g2_real_tinystories_10m", "n022_g2_4way_h3_gpt"],
        stage="g2_outlier_int8_audit",
        metrics=flat,
        ncu_profile_path=None,
        nvml_ledger_path=str(out_path),
        note=(
            "Activation outlier ratio max(|a|)/RMS(a) and naive per-tensor symmetric INT8 PTQ (zero QAT/cal) across 4 BPE-512 models (3 seeds).\n"
            + " | ".join(
                f"{v['core_kind']}: core_out={v['core_state_outlier_max']:.2f}x, readout={v['readout_hidden_outlier_max']:.2f}x, "
                f"ScopeA Δ={v['scope_a_delta_bpb_mean']:+.4f}, ScopeB Δ={v['scope_b_delta_bpb_mean']:+.4f}"
                for v in results.values()
            )
        ),
    )
    print(f"Saved {out_path} and appended DAG node {args.dag_node}.")


if __name__ == "__main__":
    main()
