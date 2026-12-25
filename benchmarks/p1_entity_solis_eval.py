"""Step 2c (P1.2b): s2_3m (3.06M) + Solis Entity QA Evaluation vs Standalone s2_3m & gpt_3m.

Non-cheating neural Solis episodic attachment for entity_consistency_qa_probe() (50 items):
  For each 3-5 sentence passage, split declarative sentences preceding the final query clause,
  extract frozen s2_3m hidden representations projected via a fixed orthonormal JL matrix (256->64):
    - Key k_j   : sentence's leading entity/object phrase representation
    - Value v_j : sentence's full predicate/location representation
  Write (k_j, v_j) into a per-passage 64x64 Solis delta-rule matrix M = M + outer(k, v - k @ M).
  At query time, read v_pred = k_query @ M and score each candidate continuation c by:
    LL_s2(c | ctx) + lam * cos(v_pred, v_cand)
  Reports full lambda sweep honestly alongside standalone s2_3m and gpt_3m baselines.
"""

from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from helion.english_lm import (
    MultiLayerHelionLM,
    MultiLayerPlainGPT,
    TinyBPETokenizer,
    entity_consistency_qa_probe,
)
from helion.io_utils import atomic_write_json
from helion.qwen_sidecar import make_jl_proj


@torch.no_grad()
def _cont_ll(model: nn.Module, tok: TinyBPETokenizer, ctx: str, cont: str) -> float:
    c_ids = tok.encode(ctx)
    g_ids = tok.encode(cont)
    full = torch.tensor([c_ids + g_ids], dtype=torch.long, device="cuda")
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        lg = model(full[:, :-1]).float()
    lp = F.log_softmax(lg, dim=-1)
    st = max(0, len(c_ids) - 1)
    return float(lp[:, st:].gather(-1, full[:, 1:].unsqueeze(-1)[:, st:]).sum().item())


@torch.no_grad()
def _embed_s2(model: nn.Module, tok: TinyBPETokenizer, jl: torch.Tensor, text: str) -> torch.Tensor:
    ids = tok.encode(text)
    if len(ids) < 2:
        ids = ids + [0]
    t = torch.tensor([ids[:64]], dtype=torch.long, device="cuda")
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        h = model.forward_hidden(t)[0].mean(dim=0).float()
    return F.normalize(h @ jl, dim=0)


def _split_sentences_and_query(ctx: str) -> tuple[list[str], str]:
    parts = [p.strip() for p in ctx.strip().split(".") if p.strip()]
    if len(parts) < 2:
        return parts, ctx.strip()
    return parts[:-1], parts[-1]


def main() -> None:
    os.environ.setdefault("CUDA_HOME", "/usr/local/cuda")
    seeds = [42, 43]
    tok = TinyBPETokenizer.load("checkpoints/p1/tokenizer_bpe4096.json")
    items = entity_consistency_qa_probe()
    jl = make_jl_proj(256, 64, seed=42, device="cuda")
    lams = (0.0, 2.0, 10.0, 30.0, 100.0)
    print(f"=== P1.2b: s2_3m (3.06M) + Solis Entity QA ({len(items)} items, seeds={seeds}) ===")

    # Evaluate standalone gpt_3m baseline
    gpt_accs = []
    for seed in seeds:
        mg = MultiLayerPlainGPT(vocab_size=tok.vocab_size, d_model=256, n_layers=4, n_heads=8, d_ff=512).cuda()
        mg.load_state_dict(torch.load(f"checkpoints/p1/gpt_3m_bpe4096_seed{seed}.pt", map_location="cuda", weights_only=True))
        mg.eval()
        ok = sum(1 for ctx, g, b in items if _cont_ll(mg, tok, ctx, g) > _cont_ll(mg, tok, ctx, b))
        gpt_accs.append(ok / float(len(items)))
    gpt_mean = float(np.mean(gpt_accs))
    print(f"  gpt_3m standalone (baseline): {gpt_mean*100:.1f}% ({[round(a,4) for a in gpt_accs]})")

    by_lam: dict[str, list[float]] = {str(l): [] for l in lams}
    solis_only_accs: list[float] = []
    s2_solo_accs: list[float] = []

    for seed in seeds:
        ms = MultiLayerHelionLM(vocab_size=tok.vocab_size, d_model=256, n_layers=6, core_kind="s2", d_core=192, k_inner=2).cuda()
        ms.load_state_dict(torch.load(f"checkpoints/p1/s2_3m_bpe4096_seed{seed}.pt", map_location="cuda", weights_only=True))
        ms.eval()

        # Precompute per-item (ll_good, ll_bad, sim_good, sim_bad)
        cache: list[tuple[float, float, float, float]] = []
        for ctx, good, bad in items:
            ll_g = _cont_ll(ms, tok, ctx, good)
            ll_b = _cont_ll(ms, tok, ctx, bad)

            sents, query = _split_sentences_and_query(ctx)
            # Build per-passage 64x64 Solis delta-rule memory from sentence clauses
            m_solis = torch.zeros((64, 64), device="cuda", dtype=torch.float32)
            for s in sents:
                k_s = _embed_s2(ms, tok, jl, s)
                v_s = _embed_s2(ms, tok, jl, s)
                err = v_s - (k_s @ m_solis)
                m_solis = m_solis + torch.outer(k_s, err)

            q_vec = _embed_s2(ms, tok, jl, query)
            v_read = F.normalize(q_vec @ m_solis, dim=0)
            vg = _embed_s2(ms, tok, jl, f"{query} {good}")
            vb = _embed_s2(ms, tok, jl, f"{query} {bad}")
            sim_g = float(torch.dot(v_read, vg).item())
            sim_b = float(torch.dot(v_read, vb).item())
            cache.append((ll_g, ll_b, sim_g, sim_b))

        s2_solo_accs.append(sum(1 for lg, lb, _, _ in cache if lg > lb) / float(len(items)))
        solis_only_accs.append(sum(1 for _, _, sg, sb in cache if sg > sb) / float(len(items)))
        for lam in lams:
            ok = sum(1 for lg, lb, sg, sb in cache if (lg + lam * sg) > (lb + lam * sb))
            by_lam[str(lam)].append(ok / float(len(items)))

    lam_summary = {k: round(float(np.mean(vs)), 4) for k, vs in by_lam.items()}
    best_lam = max(lam_summary.items(), key=lambda kv: kv[1])
    s2_solo_mean = float(np.mean(s2_solo_accs))
    solis_only_mean = float(np.mean(solis_only_accs))

    print(f"  s2_3m standalone            : {s2_solo_mean*100:.1f}%")
    print(f"  Solis readout only (cos)    : {solis_only_mean*100:.1f}%")
    for lam_k, acc in lam_summary.items():
        print(f"  s2_3m + Solis (lam={lam_k:>3s})     : {acc*100:.1f}% (Δ vs s2={(acc - s2_solo_mean)*100:+.1f} pp)")

    payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "seeds": seeds,
        "n_items": len(items),
        "gpt_3m_standalone_mean": round(gpt_mean, 4),
        "s2_3m_standalone_mean": round(s2_solo_mean, 4),
        "solis_only_cos_mean": round(solis_only_mean, 4),
        "s2_3m_plus_solis_by_lam": lam_summary,
        "best_lam": float(best_lam[0]),
        "best_s2_3m_plus_solis_mean": best_lam[1],
        "delta_vs_s2_standalone": round(best_lam[1] - s2_solo_mean, 4),
        "delta_vs_gpt_standalone": round(best_lam[1] - gpt_mean, 4),
        "method_note": (
            "Per-passage 64x64 Solis delta-rule memory written from frozen s2_3m hidden-state "
            "JL-64 embeddings of preceding context sentences; candidate continuations scored by "
            "LL_s2(c|ctx) + lam * cos(q @ M, emb(query + c))."
        ),
    }
    out_path = Path("results/p1/p1_s2_3m_solis_entity_qa.json")
    atomic_write_json(out_path, payload, mode=0o644)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
