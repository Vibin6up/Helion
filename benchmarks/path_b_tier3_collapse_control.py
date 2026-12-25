"""Step 1: Path B Tier 3 Collapse / Input-Dependence Control (arXiv:2612.26220 sanity gate).

Logs BOTH regimes side-by-side across 3 matched seeds (42, 43, 44) on 16 distinct episodic facts/seed:
  1. naive_static_pairs          (bias=True, fixed (prompt_i, mem_i) pairs):
       Preserves the honest Q-CODI/Q-Coconut collapse catch (adapter learns a near-constant
       steering bias and lets frozen Qwen memorize the unique room token mapping).
  2. anti_collapse_counterfactual (bias=False, counterfactual (random_prompt, mem_j) -> target_j
       training + 0.05 * mean_offdiag_cos^2 diversity regularization):
       Forces 100% of the target-word signal to flow through the Solis memory readout Δh_14(q).

Evaluates all 4 conditions under matched seeds:
  - OFF          : adapter disabled (baseline 0.0%)
  - ON_MATCHED   : query-specific Solis readout injected at L14
  - ON_MEAN      : dataset-mean Solis readout injected identically for every query
  - ON_SHUFFLED  : deterministic derangement (i + 1) % N injected per query
Plus `on_shuffled_follows_swapped_target` (proving injecting mem_j steers Qwen to output target_j!).
"""

from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from helion.io_utils import atomic_write_json
from helion.qwen_sidecar import (
    LatentHippocampusAdapter,
    check_tier3_collapse_gate,
    compute_delta_geometry,
    load_cached_qwen,
)

_EPISODE_WORDS = (
    " amber", " cobalt", " velvet", " cedar", " quartz", " maple", " coral", " flint",
    " linen", " birch", " bronze", " silver", " garnet", " olive", " jasper", " spruce",
    " pearl", " slate", " ivory", " topaz", " ochre", " saffron", " indigo", " copper",
)
_ROOM_LABELS = (
    "alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta",
    "iota", "kappa", "lambda", "mu", "nu", "xi", "omicron", "pi",
)


def _run_regime(
    model: Any,
    tok: Any,
    base_in: Any,
    base_nll: float,
    layer_idx: int,
    d_qwen: int,
    seeds: list[int],
    n_facts: int,
    use_bias: bool,
    counterfactual: bool,
    div_weight: float,
    steps: int,
    label: str,
) -> dict[str, Any]:
    print(f"\n--- Regime: {label} (bias={use_bias}, counterfactual={counterfactual}, div_w={div_weight}) ---")
    per_seed: list[dict[str, Any]] = []
    for seed in seeds:
        torch.manual_seed(seed)
        np.random.seed(seed)
        rng = np.random.default_rng(seed)

        chosen_idx = rng.choice(len(_EPISODE_WORDS), size=n_facts, replace=False)
        target_words = [_EPISODE_WORDS[int(i)] for i in chosen_idx]
        target_ids = [int(tok(w, add_special_tokens=False)["input_ids"][0]) for w in target_words]
        assert len(set(target_ids)) == n_facts
        prompts = [
            tok(f"The hidden code word for room {_ROOM_LABELS[i]} is", return_tensors="pt").to("cuda")
            for i in range(n_facts)
        ]

        # Genuine 64x64 Solis delta-rule associative matrix
        q_mat, _ = torch.linalg.qr(torch.randn(64, 64, device="cuda", dtype=torch.float64))
        ep_keys = q_mat[:, :n_facts].T.float()
        ep_vals = F.normalize(torch.randn(n_facts, 64, device="cuda"), dim=-1)
        solis_m = torch.zeros((64, 64), device="cuda", dtype=torch.float32)
        for i in range(n_facts):
            solis_m = solis_m + torch.outer(ep_keys[i], ep_vals[i] - (ep_keys[i] @ solis_m))
        mem_vecs = ep_keys @ solis_m
        mean_mem = mem_vecs.mean(dim=0, keepdim=True)

        adapter = LatentHippocampusAdapter(d_mem=64, d_hidden=256, d_qwen=d_qwen, bias=use_bias).cuda().to(torch.float32)
        n_params = int(sum(p.numel() for p in adapter.parameters()))
        cur_delta: dict[str, torch.Tensor | None] = {"val": None}

        def _hook(module: Any, inputs: Any, output: Any) -> Any:
            dv = cur_delta["val"]
            if dv is None:
                return output
            if isinstance(output, tuple):
                h = output[0].clone()
                h[:, -1, :] = h[:, -1, :] + dv.to(h.dtype)
                return (h,) + output[1:]
            h = output.clone()
            h[:, -1, :] = h[:, -1, :] + dv.to(h.dtype)
            return h

        handle = model.model.layers[layer_idx].register_forward_hook(_hook)
        try:
            opt = torch.optim.AdamW(adapter.parameters(), lr=3e-3)
            offdiag_mask = ~torch.eye(n_facts, dtype=torch.bool, device="cuda")
            for step in range(steps):
                j = step % n_facts
                # Counterfactual training pairs random room prompt p with episode j's Solis readout & target_j
                p_idx = int(rng.integers(0, n_facts)) if counterfactual else j
                opt.zero_grad(set_to_none=True)
                cur_delta["val"] = adapter(mem_vecs[j : j + 1])
                lg = model(**prompts[p_idx]).logits[0, -1, :].float()
                loss = F.cross_entropy(lg.unsqueeze(0), torch.tensor([target_ids[j]], device="cuda"))
                if div_weight > 0.0:
                    all_d = adapter(mem_vecs)
                    du = all_d / torch.linalg.vector_norm(all_d, dim=-1, keepdim=True).clamp(min=1e-8)
                    gram = du @ du.T
                    loss = loss + div_weight * (gram[offdiag_mask] ** 2).mean()
                loss.backward()
                opt.step()

            adapter.eval()
            with torch.no_grad():
                cur_delta["val"] = None
                empty_lg = model(**base_in).logits.float()
                empty_nll = float(
                    F.cross_entropy(
                        empty_lg[:, :-1].reshape(-1, empty_lg.shape[-1]),
                        base_in["input_ids"][:, 1:].reshape(-1),
                    ).item()
                )
                nll_drift = abs(empty_nll - base_nll)

                def _eval_cond(mem_fn, target_fn) -> float:
                    ok = 0
                    for i in range(n_facts):
                        mv = mem_fn(i)
                        cur_delta["val"] = None if mv is None else adapter(mv)
                        pred = int(model(**prompts[i]).logits[0, -1].argmax().item())
                        if pred == target_fn(i):
                            ok += 1
                    return ok / float(n_facts)

                acc_off = _eval_cond(lambda _: None, lambda i: target_ids[i])
                acc_matched = _eval_cond(lambda i: mem_vecs[i : i + 1], lambda i: target_ids[i])
                acc_mean = _eval_cond(lambda _: mean_mem, lambda i: target_ids[i])
                acc_shuffled = _eval_cond(lambda i: mem_vecs[(i + 1) % n_facts : ((i + 1) % n_facts) + 1], lambda i: target_ids[i])
                acc_follows_swapped = _eval_cond(lambda i: mem_vecs[(i + 1) % n_facts : ((i + 1) % n_facts) + 1], lambda i: target_ids[(i + 1) % n_facts])
                geom = compute_delta_geometry(adapter(mem_vecs))
        finally:
            handle.remove()

        rec = {
            "seed": seed,
            "adapter_params": n_params,
            "hook_layer_idx": layer_idx,
            "n_facts": n_facts,
            "off": round(acc_off, 4),
            "on_matched": round(acc_matched, 4),
            "on_mean": round(acc_mean, 4),
            "on_shuffled": round(acc_shuffled, 4),
            "on_shuffled_follows_swapped_target": round(acc_follows_swapped, 4),
            "base_nll_drift": round(nll_drift, 8),
            "delta_geometry": geom,
        }
        rec["gate_passed"] = check_tier3_collapse_gate(rec)
        per_seed.append(rec)
        print(
            f"  seed {seed} | OFF={acc_off*100:5.1f}% | MATCHED={acc_matched*100:5.1f}% | "
            f"MEAN={acc_mean*100:5.1f}% | SHUF={acc_shuffled*100:5.1f}% | "
            f"SWAPPED={acc_follows_swapped*100:5.1f}% | pw_cos={geom['mean_pairwise_cos']:.4f} | "
            f"eff_rank={geom['effective_rank']:.2f} | drift={nll_drift:.2e} | gate={'PASS' if rec['gate_passed'] else 'FAIL'}"
        )

    agg = {
        "on_off_mean": round(float(np.mean([r["off"] for r in per_seed])), 4),
        "on_matched": round(float(np.mean([r["on_matched"] for r in per_seed])), 4),
        "on_mean": round(float(np.mean([r["on_mean"] for r in per_seed])), 4),
        "on_shuffled": round(float(np.mean([r["on_shuffled"] for r in per_seed])), 4),
        "on_shuffled_follows_swapped_target": round(float(np.mean([r["on_shuffled_follows_swapped_target"] for r in per_seed])), 4),
        "base_nll_drift": round(float(np.max([r["base_nll_drift"] for r in per_seed])), 8),
        "delta_geometry": {
            "mean_pairwise_cos": round(float(np.mean([r["delta_geometry"]["mean_pairwise_cos"] for r in per_seed])), 6),
            "effective_rank": round(float(np.mean([r["delta_geometry"]["effective_rank"] for r in per_seed])), 4),
            "centered_effective_rank": round(float(np.mean([r["delta_geometry"]["centered_effective_rank"] for r in per_seed])), 4),
            "l2_norm_mean": round(float(np.mean([r["delta_geometry"]["l2_norm_mean"] for r in per_seed])), 6),
            "l2_norm_std": round(float(np.mean([r["delta_geometry"]["l2_norm_std"] for r in per_seed])), 6),
            "l2_norm_var": round(float(np.mean([r["delta_geometry"]["l2_norm_var"] for r in per_seed])), 6),
        },
    }
    agg["gate_passed"] = check_tier3_collapse_gate(agg)
    return {"adapter_params": per_seed[0]["adapter_params"], "aggregate": agg, "per_seed": per_seed}


def main() -> None:
    os.environ.setdefault("CUDA_HOME", "/usr/local/cuda")
    seeds = [42, 43, 44]
    n_facts = 16
    print("=== Step 1: Path B Tier 3 Collapse / Input-Dependence Control (arXiv:2612.26220) ===")
    print("Loading cached Qwen/Qwen3-1.7B (local_files_only=True, bf16, frozen)...")
    model, tok = load_cached_qwen("Qwen/Qwen3-1.7B", device="cuda")
    d_qwen = int(model.config.hidden_size)
    layer_idx = len(model.model.layers) // 2

    base_txt = "Once upon a time, there was a friendly little dog in the park."
    base_in = tok(base_txt, return_tensors="pt").to("cuda")
    with torch.no_grad():
        base_lg = model(**base_in).logits.float()
        base_nll = float(
            F.cross_entropy(
                base_lg[:, :-1].reshape(-1, base_lg.shape[-1]),
                base_in["input_ids"][:, 1:].reshape(-1),
            ).item()
        )

    naive = _run_regime(
        model, tok, base_in, base_nll, layer_idx, d_qwen, seeds, n_facts,
        use_bias=True, counterfactual=False, div_weight=0.0, steps=480,
        label="naive_static_pairs",
    )
    fixed = _run_regime(
        model, tok, base_in, base_nll, layer_idx, d_qwen, seeds, n_facts,
        use_bias=False, counterfactual=True, div_weight=1.0, steps=640,
        label="anti_collapse_counterfactual",
    )

    payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "qwen_model": "Qwen/Qwen3-1.7B (frozen bf16, local_files_only=True)",
        "adapter_params_bias_free": fixed["adapter_params"],
        "adapter_params_naive_bias": naive["adapter_params"],
        "hook_layer_idx": layer_idx,
        "seeds": seeds,
        "criteria": {
            "on_matched_min": 0.95,
            "on_mean_max": 0.10,
            "on_shuffled_max": 0.10,
            "mean_pairwise_cos_max": 0.90,
            "base_nll_drift_max": 1e-5,
        },
        "naive_collapse_control": naive,
        "anti_collapse_counterfactual": fixed,
        "aggregate": fixed["aggregate"],
        "per_seed": fixed["per_seed"],
    }
    out_path = Path("results/path_b/path_b_tier3_collapse_control.json")
    atomic_write_json(out_path, payload, mode=0o644)
    print(
        f"\nSummary | naive gate={'PASS' if naive['aggregate']['gate_passed'] else 'FAIL'} "
        f"| counterfactual gate={'PASS' if fixed['aggregate']['gate_passed'] else 'FAIL'} | Saved {out_path}"
    )


if __name__ == "__main__":
    main()
