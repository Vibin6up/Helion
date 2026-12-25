"""Gate 1 Core Trials: LRU ring init (vs naive), Radial DyT, and RG-LRU baseline.

Benchmarks on:
  1. S_5 composition state tracking (accuracy across 3 seeds)
  2. AR byte-level LM (V=256) on a deterministic TinyStories-style English micro-corpus
     (BPB, Rho-1 excess-loss filtering vs standard AR, and 2-epoch overfitting watch)
"""

from __future__ import annotations

import math
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from helion.dag import DagLogger
from helion.io_utils import atomic_write_json
from helion.models import HelionF1Module
from helion.research_cores import LRURingCore, RGLRUCore, RadialDyTCore
from helion.tasks.state_tracking import make_s5_composition_dataset

# Clean procedural TinyStories-style English micro-corpus (deterministic, no network dependency)
_SUBJECTS = ("Mia", "Leo", "The cat", "A small dog", "Emma", "Ben", "The bird", "Sam")
_VERBS = ("found", "saw", "carried", "opened", "liked", "followed", "heard", "painted")
_OBJECTS = ("a red ball", "the blue box", "a warm hat", "the shiny key", "a sweet pear", "the old book", "a soft leaf", "the little boat")
_PLACES = ("in the yard", "by the river", "near the door", "under the tree", "on the hill", "inside the barn")
_ENDINGS = ("and smiled.", "then ran home.", "before the rain fell.", "with a bright laugh.", "under the golden sun.", "and shared it with a friend.")


def _make_english_byte_corpus(n_stories: int = 1200, seq_len: int = 64, seed: int = 42) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    chunks: list[str] = []
    for _ in range(n_stories):
        s = (
            f"{_SUBJECTS[rng.integers(len(_SUBJECTS))]} {_VERBS[rng.integers(len(_VERBS))]} "
            f"{_OBJECTS[rng.integers(len(_OBJECTS))]} {_PLACES[rng.integers(len(_PLACES))]} "
            f"{_ENDINGS[rng.integers(len(_ENDINGS))]} "
        )
        chunks.append(s)
    raw = "".join(chunks).encode("ascii", errors="ignore")
    arr = np.frombuffer(raw, dtype=np.uint8)
    n_seqs = (len(arr) - 1) // seq_len
    arr = arr[: n_seqs * seq_len + 1]
    data = np.stack([arr[i * seq_len : (i + 1) * seq_len + 1] for i in range(n_seqs)], axis=0)
    return torch.from_numpy(data.copy()).to(device="cuda", dtype=torch.long)


class _ByteLMWrapper(nn.Module):
    def __init__(self, core_kind: str, d_in: int = 64, d_out: int = 256) -> None:
        super().__init__()
        self.core_kind = core_kind
        self.emb = nn.Embedding(256, d_in)
        if core_kind == "lru_ring":
            self.core: nn.Module = LRURingCore(d_in=d_in, d_state=48, d_out=d_out, ring_init=True)
        elif core_kind == "lru_naive":
            self.core = LRURingCore(d_in=d_in, d_state=48, d_out=d_out, ring_init=False)
        elif core_kind == "rg_lru":
            self.core = RGLRUCore(d_in=d_in, d_state=96, d_out=d_out)
        else:
            raise ValueError(core_kind)

    def forward(self, tok_seq: Tensor) -> Tensor:
        x = self.emb(tok_seq)
        return self.core.forward_seq(x)  # type: ignore[operator]


def _bench_s5_core_trials(seeds: list[int]) -> dict[str, Any]:
    print("=== G1-Core A: S_5 State Tracking (LRU ring vs naive, Radial DyT, RG-LRU, s2, real) ===")
    x_tr, y_tr = make_s5_composition_dataset(20000, seed=101)
    x_te, y_te = make_s5_composition_dataset(4096, seed=202)
    steps = 1200
    out: dict[str, Any] = {}

    for kind in ("lru_ring", "lru_naive", "rg_lru", "radial_dyt", "s2", "real"):
        accs, walls, params_n = [], [], 0
        for seed in seeds:
            torch.manual_seed(seed)
            if kind == "lru_ring":
                m: nn.Module = LRURingCore(d_in=64, d_state=48, d_out=5, ring_init=True).cuda()
                fwd = lambda x: m.forward_looped(x, k_max=8)  # type: ignore[attr-defined]
            elif kind == "lru_naive":
                m = LRURingCore(d_in=64, d_state=48, d_out=5, ring_init=False).cuda()
                fwd = lambda x: m.forward_looped(x, k_max=8)  # type: ignore[attr-defined]
            elif kind == "rg_lru":
                m = RGLRUCore(d_in=64, d_state=96, d_out=5).cuda()
                fwd = lambda x: m.forward_looped(x, k_max=8)  # type: ignore[attr-defined]
            elif kind == "radial_dyt":
                m = RadialDyTCore(n_spinors=32, d_in=64, d_out=5).cuda()
                fwd = lambda x: m.forward_looped(x, k_max=8)  # type: ignore[attr-defined]
            else:
                m = HelionF1Module(variant=kind, tier="32k", dt=0.25).cuda()  # type: ignore[arg-type]
                fwd = lambda x: m.forward_ref(x, k_max=8)[:, :5]  # type: ignore[attr-defined]

            params_n = int(sum(p.numel() for p in m.parameters()))
            opt = torch.optim.AdamW(m.parameters(), lr=4e-3, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=2e-4)
            t0 = time.perf_counter()
            for _ in range(steps):
                idx = torch.randint(0, x_tr.shape[0], (256,), device="cuda")
                opt.zero_grad(set_to_none=True)
                loss = F.cross_entropy(fwd(x_tr[idx]), y_tr[idx])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 2.0)
                opt.step()
                sched.step()
            torch.cuda.synchronize()
            walls.append(time.perf_counter() - t0)
            with torch.no_grad():
                accs.append(float((fwd(x_te).argmax(dim=-1) == y_te).float().mean().item()))

        out[kind] = {
            "params": params_n,
            "acc_mean": float(np.mean(accs)),
            "acc_std": float(np.std(accs)),
            "train_wall_s_mean": float(np.mean(walls)),
        }
        print(f"  {kind:10s} | params={params_n:5d} | acc={out[kind]['acc_mean']*100:5.2f}% ± {out[kind]['acc_std']*100:4.2f}% | {out[kind]['train_wall_s_mean']:.2f}s")
    return out


def _bench_ar_byte_lm(seeds: list[int]) -> dict[str, Any]:
    print("\n=== G1-Core B: AR Byte-Level LM (V=256) + Rho-1 Excess-Loss + 2-Epoch Overfit Check ===")
    data = _make_english_byte_corpus(n_stories=1200, seq_len=64, seed=42)
    n_tr = int(data.shape[0] * 0.85)
    d_tr, d_val = data[:n_tr], data[n_tr:]
    ln2 = math.log(2.0)

    out: dict[str, Any] = {}
    for kind, use_rho1 in (("lru_ring", False), ("lru_naive", False), ("rg_lru", False), ("lru_ring", True)):
        label = f"{kind}_{'rho1' if use_rho1 else 'ar'}"
        ep_bpbs: list[list[float]] = []
        for seed in seeds:
            torch.manual_seed(seed)
            m = _ByteLMWrapper(kind, d_in=64, d_out=256).cuda()
            opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=1e-4)

            # Tiny frozen reference model for Rho-1 excess-loss filtering (L - L_ref > 0)
            ref_m = None
            if use_rho1:
                ref_m = _ByteLMWrapper("rg_lru", d_in=64, d_out=256).cuda()
                opt_r = torch.optim.AdamW(ref_m.parameters(), lr=5e-3)
                for _ in range(30):
                    idx = torch.randint(0, n_tr, (64,), device="cuda")
                    opt_r.zero_grad(set_to_none=True)
                    lg = ref_m(d_tr[idx, :-1])
                    F.cross_entropy(lg.reshape(-1, 256), d_tr[idx, 1:].reshape(-1)).backward()
                    opt_r.step()
                ref_m.eval()

            per_epoch: list[float] = []
            for ep in range(4):
                # Batch-size ramp (simple 64 -> 128)
                bsz = 64 if ep < 2 else 128
                perm = torch.randperm(n_tr, device="cuda")
                for i in range(0, n_tr, bsz):
                    batch = d_tr[perm[i : i + bsz]]
                    x_tok, y_tok = batch[:, :-1], batch[:, 1:]
                    opt.zero_grad(set_to_none=True)
                    logits = m(x_tok)
                    tok_loss = F.cross_entropy(logits.reshape(-1, 256), y_tok.reshape(-1), reduction="none")
                    if use_rho1 and ref_m is not None:
                        with torch.no_grad():
                            ref_logits = ref_m(x_tok)
                            ref_loss = F.cross_entropy(ref_logits.reshape(-1, 256), y_tok.reshape(-1), reduction="none")
                        excess = tok_loss - ref_loss
                        mask = (excess > 0.0).float()
                        loss = (tok_loss * mask).sum() / mask.sum().clamp(min=1.0)
                    else:
                        loss = tok_loss.mean()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(m.parameters(), 2.0)
                    opt.step()

                with torch.no_grad():
                    v_logits = m(d_val[:, :-1])
                    val_ce = float(F.cross_entropy(v_logits.reshape(-1, 256), d_val[:, 1:].reshape(-1)).item())
                    per_epoch.append(val_ce / ln2)
            ep_bpbs.append(per_epoch)

        mean_ep = np.mean(np.array(ep_bpbs), axis=0).tolist()
        out[label] = {
            "core_kind": kind,
            "use_rho1": use_rho1,
            "val_bpb_by_epoch": [round(v, 4) for v in mean_ep],
            "best_val_bpb": round(min(mean_ep), 4),
            "best_epoch": int(np.argmin(mean_ep)) + 1,
        }
        print(f"  {label:14s} | val BPB ep1..4={[round(v, 3) for v in mean_ep]} | best={out[label]['best_val_bpb']:.3f} @ ep{out[label]['best_epoch']}")
    return out


def main() -> None:
    os.environ.setdefault("CUDA_HOME", "/usr/local/cuda")
    seeds = [42, 43, 44]
    res_s5 = _bench_s5_core_trials(seeds)
    res_lm = _bench_ar_byte_lm(seeds)

    payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "seeds": seeds,
        "s5_core_trials": res_s5,
        "ar_byte_lm_trials": res_lm,
    }
    out_path = Path("results/g1/g1_core_trials.json")
    atomic_write_json(out_path, payload, mode=0o644)

    DagLogger().record(
        node_id="n010_g1_core_trials",
        parent_ids=["n009_m3_s5_othello8"],
        stage="g1_core_trials",
        metrics={
            "s5_lru_ring": round(res_s5["lru_ring"]["acc_mean"], 4),
            "s5_lru_naive": round(res_s5["lru_naive"]["acc_mean"], 4),
            "s5_rg_lru": round(res_s5["rg_lru"]["acc_mean"], 4),
            "s5_radial_dyt": round(res_s5["radial_dyt"]["acc_mean"], 4),
            "s5_s2": round(res_s5["s2"]["acc_mean"], 4),
            "s5_real": round(res_s5["real"]["acc_mean"], 4),
            "lm_lru_ring_bpb": res_lm["lru_ring_ar"]["best_val_bpb"],
            "lm_lru_naive_bpb": res_lm["lru_naive_ar"]["best_val_bpb"],
            "lm_rg_lru_bpb": res_lm["rg_lru_ar"]["best_val_bpb"],
            "lm_lru_ring_rho1_bpb": res_lm["lru_ring_rho1"]["best_val_bpb"],
        },
        ncu_profile_path=None,
        nvml_ledger_path=str(out_path),
        note=(
            f"G1 Core trials (3 seeds): LRU ring vs naive init, Radial DyT, RG-LRU baseline, Rho-1 AR byte LM.\n"
            f"S_5: lru_ring={res_s5['lru_ring']['acc_mean']*100:.1f}% vs naive={res_s5['lru_naive']['acc_mean']*100:.1f}%, radial_dyt={res_s5['radial_dyt']['acc_mean']*100:.1f}%, rg_lru={res_s5['rg_lru']['acc_mean']*100:.1f}%.\n"
            f"Byte LM best BPB: lru_ring={res_lm['lru_ring_ar']['best_val_bpb']:.3f}, lru_naive={res_lm['lru_naive_ar']['best_val_bpb']:.3f}, rg_lru={res_lm['rg_lru_ar']['best_val_bpb']:.3f}, rho1={res_lm['lru_ring_rho1']['best_val_bpb']:.3f}."
        ),
    )
    print(f"\nSaved {out_path} and appended DAG node n010_g1_core_trials.")


if __name__ == "__main__":
    main()
