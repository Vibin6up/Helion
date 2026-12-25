"""Phase 3: Two-Sided vs. One-Sided Solis Associative Update Ablation.

Compares standard one-sided GDN-2:
  S_t = alpha_t * (I - b_k k_t k_t^T) S_{t-1} + w_t * k_t v_t^T
against the two-sided projection update:
  S_t = alpha_t * (I - b_k k_t k_t^T) S_{t-1} (I - b_v v_t v_t^T) + w_t * k_t v_t^T
(unit k_t, v_t; exact alpha=b_k=b_v=w=1 provably bounds ||S_t||_op <= 1.0 without RMSNorm,
at potential cost of damping many-to-one key -> value mappings).

Tests:
  A. 1-to-1 Orthonormal Associative Recall (32 facts + 224 orthogonal distractors)
  B. Many-to-One Collision Recall (32 orthonormal keys -> 4 shared prototype values)
  C. S_5 Non-Abelian Composition (L=8 and L=16, 3 seeds, 600 steps)
"""

from __future__ import annotations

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
from helion.io_utils import atomic_write_json
from helion.research_cores import SeqDeltaNetCore
from helion.solis_upgrades import two_sided_projection_sequential
from helion.tasks.state_tracking import _S5_GENERATORS


class SeqTwoSidedCore(nn.Module):
    """Sequential token-by-token two-sided projection tracker with unit k, v."""

    def __init__(
        self,
        vocab_in: int = 8,
        d_k: int = 32,
        d_v: int = 32,
        d_out: int = 5,
        strict_unit: bool = False,
    ) -> None:
        super().__init__()
        self.d_k = d_k
        self.d_v = d_v
        self.strict_unit = bool(strict_unit)
        self.emb = nn.Embedding(vocab_in, d_k)
        self.w_k = nn.Linear(d_k, d_k, bias=False)
        self.w_v = nn.Linear(d_k, d_v, bias=False)
        if not strict_unit:
            self.w_bk = nn.Linear(d_k, 1, bias=True)
            self.w_bv = nn.Linear(d_k, 1, bias=True)
        self.w_q = nn.Parameter(torch.randn(d_k) / math.sqrt(d_k))
        self.head = nn.Linear(d_v, d_out)

    def forward(self, tok_seq: Tensor, return_max_op: bool = False) -> Tensor | tuple[Tensor, float]:
        b, t_len = tok_seq.shape
        x = self.emb(tok_seq)
        k_all = F.normalize(self.w_k(x), dim=-1)
        v_all = F.normalize(self.w_v(x), dim=-1)
        if self.strict_unit:
            bk = torch.ones((b, t_len, 1), device=x.device, dtype=x.dtype)
            bv = torch.ones((b, t_len, 1), device=x.device, dtype=x.dtype)
            ww = torch.ones((b, t_len, 1), device=x.device, dtype=x.dtype)
        else:
            bk = 2.0 * torch.sigmoid(self.w_bk(x))
            bv = torch.sigmoid(self.w_bv(x))
            ww = torch.ones((b, t_len, 1), device=x.device, dtype=x.dtype)
        alpha = torch.ones((b, t_len, 1), device=x.device, dtype=x.dtype)
        s0 = torch.eye(self.d_k, self.d_v, device=x.device, dtype=x.dtype).unsqueeze(0).expand(b, -1, -1)
        out = two_sided_projection_sequential(k_all, v_all, alpha, bk, bv, ww, s0=s0, return_max_op_norm=return_max_op)
        if return_max_op:
            state, max_op = out
        else:
            state, max_op = out, 0.0
        q = F.normalize(self.w_q, dim=0)
        readout = torch.einsum("k,bkv->bv", q, state)
        logits = self.head(readout)
        if return_max_op:
            return logits, max_op
        return logits


def _make_s5_seq_dataset(n_samples: int, seed: int, seq_len: int) -> tuple[Tensor, Tensor]:
    rng = np.random.default_rng(seed)
    seq = rng.integers(1, 8, size=(n_samples, seq_len), dtype=np.int64)
    pi = np.tile(np.arange(5, dtype=np.int64), (n_samples, 1))
    for t in range(seq_len):
        g = _S5_GENERATORS[seq[:, t]]
        pi = g[np.arange(n_samples)[:, None], pi]
    return torch.from_numpy(seq).cuda(), torch.from_numpy(pi[:, 0].copy()).cuda()


def _run_test_a_1to1(seeds: list[int]) -> dict[str, Any]:
    print("=== Test A: 1-to-1 Orthonormal Recall (32 facts + 224 distractors) ===")
    b_sz, d_k, d_v = 8, 64, 64
    configs = [
        ("gdn2_onesided_gated", 0.999, 1.0, 0.0, 1.0, 0.1),
        ("gdn2_onesided_strict", 1.0, 1.0, 0.0, 1.0, 1.0),
        ("twosided_exact_unit", 1.0, 1.0, 1.0, 1.0, 1.0),
        ("twosided_gated", 0.999, 1.0, 1.0, 1.0, 0.1),
    ]
    out: dict[str, Any] = {}
    for name, alpha_v, bk_f, bv_f, w_f, dist_scale in configs:
        cos_l, mse_l, op_l = [], [], []
        for seed in seeds:
            torch.manual_seed(seed)
            q_mat, _ = torch.linalg.qr(torch.randn(d_k, d_k, device="cuda", dtype=torch.float64))
            basis = q_mat.to(torch.float32)
            k_facts = basis[:32].unsqueeze(0).expand(b_sz, -1, -1)
            v_facts = F.normalize(torch.randn(b_sz, 32, d_v, device="cuda"), dim=-1)
            k_dist = basis[32:].unsqueeze(0).repeat(b_sz, 7, 1)
            v_dist = F.normalize(torch.randn(b_sz, 224, d_v, device="cuda"), dim=-1)
            k_all = torch.cat([k_facts, k_dist], dim=1)
            v_all = torch.cat([v_facts, v_dist], dim=1)

            alpha = torch.full((b_sz, 256, 1), alpha_v, device="cuda")
            bk = torch.cat([torch.full((b_sz, 32, 1), bk_f, device="cuda"), torch.full((b_sz, 224, 1), bk_f * dist_scale, device="cuda")], dim=1)
            bv = torch.cat([torch.full((b_sz, 32, 1), bv_f, device="cuda"), torch.full((b_sz, 224, 1), bv_f * dist_scale, device="cuda")], dim=1)
            ww = torch.cat([torch.full((b_sz, 32, 1), w_f, device="cuda"), torch.full((b_sz, 224, 1), w_f * dist_scale, device="cuda")], dim=1)

            state, max_op = two_sided_projection_sequential(k_all, v_all, alpha, bk, bv, ww, return_max_op_norm=True)
            pred = torch.bmm(k_facts, state)
            cos_l.append(float(F.cosine_similarity(pred.reshape(-1, d_v), v_facts.reshape(-1, d_v), dim=-1).mean().item()))
            mse_l.append(float(F.mse_loss(pred, v_facts).item()))
            op_l.append(max_op)
        rec = {
            "recall_cos_mean": round(float(np.mean(cos_l)), 4),
            "mse_mean": round(float(np.mean(mse_l)), 6),
            "max_op_norm": round(float(np.max(op_l)), 4),
        }
        out[name] = rec
        print(f"  {name:22s} | cos={rec['recall_cos_mean']:.4f} | MSE={rec['mse_mean']:.6f} | max||S||_op={rec['max_op_norm']:.4f}")
    return out


def _run_test_b_many_to_one(seeds: list[int]) -> dict[str, Any]:
    print("\n=== Test B: Many-to-One Collision Recall (32 keys -> 4 shared prototype values) ===")
    b_sz, d_k, d_v, n_proto = 8, 64, 64, 4
    configs = [
        ("gdn2_onesided_strict", 1.0, 1.0, 0.0, 1.0),
        ("twosided_exact_unit", 1.0, 1.0, 1.0, 1.0),
        ("twosided_half_bv", 1.0, 1.0, 0.5, 1.0),
        ("gdn2_onesided_decay", 0.99, 1.0, 0.0, 1.0),
    ]
    out: dict[str, Any] = {}
    for name, alpha_v, bk_f, bv_f, w_f in configs:
        cos_all, cos_first, acc_l, op_l = [], [], [], []
        for seed in seeds:
            torch.manual_seed(seed + 100)
            qk, _ = torch.linalg.qr(torch.randn(d_k, d_k, device="cuda", dtype=torch.float64))
            qv, _ = torch.linalg.qr(torch.randn(d_v, d_v, device="cuda", dtype=torch.float64))
            k_facts = qk[:, :32].T.to(torch.float32).unsqueeze(0).expand(b_sz, -1, -1)
            protos = qv[:, :n_proto].T.to(torch.float32)  # [4, d_v] orthonormal
            lbls = torch.arange(32, device="cuda") % n_proto
            v_facts = protos[lbls].unsqueeze(0).expand(b_sz, -1, -1)

            alpha = torch.full((b_sz, 32, 1), alpha_v, device="cuda")
            bk = torch.full((b_sz, 32, 1), bk_f, device="cuda")
            bv = torch.full((b_sz, 32, 1), bv_f, device="cuda")
            ww = torch.full((b_sz, 32, 1), w_f, device="cuda")

            state, max_op = two_sided_projection_sequential(k_facts, v_facts, alpha, bk, bv, ww, return_max_op_norm=True)
            pred = torch.bmm(k_facts, state)
            cos_all.append(float(F.cosine_similarity(pred.reshape(-1, d_v), v_facts.reshape(-1, d_v), dim=-1).mean().item()))
            cos_first.append(float(F.cosine_similarity(pred[:, :n_proto, :].reshape(-1, d_v), v_facts[:, :n_proto, :].reshape(-1, d_v), dim=-1).mean().item()))
            sims = torch.matmul(pred, protos.T)  # [B, 32, 4]
            preds_cls = sims.argmax(dim=-1)
            acc_l.append(float((preds_cls == lbls.unsqueeze(0)).float().mean().item()))
            op_l.append(max_op)
        rec = {
            "recall_cos_mean": round(float(np.mean(cos_all)), 4),
            "first_keys_cos_mean": round(float(np.mean(cos_first)), 4),
            "cls_acc_mean": round(float(np.mean(acc_l)), 4),
            "max_op_norm": round(float(np.max(op_l)), 4),
        }
        out[name] = rec
        print(
            f"  {name:22s} | cos_all={rec['recall_cos_mean']:.4f} | cos_first4={rec['first_keys_cos_mean']:.4f} | "
            f"cls_acc={rec['cls_acc_mean']*100:5.1f}% | max||S||_op={rec['max_op_norm']:.4f}"
        )
    return out


def _run_test_c_s5(seeds: list[int], steps: int = 600) -> dict[str, Any]:
    print("\n=== Test C: S_5 Non-Abelian Composition (L=8 and L=16, 600 steps, 3 seeds) ===")
    out: dict[str, Any] = {}
    for seq_len in (8, 16):
        res_len: dict[str, Any] = {}
        for variant in ("onesided_beta2", "twosided_gated", "twosided_strict_unit"):
            accs, ops = [], []
            for seed in seeds:
                torch.manual_seed(seed + seq_len * 10)
                x_tr, y_tr = _make_s5_seq_dataset(4096, seed + 1, seq_len)
                x_va, y_va = _make_s5_seq_dataset(1024, seed + 999, seq_len)
                if variant == "onesided_beta2":
                    m: nn.Module = SeqDeltaNetCore(vocab_in=8, d_k=32, d_v=32, d_out=5, neg_eig=True).cuda()
                elif variant == "twosided_gated":
                    m = SeqTwoSidedCore(vocab_in=8, d_k=32, d_v=32, d_out=5, strict_unit=False).cuda()
                else:
                    m = SeqTwoSidedCore(vocab_in=8, d_k=32, d_v=32, d_out=5, strict_unit=True).cuda()
                opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=1e-4)
                for _ in range(steps):
                    idx = torch.randint(0, x_tr.shape[0], (128,), device="cuda")
                    opt.zero_grad(set_to_none=True)
                    loss = F.cross_entropy(m(x_tr[idx]), y_tr[idx])
                    loss.backward()
                    opt.step()
                m.eval()
                with torch.no_grad():
                    if variant == "onesided_beta2":
                        logits = m(x_va)
                        # Measure max ||S_t||_op on a 16-sample slice
                        b_s = 16
                        xx = m.emb(x_va[:b_s])
                        kk = F.normalize(m.w_k(xx), dim=-1)
                        vv = m.w_v(xx)
                        bb = 2.0 * torch.sigmoid(m.w_b(xx))
                        st = torch.eye(32, device="cuda").unsqueeze(0).expand(b_s, -1, -1).clone()
                        max_op = 1.0
                        for t in range(seq_len):
                            kt, vt, bt = kk[:, t, :], vv[:, t, :], bb[:, t, :]
                            err = vt - torch.bmm(kt.unsqueeze(1), st).squeeze(1)
                            st = st + bt.unsqueeze(-1) * torch.bmm(kt.unsqueeze(-1), err.unsqueeze(1))
                            max_op = max(max_op, float(torch.linalg.svdvals(st).max().item()))
                    else:
                        logits = m(x_va)
                        _, max_op = m(x_va[:16], return_max_op=True)
                    acc = float((logits.argmax(dim=-1) == y_va).float().mean().item())
                accs.append(acc)
                ops.append(max_op)
            rec = {
                "acc_mean": round(float(np.mean(accs)), 4),
                "acc_std": round(float(np.std(accs)), 4),
                "max_op_norm": round(float(np.max(ops)), 4),
            }
            res_len[variant] = rec
            print(f"  L={seq_len:2d} | {variant:22s} | acc={rec['acc_mean']*100:5.2f}% ± {rec['acc_std']*100:.2f}% | max||S||_op={rec['max_op_norm']:.4f}")
        out[f"L{seq_len}"] = res_len
    return out


def main() -> None:
    os.environ.setdefault("CUDA_HOME", "/usr/local/cuda")
    seeds = [42, 43, 44]
    res_a = _run_test_a_1to1(seeds)
    res_b = _run_test_b_many_to_one(seeds)
    res_c = _run_test_c_s5(seeds, steps=600)

    payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "seeds": seeds,
        "test_a_1to1_recall": res_a,
        "test_b_many_to_one": res_b,
        "test_c_s5": res_c,
    }
    out_path = Path("results/g1/g1_twosided_ablation.json")
    atomic_write_json(out_path, payload, mode=0o644)

    DagLogger().record(
        node_id="n024_g1_twosided_ablation",
        parent_ids=["n011_g1_solis_trials", "n009_m3_s5_othello8"],
        stage="g1_twosided_ablation",
        metrics={
            "a_gdn2_cos": res_a["gdn2_onesided_gated"]["recall_cos_mean"],
            "a_twosided_unit_cos": res_a["twosided_exact_unit"]["recall_cos_mean"],
            "a_twosided_unit_op": res_a["twosided_exact_unit"]["max_op_norm"],
            "a_gdn2_strict_op": res_a["gdn2_onesided_strict"]["max_op_norm"],
            "b_gdn2_acc": res_b["gdn2_onesided_strict"]["cls_acc_mean"],
            "b_twosided_acc": res_b["twosided_exact_unit"]["cls_acc_mean"],
            "b_twosided_first4_cos": res_b["twosided_exact_unit"]["first_keys_cos_mean"],
            "c_l8_onesided_acc": res_c["L8"]["onesided_beta2"]["acc_mean"],
            "c_l8_twosided_gated_acc": res_c["L8"]["twosided_gated"]["acc_mean"],
            "c_l8_twosided_unit_acc": res_c["L8"]["twosided_strict_unit"]["acc_mean"],
            "c_l16_onesided_acc": res_c["L16"]["onesided_beta2"]["acc_mean"],
            "c_l16_twosided_unit_acc": res_c["L16"]["twosided_strict_unit"]["acc_mean"],
        },
        ncu_profile_path=None,
        nvml_ledger_path=str(out_path),
        note=(
            f"Two-sided vs one-sided Solis update ablation (3 seeds).\n"
            f"Test A (1-to-1): GDN-2 gated cos={res_a['gdn2_onesided_gated']['recall_cos_mean']:.4f} (op={res_a['gdn2_onesided_gated']['max_op_norm']:.2f}) "
            f"vs Two-sided exact cos={res_a['twosided_exact_unit']['recall_cos_mean']:.4f} (op={res_a['twosided_exact_unit']['max_op_norm']:.3f}).\n"
            f"Test B (many-to-1, 32->4): One-sided acc={res_b['gdn2_onesided_strict']['cls_acc_mean']*100:.1f}% vs Two-sided acc={res_b['twosided_exact_unit']['cls_acc_mean']*100:.1f}% "
            f"(first4 cos={res_b['twosided_exact_unit']['first_keys_cos_mean']:.4f}).\n"
            f"Test C (S_5 L=8): One-sided={res_c['L8']['onesided_beta2']['acc_mean']*100:.1f}% vs Two-sided gated={res_c['L8']['twosided_gated']['acc_mean']*100:.1f}% / unit={res_c['L8']['twosided_strict_unit']['acc_mean']*100:.1f}%."
        ),
    )
    print(f"\nSaved {out_path} and appended DAG node n024_g1_twosided_ablation.")


if __name__ == "__main__":
    main()
