"""Pillar 1 (P1.2): Path A Fluency Scale-Up Pilot (~3.1M Params, d_model=256, BPE-4K).

Trains parameter-matched MultiLayerHelionLM (s2 6L, rg_lru 5L) and MultiLayerPlainGPT (4L, 8H)
on TinyStories 11.3M words with BPE-4096 (raw byte-level fallback), bf16 autocast, and
token-indexed cosine LR. Audits BPB, BLiMP-100, Entity QA, rep4, outlier cap, 2-scope INT8 PTQ,
and Conformal OOD AUROC.
"""

from __future__ import annotations

import argparse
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
from torch import Tensor

from helion.dag import DagLogger
from helion.english_lm import (
    ConformalAbstentionGate,
    MultiLayerHelionLM,
    MultiLayerPlainGPT,
    TinyBPETokenizer,
    blimp_minimal_pairs,
    entity_consistency_qa_probe,
    load_real_corpus,
    word_rep4,
)
from helion.io_utils import atomic_write_json
from helion.telemetry import NVMLMeter


def _q_int8(x: Tensor) -> Tensor:
    m = x.abs().max()
    if m.item() == 0.0:
        return x
    sc = m / 127.0
    return torch.clamp(torch.round(x / sc), -127.0, 127.0) * sc


def _peak_to_rms(x: Tensor) -> float:
    xf = x.detach().to(torch.float32)
    rms = torch.sqrt(torch.mean(xf * xf)).clamp(min=1e-12)
    return float((xf.abs().max() / rms).item())


def _to_seq(ids: list[int], seq_len: int, max_seqs: int | None = None) -> Tensor:
    arr = np.asarray(ids, dtype=np.int64)
    n = (len(arr) - 1) // seq_len
    if max_seqs is not None:
        n = min(n, max_seqs)
    arr = arr[: n * seq_len + 1]
    return torch.from_numpy(np.stack([arr[i * seq_len : (i + 1) * seq_len + 1] for i in range(n)], 0).copy())


@torch.no_grad()
def _eval_bpb_and_outliers(
    model: nn.Module,
    ids: list[int],
    raw_bytes: int,
    seq_len: int = 128,
    max_seqs: int = 256,
    collect_outliers: bool = False,
) -> tuple[float, float, float]:
    seq_t = _to_seq(ids, seq_len=seq_len, max_seqs=max_seqs)
    eff_toks = seq_t.shape[0] * seq_len
    eff_bytes = max(raw_bytes * (eff_toks / max(len(ids), 1)), 1.0)
    nll_sum = 0.0
    tok_sum = 0
    core_outs: list[float] = []
    read_outs: list[float] = []
    model.eval()
    for i in range(0, seq_t.shape[0], 32):
        batch = seq_t[i : i + 32].cuda()
        states: list[Tensor] = []
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h = model.forward_hidden(batch[:, :-1], collect_states=states if collect_outliers else None)
            lg = F.linear(h, model.emb.weight, model.out_bias)
            nll = F.cross_entropy(lg.float().reshape(-1, model.vocab_size), batch[:, 1:].reshape(-1), reduction="sum")
        nll_sum += float(nll.item())
        tok_sum += int(batch[:, 1:].numel())
        if collect_outliers:
            read_outs.append(_peak_to_rms(h))
            if states:
                core_outs.append(max(_peak_to_rms(st) for st in states))
    bpt = (nll_sum / max(tok_sum, 1)) / math.log(2.0)
    bpb = float(bpt * (eff_toks / eff_bytes))
    c_max = float(np.max(core_outs)) if core_outs else 0.0
    r_max = float(np.max(read_outs)) if read_outs else 0.0
    return bpb, c_max, r_max


@torch.no_grad()
def _eval_scope_a_w8_readout_a8(model: nn.Module, ids: list[int], raw_bytes: int) -> float:
    # Clone weights, quantize all matrix weights + final readout activation h to symmetric INT8
    backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
    for name, p in model.named_parameters():
        if p.ndim >= 2:
            p.data.copy_(_q_int8(p.data))
    seq_t = _to_seq(ids, seq_len=128, max_seqs=256)
    eff_toks = seq_t.shape[0] * 128
    eff_bytes = max(raw_bytes * (eff_toks / max(len(ids), 1)), 1.0)
    nll_sum = 0.0
    tok_sum = 0
    model.eval()
    for i in range(0, seq_t.shape[0], 32):
        batch = seq_t[i : i + 32].cuda()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h = _q_int8(model.forward_hidden(batch[:, :-1]).float()).to(torch.bfloat16)
            lg = F.linear(h, model.emb.weight, model.out_bias)
            nll = F.cross_entropy(lg.float().reshape(-1, model.vocab_size), batch[:, 1:].reshape(-1), reduction="sum")
        nll_sum += float(nll.item())
        tok_sum += int(batch[:, 1:].numel())
    model.load_state_dict(backup)
    return float(((nll_sum / max(tok_sum, 1)) / math.log(2.0)) * (eff_toks / eff_bytes))


@torch.no_grad()
def _eval_blimp_and_entity(model: nn.Module, tok: TinyBPETokenizer) -> tuple[float, float]:
    model.eval()
    def _ll(text: str) -> float:
        ids = tok.encode(text)
        if len(ids) < 2:
            return 0.0
        t = torch.tensor([ids], dtype=torch.long, device="cuda")
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lg = model(t[:, :-1]).float()
        lp = F.log_softmax(lg, dim=-1)
        return float(lp.gather(-1, t[:, 1:].unsqueeze(-1)).sum().item())
    blimp_ok = sum(1 for _, g, b in blimp_minimal_pairs() if _ll(g) > _ll(b))
    ent_ok = 0
    for ctx, g, b in entity_consistency_qa_probe():
        c_ids = tok.encode(ctx)
        def _cll(cont: str) -> float:
            full = torch.tensor([c_ids + tok.encode(cont)], dtype=torch.long, device="cuda")
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg = model(full[:, :-1]).float()
            lp = F.log_softmax(lg, dim=-1)
            st = max(0, len(c_ids) - 1)
            return float(lp[:, st:].gather(-1, full[:, 1:].unsqueeze(-1)[:, st:]).sum().item())
        if _cll(g) > _cll(b):
            ent_ok += 1
    return blimp_ok / 100.0, ent_ok / 50.0


@torch.no_grad()
def _eval_conformal(model: nn.Module, tok: TinyBPETokenizer, val_text: str, seed: int) -> float:
    rng = np.random.default_rng(seed)
    id_lines = [ln.strip() for ln in val_text.splitlines() if len(ln.strip()) >= 40][:100]
    ood_lines = ["".join(chr(int(c)) for c in rng.integers(33, 126, size=48)) for _ in range(len(id_lines))]
    def _collect(lines: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        fs, es, ps = [], [], []
        for ln in lines:
            ids = tok.encode(ln)[:64]
            if len(ids) < 4:
                continue
            t = torch.tensor([ids], dtype=torch.long, device="cuda")
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h = model.forward_hidden(t[:, :-1])
                lg = F.linear(h, model.emb.weight, model.out_bias).float()
            pr = F.softmax(lg, dim=-1).clamp(min=1e-9)
            fs.append(h.float().mean(1)[0].cpu().numpy())
            es.append(float(-(pr * torch.log(pr)).sum(-1).mean().item()))
            ce = float(F.cross_entropy(lg.reshape(-1, model.vocab_size), t[:, 1:].reshape(-1)).item())
            ps.append(math.exp(min(ce, 20.0)))
        return np.stack(fs), np.asarray(es), np.asarray(ps)
    id_f, id_e, id_p = _collect(id_lines)
    od_f, od_e, od_p = _collect(ood_lines)
    return ConformalAbstentionGate.eval_ood_auroc(id_f, id_e, id_p, od_f, od_e, od_p)["conformal_auroc"]


def _build_3m(kind: str, vocab_size: int) -> nn.Module:
    if kind == "s2":
        return MultiLayerHelionLM(vocab_size=vocab_size, d_model=256, n_layers=6, core_kind="s2", d_core=192, k_inner=2)
    if kind == "rg_lru":
        return MultiLayerHelionLM(vocab_size=vocab_size, d_model=256, n_layers=5, core_kind="rg_lru", d_core=192, k_inner=2)
    if kind == "gpt":
        return MultiLayerPlainGPT(vocab_size=vocab_size, d_model=256, n_layers=4, n_heads=8, d_ff=512)
    raise ValueError(kind)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--seeds", default="42,43")
    parser.add_argument("--models", default="s2,rg_lru,gpt")
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--vocab-size", type=int, default=4096)
    parser.add_argument("--save-dir", default="checkpoints/p1")
    parser.add_argument("--out", default="results/p1/p1_path_a_scale_pilot.json")
    parser.add_argument("--dag-node", default="n032_p1_path_a_scale_pilot")
    args = parser.parse_args()

    os.environ.setdefault("CUDA_HOME", "/usr/local/cuda")
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    kinds = [m.strip() for m in args.models.split(",") if m.strip()]
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    meter = NVMLMeter(device_index=0)

    tr_text, val_text, meta = load_real_corpus("data/tinystories_10m_train.txt", val_file="data/tinystories_valid.txt")
    tok_path = save_dir / f"tokenizer_bpe{args.vocab_size}.json"
    if tok_path.exists():
        tok = TinyBPETokenizer.load(tok_path)
    else:
        tok = TinyBPETokenizer(tr_text, vocab_size=args.vocab_size)
        tok.save(tok_path)
    ws_ids = tok.whitespace_token_ids()
    tr_ids = tok.encode(tr_text)
    val_ids = tok.encode(val_text)
    print(f"=== P1.2 Path A Scale-Up (~3.1M params, BPE-{tok.vocab_size}, tr_toks={len(tr_ids):,}, val_toks={len(val_ids):,}) ===")

    results: dict[str, Any] = {}
    try:
        for kind in kinds:
            runs = []
            for seed in seeds:
                torch.manual_seed(seed)
                np.random.seed(seed)
                model = _build_3m(kind, tok.vocab_size).cuda()
                n_params = int(sum(p.numel() for p in model.parameters()))
                opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
                seq_len = 128
                bsz = 64
                tr_t = _to_seq(tr_ids, seq_len=seq_len)
                total_toks = args.epochs * tr_t.shape[0] * seq_len
                toks_seen = 0
                best_bpb = 1e9
                best_state = None
                hist = []

                with meter.measure() as meas:
                    for ep in range(args.epochs):
                        perm = torch.randperm(tr_t.shape[0])
                        model.train()
                        for i in range(0, tr_t.shape[0], bsz):
                            prog = min(1.0, toks_seen / float(max(total_toks, 1)))
                            lr_now = args.lr * (0.1 + 0.45 * (1.0 + math.cos(math.pi * prog)))
                            for pg in opt.param_groups:
                                pg["lr"] = lr_now
                            batch = tr_t[perm[i : i + bsz]].to("cuda", non_blocking=True)
                            opt.zero_grad(set_to_none=True)
                            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                                lg = model(batch[:, :-1])
                                loss = F.cross_entropy(lg.float().reshape(-1, tok.vocab_size), batch[:, 1:].reshape(-1))
                            loss.backward()
                            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                            opt.step()
                            toks_seen += int(batch[:, 1:].numel())
                        vbpb, _, _ = _eval_bpb_and_outliers(model, val_ids, meta["val_bytes"], seq_len=128, max_seqs=256)
                        hist.append({"epoch": ep + 1, "val_bpb": round(vbpb, 4)})
                        if vbpb < best_bpb:
                            best_bpb = vbpb
                            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

                assert best_state is not None
                model.load_state_dict(best_state)
                vbpb_f, core_out, read_out = _eval_bpb_and_outliers(model, val_ids, meta["val_bytes"], seq_len=128, max_seqs=256, collect_outliers=True)
                sa_bpb = _eval_scope_a_w8_readout_a8(model, val_ids, meta["val_bytes"])
                blimp, ent_qa = _eval_blimp_and_entity(model, tok)
                conf_auc = _eval_conformal(model, tok, val_text, seed=seed)
                prompt = tok.encode("Once upon a time, there was a little ")
                g_ids, t_rep4 = model.generate(prompt, max_new_tokens=64, temperature=0.7, rep_penalty=1.5, exempt_token_ids=ws_ids)
                sample = tok.decode(g_ids)
                w_rep4 = word_rep4(sample)
                tps = toks_seen / max(meas.wall_seconds, 1e-6)

                ck_file = save_dir / f"{kind}_3m_bpe{tok.vocab_size}_seed{seed}.pt"
                torch.save(best_state, ck_file)
                os.chmod(ck_file, 0o600)

                runs.append({
                    "seed": seed,
                    "param_count": n_params,
                    "history": hist,
                    "best_val_bpb": round(vbpb_f, 4),
                    "scope_a_delta_bpb": round(sa_bpb - vbpb_f, 4),
                    "core_state_outlier_max": round(core_out, 4),
                    "readout_outlier_max": round(read_out, 4),
                    "blimp_acc": round(blimp, 4),
                    "entity_qa_acc": round(ent_qa, 4),
                    "conformal_auroc": round(conf_auc, 4),
                    "tok_rep4": round(t_rep4, 4),
                    "word_rep4": round(w_rep4, 4),
                    "tokens_per_sec": round(tps, 1),
                    "train_wall_s": round(meas.wall_seconds, 2),
                    "train_joules": meas.gpu_joules,
                    "sample_text": sample[:220],
                })
                print(
                    f"  {kind:6s} ({n_params/1e6:.2f}M) s{seed} | BPB={vbpb_f:.3f} | BLiMP={blimp*100:.1f}% | EntQA={ent_qa*100:.1f}% | "
                    f"out={core_out:.2f}x | INT8_A={sa_bpb-vbpb_f:+.4f} | conf={conf_auc:.3f} | {tps/1e3:.0f}K tok/s ({meas.wall_seconds:.1f}s)"
                )
            results[f"{kind}_3m"] = {
                "param_count": runs[0]["param_count"],
                "best_val_bpb_mean": round(float(np.mean([r["best_val_bpb"] for r in runs])), 4),
                "blimp_acc_mean": round(float(np.mean([r["blimp_acc"] for r in runs])), 4),
                "entity_qa_acc_mean": round(float(np.mean([r["entity_qa_acc"] for r in runs])), 4),
                "core_state_outlier_max": round(float(np.max([r["core_state_outlier_max"] for r in runs])), 4),
                "scope_a_delta_bpb_mean": round(float(np.mean([r["scope_a_delta_bpb"] for r in runs])), 4),
                "conformal_auroc_mean": round(float(np.mean([r["conformal_auroc"] for r in runs])), 4),
                "tokens_per_sec_mean": round(float(np.mean([r["tokens_per_sec"] for r in runs])), 1),
                "word_rep4_mean": round(float(np.mean([r["word_rep4"] for r in runs])), 4),
                "sample_seed0": runs[0]["sample_text"],
                "runs": runs,
            }

        payload = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "vocab_size": tok.vocab_size,
            "epochs": args.epochs,
            "seeds": seeds,
            "lr_schedule": "token_cosine",
            "results": results,
        }
        out_path = Path(args.out)
        atomic_write_json(out_path, payload, mode=0o644)

        flat = {f"{k}_bpb": v["best_val_bpb_mean"] for k, v in results.items()}
        flat.update({f"{k}_blimp": v["blimp_acc_mean"] for k, v in results.items()})
        flat.update({f"{k}_out": v["core_state_outlier_max"] for k, v in results.items()})
        DagLogger().record(
            node_id=args.dag_node,
            parent_ids=["n028_a1_token_cosine_ep8", "n031_p1_extrap_and_factorization"],
            stage="p1_path_a_scale_pilot",
            metrics=flat,
            ncu_profile_path=None,
            nvml_ledger_path=str(out_path),
            note=(
                "P1.2 Path A fluency scale-up (~3.1M params, d_model=256, BPE-4K, bf16, token-cosine LR).\n"
                + " | ".join(
                    f"{k}({v['param_count']/1e6:.2f}M): BPB={v['best_val_bpb_mean']:.3f}, BLiMP={v['blimp_acc_mean']*100:.1f}%, "
                    f"EntQA={v['entity_qa_acc_mean']*100:.1f}%, out={v['core_state_outlier_max']:.2f}x, INT8_A={v['scope_a_delta_bpb_mean']:+.4f}"
                    for k, v in results.items()
                )
            ),
        )
        print(f"\nSaved {out_path} and appended DAG node {args.dag_node}.")
    finally:
        meter.close()


if __name__ == "__main__":
    main()
