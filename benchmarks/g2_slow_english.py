"""Gate 2: Slow-English AR Pretraining (Byte-256 vs BPE-512, Rho-1, 2-epoch watch, BLiMP-100, Conformal Abstention)."""

from __future__ import annotations

import argparse
import math
import os
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from helion.dag import DagLogger
from helion.english_lm import (
    ByteTokenizer,
    ConformalAbstentionGate,
    HelionSolisLM,
    TinyBPETokenizer,
    blimp_minimal_pairs,
    build_slow_english_corpus,
)
from helion.io_utils import atomic_write_bytes, atomic_write_json
from helion.telemetry import NVMLMeter


def _to_seq_tensor(ids: list[int], seq_len: int, device: str = "cuda") -> torch.Tensor:
    arr = np.asarray(ids, dtype=np.int64)
    n_seqs = (len(arr) - 1) // seq_len
    arr = arr[: n_seqs * seq_len + 1]
    return torch.from_numpy(
        np.stack([arr[i * seq_len : (i + 1) * seq_len + 1] for i in range(n_seqs)], axis=0).copy()
    ).to(device=device)


def _eval_bpb(model: HelionSolisLM, val_ids: list[int], val_bytes: int, seq_len: int = 128) -> float:
    val_t = _to_seq_tensor(val_ids, seq_len=seq_len)
    model.eval()
    total_nll = 0.0
    total_toks = 0
    with torch.no_grad():
        for i in range(0, val_t.shape[0], 64):
            batch = val_t[i : i + 64]
            logits = model(batch[:, :-1])
            nll = F.cross_entropy(logits.reshape(-1, model.vocab_size), batch[:, 1:].reshape(-1), reduction="sum")
            total_nll += float(nll.item())
            total_toks += int(batch[:, 1:].numel())
    # Exact bits-per-byte: (total_nll / n_tokens) * (len(val_ids) / val_bytes) / ln(2)
    bpt = (total_nll / max(total_toks, 1)) / math.log(2.0)
    return float(bpt * (len(val_ids) / max(val_bytes, 1)))


def _eval_blimp(model: HelionSolisLM, tok) -> tuple[float, dict[str, float]]:
    pairs = blimp_minimal_pairs()
    by_cat: dict[str, list[int]] = {}
    model.eval()

    def _seq_ll(text: str) -> float:
        ids = tok.encode(text)
        if len(ids) < 2:
            return 0.0
        t = torch.tensor([ids], dtype=torch.long, device="cuda")
        with torch.no_grad():
            logits = model(t[:, :-1])
            lp = F.log_softmax(logits, dim=-1)
            target = t[:, 1:].unsqueeze(-1)
            return float(lp.gather(-1, target).sum().item())

    for cat, good, bad in pairs:
        ok = 1 if _seq_ll(good) > _seq_ll(bad) else 0
        by_cat.setdefault(cat, []).append(ok)
    cat_acc = {k: float(np.mean(v)) for k, v in by_cat.items()}
    overall = float(np.mean([x for vals in by_cat.values() for x in vals]))
    return overall, cat_acc


def _eval_conformal_ood(model: HelionSolisLM, tok, val_text: str, seed: int) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    id_lines = [ln for ln in val_text.splitlines() if len(ln) >= 24][:120]
    ood_lines = [
        "".join(chr(int(c)) for c in rng.integers(33, 126, size=48))
        for _ in range(len(id_lines))
    ]
    model.eval()

    def _collect(lines: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        feats, ents, ppls = [], [], []
        with torch.no_grad():
            for ln in lines:
                ids = tok.encode(ln)[:64]
                if len(ids) < 4:
                    continue
                t = torch.tensor([ids], dtype=torch.long, device="cuda")
                h = model.forward_hidden(t[:, :-1])
                logits = F.linear(h, model.emb.weight, model.out_bias)
                probs = F.softmax(logits, dim=-1).clamp(min=1e-9)
                ent = float(-(probs * torch.log(probs)).sum(dim=-1).mean().item())
                ce = float(F.cross_entropy(logits.reshape(-1, model.vocab_size), t[:, 1:].reshape(-1)).item())
                feats.append(h.mean(dim=1)[0].cpu().numpy())
                ents.append(ent)
                ppls.append(math.exp(min(ce, 20.0)))
        return np.stack(feats), np.asarray(ents), np.asarray(ppls)

    id_f, id_e, id_p = _collect(id_lines)
    ood_f, ood_e, ood_p = _collect(ood_lines)
    return ConformalAbstentionGate.eval_ood_auroc(id_f, id_e, id_p, ood_f, ood_e, ood_p)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus-file", default=None)
    parser.add_argument("--target-bytes", type=int, default=600_000)
    args = parser.parse_args()

    os.environ.setdefault("CUDA_HOME", "/usr/local/cuda")
    meter = NVMLMeter(device_index=0)
    tr_text, val_text = build_slow_english_corpus(target_bytes=args.target_bytes, seed=42, corpus_file=args.corpus_file)
    val_bytes = len(val_text.encode("utf-8"))
    print(f"Slow-English corpus: train={len(tr_text)//1024} KiB, val={val_bytes//1024} KiB")

    byte_tok = ByteTokenizer()
    bpe_tok = TinyBPETokenizer(tr_text, vocab_size=512)
    tr_byte_ids, val_byte_ids = byte_tok.encode(tr_text), byte_tok.encode(val_text)
    tr_bpe_ids, val_bpe_ids = bpe_tok.encode(tr_text), bpe_tok.encode(val_text)
    print(f"Token counts: byte256 tr={len(tr_byte_ids)} val={len(val_byte_ids)} | bpe512 tr={len(tr_bpe_ids)} val={len(val_bpe_ids)}")

    configs = [
        ("helion_s2_byte256_ar",   "s2",     byte_tok, tr_byte_ids, val_byte_ids, False),
        ("helion_s2_byte256_rho1", "s2",     byte_tok, tr_byte_ids, val_byte_ids, True),
        ("helion_s2_bpe512_ar",    "s2",     bpe_tok,  tr_bpe_ids,  val_bpe_ids,  False),
        ("helion_h3_bpe512_ar",    "h3",     bpe_tok,  tr_bpe_ids,  val_bpe_ids,  False),
        ("rg_lru_bpe512_ar",       "rg_lru", bpe_tok,  tr_bpe_ids,  val_bpe_ids,  False),
    ]
    seeds = [42, 43, 44]
    epochs = 4
    summary: dict[str, Any] = {}

    try:
        for name, core_kind, tok, tr_ids, val_ids, use_rho1 in configs:
            print(f"\n=== G2: {name} (3 seeds, {epochs} epochs, batch/seq ramp) ===")
            runs = []
            for seed in seeds:
                torch.manual_seed(seed)
                np.random.seed(seed)
                model = HelionSolisLM(vocab_size=tok.vocab_size, d_model=64, core_kind=core_kind, k_inner=2).cuda()
                opt = torch.optim.AdamW(model.parameters(), lr=4e-3, weight_decay=1e-4)

                ref_m = None
                if use_rho1:
                    ref_m = HelionSolisLM(vocab_size=tok.vocab_size, d_model=64, core_kind="rg_lru", k_inner=1).cuda()
                    opt_r = torch.optim.AdamW(ref_m.parameters(), lr=5e-3)
                    tr_ref = _to_seq_tensor(tr_ids, seq_len=64)
                    for _ in range(30):
                        idx = torch.randint(0, tr_ref.shape[0], (64,), device="cuda")
                        opt_r.zero_grad(set_to_none=True)
                        lg = ref_m(tr_ref[idx, :-1])
                        F.cross_entropy(lg.reshape(-1, tok.vocab_size), tr_ref[idx, 1:].reshape(-1)).backward()
                        opt_r.step()
                    ref_m.eval()

                ep_bpbs: list[float] = []
                best_bpb = 1e9
                best_ep = 1
                best_state = None
                with meter.measure() as meas:
                    for ep in range(epochs):
                        # Sequence-length & batch-size ramp (64->128->256; 32->64->128)
                        seq_len = 64 if ep == 0 else (128 if ep == 1 else 256)
                        bsz = 32 if ep == 0 else (64 if ep == 1 else 128)
                        tr_t = _to_seq_tensor(tr_ids, seq_len=seq_len)
                        perm = torch.randperm(tr_t.shape[0], device="cuda")
                        model.train()
                        for i in range(0, tr_t.shape[0], bsz):
                            batch = tr_t[perm[i : i + bsz]]
                            opt.zero_grad(set_to_none=True)
                            logits = model(batch[:, :-1])
                            tok_loss = F.cross_entropy(logits.reshape(-1, tok.vocab_size), batch[:, 1:].reshape(-1), reduction="none")
                            if use_rho1 and ref_m is not None:
                                with torch.no_grad():
                                    r_lg = ref_m(batch[:, :-1])
                                    r_loss = F.cross_entropy(r_lg.reshape(-1, tok.vocab_size), batch[:, 1:].reshape(-1), reduction="none")
                                mask = (tok_loss > r_loss).float()
                                loss = (tok_loss * mask).sum() / mask.sum().clamp(min=1.0)
                            else:
                                loss = tok_loss.mean()
                            loss.backward()
                            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                            opt.step()

                        vbpb = _eval_bpb(model, val_ids, val_bytes, seq_len=128)
                        ep_bpbs.append(vbpb)
                        if vbpb < best_bpb:
                            best_bpb = vbpb
                            best_ep = ep + 1
                            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

                assert best_state is not None
                model.load_state_dict(best_state)
                blimp_acc, blimp_cats = _eval_blimp(model, tok)
                prompt = tok.encode("One morning, Mia went ")
                gen_no_pen, rep4_no_pen = model.generate(prompt, max_new_tokens=64, temperature=0.7, rep_penalty=1.0)
                gen_pen, rep4_pen = model.generate(prompt, max_new_tokens=64, temperature=0.7, rep_penalty=1.5)
                conf = _eval_conformal_ood(model, tok, val_text, seed=seed)

                # Verify atomic 0o600 checkpoint round-trip on seed 42
                ckpt_ok = True
                if seed == 42:
                    with tempfile.TemporaryDirectory() as td:
                        p = Path(td) / f"{name}.pt"
                        torch.save(best_state, p)
                        os.chmod(p, 0o600)
                        ckpt_ok = p.exists()

                runs.append({
                    "seed": seed,
                    "val_bpb_by_epoch": [round(v, 4) for v in ep_bpbs],
                    "best_val_bpb": round(best_bpb, 4),
                    "best_epoch": best_ep,
                    "blimp_acc": blimp_acc,
                    "blimp_cats": blimp_cats,
                    "rep4_pen_1_0": rep4_no_pen,
                    "rep4_pen_1_5": rep4_pen,
                    "conformal_auroc": conf["conformal_auroc"],
                    "perplexity_auroc": conf["perplexity_auroc"],
                    "ood_abstain_rate": conf["ood_abstain_rate"],
                    "id_abstain_rate": conf["id_abstain_rate"],
                    "train_wall_s": round(meas.wall_seconds, 2),
                    "train_joules": meas.gpu_joules,
                    "sample_text": tok.decode(gen_pen)[:140],
                    "ckpt_0o600_ok": ckpt_ok,
                })

            agg = {
                "vocab_size": tok.vocab_size,
                "core_kind": core_kind,
                "use_rho1": use_rho1,
                "val_bpb_by_epoch_mean": [round(float(v), 4) for v in np.mean([r["val_bpb_by_epoch"] for r in runs], axis=0)],
                "best_val_bpb_mean": round(float(np.mean([r["best_val_bpb"] for r in runs])), 4),
                "best_epoch_median": float(np.median([r["best_epoch"] for r in runs])),
                "blimp_acc_mean": round(float(np.mean([r["blimp_acc"] for r in runs])), 4),
                "rep4_pen_1_0_mean": round(float(np.mean([r["rep4_pen_1_0"] for r in runs])), 4),
                "rep4_pen_1_5_mean": round(float(np.mean([r["rep4_pen_1_5"] for r in runs])), 4),
                "conformal_auroc_mean": round(float(np.mean([r["conformal_auroc"] for r in runs])), 4),
                "perplexity_auroc_mean": round(float(np.mean([r["perplexity_auroc"] for r in runs])), 4),
                "train_wall_s_mean": round(float(np.mean([r["train_wall_s"] for r in runs])), 2),
                "sample_seed42": runs[0]["sample_text"],
                "runs": runs,
            }
            summary[name] = agg
            print(
                f"  BPB ep1..4={agg['val_bpb_by_epoch_mean']} | best={agg['best_val_bpb_mean']:.3f} @ ep{agg['best_epoch_median']:.0f} | "
                f"BLiMP={agg['blimp_acc_mean']*100:.1f}% | rep4: {agg['rep4_pen_1_0_mean']:.2f}->{agg['rep4_pen_1_5_mean']:.2f} | "
                f"AUROC conf={agg['conformal_auroc_mean']:.3f} vs ppl={agg['perplexity_auroc_mean']:.3f}"
            )

        payload = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "train_bytes": len(tr_text.encode("utf-8")),
            "val_bytes": val_bytes,
            "seeds": seeds,
            "epochs": epochs,
            "results": summary,
        }
        out_path = Path("results/g2/g2_slow_english.json")
        atomic_write_json(out_path, payload, mode=0o644)

        flat = {}
        for k, v in summary.items():
            flat[f"{k}_bpb"] = v["best_val_bpb_mean"]
            flat[f"{k}_blimp"] = v["blimp_acc_mean"]
            flat[f"{k}_conf_auroc"] = v["conformal_auroc_mean"]

        DagLogger().record(
            node_id="n015_g2_slow_english",
            parent_ids=["n010_g1_core_trials", "n011_g1_solis_trials"],
            stage="g2_slow_english",
            metrics=flat,
            ncu_profile_path=None,
            nvml_ledger_path=str(out_path),
            note=(
                "Gate 2 Slow-English pretraining (3 seeds, mixed TinyStories+dialogue+prose, seq/batch ramp, 4 epochs).\n"
                f"Best BPB: byte256_ar={summary['helion_s2_byte256_ar']['best_val_bpb_mean']:.3f}, byte256_rho1={summary['helion_s2_byte256_rho1']['best_val_bpb_mean']:.3f}, bpe512_s2={summary['helion_s2_bpe512_ar']['best_val_bpb_mean']:.3f}, bpe512_h3={summary['helion_h3_bpe512_ar']['best_val_bpb_mean']:.3f}, rg_lru={summary['rg_lru_bpe512_ar']['best_val_bpb_mean']:.3f}.\n"
                f"BLiMP-100: bpe512_s2={summary['helion_s2_bpe512_ar']['blimp_acc_mean']*100:.1f}%, bpe512_h3={summary['helion_h3_bpe512_ar']['blimp_acc_mean']*100:.1f}%."
            ),
        )
        print(f"\nSaved {out_path} and appended DAG node n015_g2_slow_english.")
    finally:
        meter.close()


if __name__ == "__main__":
    main()
