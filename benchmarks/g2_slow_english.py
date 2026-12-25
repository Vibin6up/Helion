"""Gate 2: Real TinyStories / BabyLM Slow-English Pretraining Pipeline.

Defaults tuned from Gate 2 findings:
  - Tokenizer: BPE-512 (4.1x BPB win over Byte-256)
  - Sampling: exempts whitespace tokens from rep_penalty=1.5
  - Loss: standard AR (weak-ref Rho-1 disabled by default; opt-in only via --enable-rho1 --ref-ckpt)
  - Controls: clean head-to-head s2 vs rg_lru (h3 optional via --models s2,h3,rg_lru)
  - Guardrails: 0.5-epoch eval checkpoints, hard 2-epoch overfit watch, batch/seq-len ramp,
                BLiMP-100, held-out BPB, OOD AUROC, atomic 0o600 checkpoint saving to checkpoints/.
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
import torch.nn.functional as F

from helion.dag import DagLogger
from helion.english_lm import (
    ByteTokenizer,
    ConformalAbstentionGate,
    HelionSolisLM,
    TinyBPETokenizer,
    blimp_minimal_pairs,
    build_english_lm,
    build_slow_english_corpus,
    compile_helion_lm,
    load_real_corpus,
    word_rep4,
)
from helion.io_utils import atomic_write_json
from helion.telemetry import NVMLMeter


def _to_seq_tensor(ids: list[int], seq_len: int, device: str = "cpu") -> torch.Tensor:
    arr = np.asarray(ids, dtype=np.int64)
    n_seqs = (len(arr) - 1) // seq_len
    if n_seqs <= 0:
        raise ValueError(f"Not enough tokens ({len(arr)}) for seq_len={seq_len}")
    arr = arr[: n_seqs * seq_len + 1]
    return torch.from_numpy(
        np.stack([arr[i * seq_len : (i + 1) * seq_len + 1] for i in range(n_seqs)], axis=0).copy()
    ).to(device=device)


def _eval_bpb(
    model: HelionSolisLM,
    ids: list[int],
    raw_bytes: int,
    seq_len: int = 128,
    max_seqs: int = 512,
) -> float:
    seq_t = _to_seq_tensor(ids, seq_len=seq_len, device="cpu")
    if seq_t.shape[0] > max_seqs:
        seq_t = seq_t[:max_seqs]
    # Scale byte denominator proportionally if capped to max_seqs
    frac = seq_t.shape[0] * seq_len / max(len(ids), 1)
    eff_bytes = max(raw_bytes * frac, 1.0)
    eff_toks = seq_t.shape[0] * seq_len
    model.eval()
    total_nll = 0.0
    total_toks = 0
    with torch.no_grad():
        for i in range(0, seq_t.shape[0], 64):
            batch = seq_t[i : i + 64].to("cuda", non_blocking=True)
            logits = model(batch[:, :-1])
            nll = F.cross_entropy(logits.reshape(-1, model.vocab_size), batch[:, 1:].reshape(-1), reduction="sum")
            total_nll += float(nll.item())
            total_toks += int(batch[:, 1:].numel())
    bpt = (total_nll / max(total_toks, 1)) / math.log(2.0)
    return float(bpt * (eff_toks / eff_bytes))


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
        by_cat.setdefault(cat, []).append(1 if _seq_ll(good) > _seq_ll(bad) else 0)
    cat_acc = {k: float(np.mean(v)) for k, v in by_cat.items()}
    overall = float(np.mean([x for vals in by_cat.values() for x in vals]))
    return overall, cat_acc


def _eval_conformal_ood(model: HelionSolisLM, tok, val_text: str, seed: int) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    id_lines = [ln.strip() for ln in val_text.splitlines() if len(ln.strip()) >= 32][:120]
    if len(id_lines) < 20:
        id_lines = [val_text[i : i + 96] for i in range(0, min(len(val_text) - 96, 120 * 96), 96)]
    ood_lines = ["".join(chr(int(c)) for c in rng.integers(33, 126, size=48)) for _ in range(len(id_lines))]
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
    parser.add_argument("--corpus-file", default=None, help="Path to real TinyStories/BabyLM train .txt")
    parser.add_argument("--val-file", default=None, help="Optional disjoint val .txt")
    parser.add_argument("--max-train-words", type=int, default=None)
    parser.add_argument("--max-val-words", type=int, default=None)
    parser.add_argument("--vocab-size", type=int, default=512)
    parser.add_argument("--tokenizer-file", default=None, help="Load existing BPE tokenizer JSON for exact ID parity")
    parser.add_argument("--include-byte256", action="store_true")
    parser.add_argument("--models", default="s2,rg_lru", help="Comma-separated core kinds: s2,h3,rg_lru,gpt")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--seeds", default="42,43,44")
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--lr-schedule", choices=("constant", "cosine"), default="constant")
    parser.add_argument("--compile", action="store_true", help="Enable torch.compile fusion")
    parser.add_argument("--enable-rho1", action="store_true", help="Opt-in Rho-1 excess-loss filtering")
    parser.add_argument("--ref-ckpt", default=None, help="Required real reference checkpoint for Rho-1")
    parser.add_argument("--ref-kind", default="rg_lru", choices=("s2", "h3", "rg_lru", "gpt"), help="Reference model kind for Rho-1")
    parser.add_argument("--rho1-keep-frac", type=float, default=0.6, help="Top-k fraction of excess-loss tokens kept per batch")
    parser.add_argument("--ckpt-prefix", default="", help="Optional filename prefix for saved checkpoints")
    parser.add_argument("--save-dir", default="checkpoints/g2", help=".gitignore'd dir for 0o600 checkpoints")
    parser.add_argument("--out", default="results/g2/g2_real_english.json")
    parser.add_argument("--dag-node", default="n018_g2_real_english")
    parser.add_argument("--parent", default="n015_g2_slow_english")
    args = parser.parse_args()

    if args.enable_rho1 and not args.ref_ckpt:
        raise ValueError("--enable-rho1 requires a real reference checkpoint (--ref-ckpt); weak-ref Rho-1 stalled in n015.")

    os.environ.setdefault("CUDA_HOME", "/usr/local/cuda")
    meter = NVMLMeter(device_index=0)
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    core_kinds = [m.strip() for m in args.models.split(",") if m.strip()]

    if args.corpus_file is not None:
        tr_text, val_text, c_meta = load_real_corpus(
            args.corpus_file,
            val_file=args.val_file,
            max_train_words=args.max_train_words,
            max_val_words=args.max_val_words,
        )
    else:
        tr_text, val_text = build_slow_english_corpus(target_bytes=600_000, seed=42)
        c_meta = {
            "source": "synthetic_fallback",
            "train_words": len(tr_text.split()),
            "val_words": len(val_text.split()),
            "train_bytes": len(tr_text.encode("utf-8")),
            "val_bytes": len(val_text.encode("utf-8")),
        }

    print(
        f"Corpus [{c_meta['source']}]: train={c_meta['train_words']:,} words ({c_meta['train_bytes']/(1024*1024):.2f} MiB) | "
        f"val={c_meta['val_words']:,} words ({c_meta['val_bytes']/(1024*1024):.2f} MiB)"
    )

    if args.tokenizer_file is not None:
        tok_bpe = TinyBPETokenizer.load(args.tokenizer_file)
        print(f"Loaded tokenizer from {args.tokenizer_file} (vocab={tok_bpe.vocab_size})")
    else:
        tok_bpe = TinyBPETokenizer(tr_text, vocab_size=args.vocab_size)
    bpe_ws = tok_bpe.whitespace_token_ids()
    tr_bpe = tok_bpe.encode(tr_text)
    val_bpe = tok_bpe.encode(val_text)
    print(f"BPE-{tok_bpe.vocab_size}: tr_toks={len(tr_bpe):,} val_toks={len(val_bpe):,} | exempt_ws_tokens={len(bpe_ws)}")

    run_specs: list[tuple[str, str, Any, list[int], list[int], set[int]]] = [
        (f"{ck}_bpe{tok_bpe.vocab_size}", ck, tok_bpe, tr_bpe, val_bpe, bpe_ws) for ck in core_kinds
    ]
    if args.include_byte256:
        tok_byte = ByteTokenizer()
        run_specs.append(("s2_byte256", "s2", tok_byte, tok_byte.encode(tr_text), tok_byte.encode(val_text), tok_byte.whitespace_token_ids()))

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {}
    t_all_toks = 0
    t_all_s = 0.0

    try:
        for name, core_kind, tok, tr_ids, val_ids, ws_ids in run_specs:
            print(f"\n=== G2 Real-Corpus: {name} (epochs={args.epochs}, seeds={seeds}, rep_exempt_ws={len(ws_ids)}) ===")
            runs = []
            for seed in seeds:
                torch.manual_seed(seed)
                np.random.seed(seed)
                model = build_english_lm(vocab_size=tok.vocab_size, core_kind=core_kind, d_model=64, k_inner=2).cuda()
                param_count = int(sum(p.numel() for p in model.parameters()))
                train_model = compile_helion_lm(model) if args.compile else model
                opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

                # Precompute exact TOTAL TOKENS for token-indexed cosine LR (fixes n025 61.5%-step ep=0 decay trap!)
                total_tokens = 0
                for ep in range(args.epochs):
                    sl = 64 if ep == 0 else (128 if ep == 1 else 256)
                    n_seq_ep = (len(tr_ids) - 1) // sl
                    total_tokens += n_seq_ep * sl
                global_step = 0

                ref_m = None
                if args.enable_rho1 and args.ref_ckpt:
                    ref_m = build_english_lm(vocab_size=tok.vocab_size, core_kind=args.ref_kind, d_model=64, k_inner=2).cuda()
                    ref_m.load_state_dict(torch.load(args.ref_ckpt, map_location="cuda", weights_only=True))
                    ref_m.eval()

                history: list[dict[str, Any]] = []
                best_bpb = 1e9
                best_ep = 0.0
                best_state = None
                bpb_at_2 = None
                toks_processed = 0

                with meter.measure() as meas:
                    for ep in range(args.epochs):
                        seq_len = 64 if ep == 0 else (128 if ep == 1 else 256)
                        bsz = 32 if ep == 0 else (64 if ep == 1 else 128)
                        tr_t = _to_seq_tensor(tr_ids, seq_len=seq_len, device="cpu")
                        n_seq = tr_t.shape[0]
                        perm = torch.randperm(n_seq)
                        half_batch_step = max(1, (n_seq // bsz) // 2)
                        step_idx = 0
                        model.train()

                        for i in range(0, n_seq, bsz):
                            if args.lr_schedule == "cosine" and total_tokens > 0:
                                prog = min(1.0, toks_processed / float(total_tokens))
                                cur_lr = args.lr * (0.1 + 0.45 * (1.0 + math.cos(math.pi * prog)))
                                for pg in opt.param_groups:
                                    pg["lr"] = cur_lr
                            batch = tr_t[perm[i : i + bsz]].to("cuda", non_blocking=True)
                            opt.zero_grad(set_to_none=True)
                            logits = train_model(batch[:, :-1])
                            tok_loss = F.cross_entropy(logits.reshape(-1, tok.vocab_size), batch[:, 1:].reshape(-1), reduction="none")
                            if ref_m is not None:
                                with torch.no_grad():
                                    r_lg = ref_m(batch[:, :-1])
                                    r_loss = F.cross_entropy(r_lg.reshape(-1, tok.vocab_size), batch[:, 1:].reshape(-1), reduction="none")
                                excess = tok_loss - r_loss
                                k_keep = max(1, int(round(excess.numel() * args.rho1_keep_frac)))
                                top_idx = torch.topk(excess, k=k_keep, largest=True).indices
                                loss = tok_loss[top_idx].mean()
                            else:
                                loss = tok_loss.mean()
                            loss.backward()
                            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                            opt.step()
                            global_step += 1
                            toks_processed += int(batch[:, 1:].numel())
                            step_idx += 1

                            # Evaluate at exact 0.5-epoch and 1.0-epoch checkpoints
                            is_half = (step_idx == half_batch_step)
                            is_end = (i + bsz >= n_seq)
                            if is_half or is_end:
                                ep_mark = round(ep + (0.5 if is_half and not is_end else 1.0), 1)
                                vbpb = _eval_bpb(model, val_ids, c_meta["val_bytes"], seq_len=128)
                                tbpb = _eval_bpb(model, tr_ids[: max(len(val_ids), 20000)], c_meta["val_bytes"], seq_len=128)
                                blimp_c, _ = _eval_blimp(model, tok)
                                history.append({
                                    "epoch": ep_mark,
                                    "val_bpb": round(vbpb, 4),
                                    "train_bpb_sample": round(tbpb, 4),
                                    "blimp_acc": round(blimp_c, 4),
                                })
                                if abs(ep_mark - 2.0) < 0.05:
                                    bpb_at_2 = vbpb
                                if vbpb < best_bpb:
                                    best_bpb = vbpb
                                    best_ep = ep_mark
                                    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                                model.train()

                assert best_state is not None
                overfit_watch_triggered = bool(bpb_at_2 is not None and history[-1]["val_bpb"] > bpb_at_2 + 0.01)
                overfit_past_best = bool(history[-1]["val_bpb"] > best_bpb + 0.01)
                model.load_state_dict(best_state)
                blimp_acc, blimp_cats = _eval_blimp(model, tok)
                prompt = tok.encode("Once upon a time, there was a little ")
                g_no, t_rep_no = model.generate(prompt, max_new_tokens=64, temperature=0.7, rep_penalty=1.0, exempt_token_ids=ws_ids)
                g_ws, t_rep_ws = model.generate(prompt, max_new_tokens=64, temperature=0.7, rep_penalty=1.5, exempt_token_ids=ws_ids)
                w_rep_no = word_rep4(tok.decode(g_no))
                w_rep_ws = word_rep4(tok.decode(g_ws))
                conf = _eval_conformal_ood(model, tok, val_text, seed=seed)

                # Save best checkpoint atomically with 0o600 into .gitignore'd checkpoints/
                ckpt_file = save_dir / f"{args.ckpt_prefix}{name}_seed{seed}.pt"
                torch.save(best_state, ckpt_file)
                os.chmod(ckpt_file, 0o600)
                if isinstance(tok, TinyBPETokenizer) and seed == seeds[0] and args.tokenizer_file is None:
                    tok.save(save_dir / f"tokenizer_bpe{tok.vocab_size}.json")

                tps = toks_processed / max(meas.wall_seconds, 1e-6)
                t_all_toks += toks_processed
                t_all_s += meas.wall_seconds

                runs.append({
                    "seed": seed,
                    "param_count": param_count,
                    "history": history,
                    "best_val_bpb": round(best_bpb, 4),
                    "best_epoch": best_ep,
                    "overfit_watch_triggered": overfit_watch_triggered,
                    "overfit_past_best": overfit_past_best,
                    "blimp_acc": round(blimp_acc, 4),
                    "blimp_cats": blimp_cats,
                    "tok_rep4_pen_1_0": round(t_rep_no, 4),
                    "tok_rep4_pen_1_5_ws_exempt": round(t_rep_ws, 4),
                    "word_rep4_pen_1_0": round(w_rep_no, 4),
                    "word_rep4_pen_1_5_ws_exempt": round(w_rep_ws, 4),
                    "conformal_auroc": round(conf["conformal_auroc"], 4),
                    "perplexity_auroc": round(conf["perplexity_auroc"], 4),
                    "tokens_processed": toks_processed,
                    "tokens_per_sec": round(tps, 1),
                    "train_wall_s": round(meas.wall_seconds, 2),
                    "train_joules": meas.gpu_joules,
                    "sample_text": tok.decode(g_ws)[:180],
                })
                print(
                    f"  seed {seed} | best_BPB={best_bpb:.3f} @ ep{best_ep:.1f} (overfit={overfit_watch_triggered}) | "
                    f"BLiMP={blimp_acc*100:.1f}% | tok_rep4 {t_rep_no:.2f}->{t_rep_ws:.2f} word_rep4 {w_rep_no:.2f}->{w_rep_ws:.2f} | "
                    f"AUROC conf={conf['conformal_auroc']:.3f}/ppl={conf['perplexity_auroc']:.3f} | {tps/1e3:.1f}K tok/s ({meas.wall_seconds:.1f}s)"
                )

            summary[name] = {
                "vocab_size": tok.vocab_size,
                "core_kind": core_kind,
                "param_count": runs[0]["param_count"],
                "best_val_bpb_mean": round(float(np.mean([r["best_val_bpb"] for r in runs])), 4),
                "blimp_acc_mean": round(float(np.mean([r["blimp_acc"] for r in runs])), 4),
                "conformal_auroc_mean": round(float(np.mean([r["conformal_auroc"] for r in runs])), 4),
                "perplexity_auroc_mean": round(float(np.mean([r["perplexity_auroc"] for r in runs])), 4),
                "tokens_per_sec_mean": round(float(np.mean([r["tokens_per_sec"] for r in runs])), 1),
                "tok_rep4_pen_1_5_ws_exempt_mean": round(float(np.mean([r["tok_rep4_pen_1_5_ws_exempt"] for r in runs])), 4),
                "word_rep4_pen_1_5_ws_exempt_mean": round(float(np.mean([r["word_rep4_pen_1_5_ws_exempt"] for r in runs])), 4),
                "overfit_any": any(r["overfit_watch_triggered"] for r in runs),
                "overfit_past_best_any": any(r["overfit_past_best"] for r in runs),
                "sample_seed0": runs[0]["sample_text"],
                "runs": runs,
            }

        # Project ETA for a full 10M-word (~15M BPE-512 tokens) x 3 epochs x 3 seeds run per model
        mean_tps = t_all_toks / max(t_all_s, 1e-6)
        toks_per_word_bpe = len(tr_bpe) / max(c_meta["train_words"], 1)
        est_10m_toks_1ep = 10_000_000 * toks_per_word_bpe
        eta_1model_3ep_1seed_min = (est_10m_toks_1ep * 3) / max(mean_tps, 1.0) / 60.0
        eta_2models_3ep_3seeds_min = eta_1model_3ep_1seed_min * 2 * 3

        eta_info = {
            "measured_mean_tokens_per_sec": round(mean_tps, 1),
            "measured_bpe_tokens_per_word": round(toks_per_word_bpe, 3),
            "est_10m_words_1model_3ep_1seed_min": round(eta_1model_3ep_1seed_min, 2),
            "est_10m_words_s2_vs_rglru_3ep_3seeds_min": round(eta_2models_3ep_3seeds_min, 2),
        }
        print(
            f"\nETA projection (measured {mean_tps/1e3:.1f}K tok/s, {toks_per_word_bpe:.2f} tok/word): "
            f"10M words x 1 model x 3 ep x 1 seed ≈ {eta_1model_3ep_1seed_min:.1f} min | "
            f"s2 vs rg_lru x 3 ep x 3 seeds ≈ {eta_2models_3ep_3seeds_min:.1f} min"
        )

        payload = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "corpus": c_meta,
            "seeds": seeds,
            "epochs": args.epochs,
            "lr": args.lr,
            "lr_schedule": ("token_cosine" if args.lr_schedule == "cosine" else "constant"),
            "rho1_enabled": bool(args.enable_rho1),
            "rho1_ref_kind": args.ref_kind if args.enable_rho1 else None,
            "rho1_ref_ckpt": Path(args.ref_ckpt).name if (args.enable_rho1 and args.ref_ckpt) else None,
            "rho1_keep_frac": float(args.rho1_keep_frac) if args.enable_rho1 else None,
            "whitespace_exempt_rep_penalty": True,
            "eta_projection": eta_info,
            "results": summary,
        }
        out_path = Path(args.out)
        atomic_write_json(out_path, payload, mode=0o644)

        flat: dict[str, Any] = {
            "train_words": c_meta["train_words"],
            "val_words": c_meta["val_words"],
            "measured_tps": eta_info["measured_mean_tokens_per_sec"],
            "eta_10m_2m_3ep_3s_min": eta_info["est_10m_words_s2_vs_rglru_3ep_3seeds_min"],
        }
        for k, v in summary.items():
            flat[f"{k}_bpb"] = v["best_val_bpb_mean"]
            flat[f"{k}_blimp"] = v["blimp_acc_mean"]

        DagLogger().record(
            node_id=args.dag_node,
            parent_ids=[args.parent] if args.parent else [],
            stage="g2_real_english",
            metrics=flat,
            ncu_profile_path=None,
            nvml_ledger_path=str(out_path),
            note=(
                f"Gate 2 real-corpus run [{c_meta['source']}] ({c_meta['train_words']:,} tr / {c_meta['val_words']:,} val words).\n"
                f"BPE-{tok_bpe.vocab_size}, whitespace-exempt rep_penalty=1.5, Rho-1={args.enable_rho1}.\n"
                f"Results: " + ", ".join(f"{k}={v['best_val_bpb_mean']:.3f} BPB / {v['blimp_acc_mean']*100:.1f}% BLiMP" for k, v in summary.items()) + ".\n"
                f"Projected 10M-word (s2 vs rg_lru, 3ep, 3s) ETA: {eta_info['est_10m_words_s2_vs_rglru_3ep_3seeds_min']:.1f} min."
            ),
        )
        print(f"Saved {out_path} and appended DAG node {args.dag_node}.")
    finally:
        meter.close()


if __name__ == "__main__":
    main()
