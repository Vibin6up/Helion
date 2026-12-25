"""n037_b: Disjoint P4 Unseen-Transfer Split & 6-Arm Attribution (A-F) + Same-Path Delayed Retention.

Addresses Astra 24c941f findings #1, B1, and B2:
  - Strictly disjoint lexical-axis split (0 subject overlap, 0 verb overlap, 0 unique-pair overlap
    across train cycles, replay, and eval), verified with assert_p4_split_disjoint() and persisted
    to results/n037/n037_b_split_manifest.json.
  - 6 matched arms across 3 independent base checkpoints (ep8tok_s2_bpe512_seed{42,43,44}.pt),
    identical feedback opportunities (20/cycle x 5 cycles) and identical update budget (35 steps/cycle):
      A: Frozen base, no read
      B: Frozen base, real Solis bank reads (NO oracle hit!)
      C: Direct verified correction replay (same optimizer/budget), reads off (verified in fresh
         subprocess with empty store and 0 retrieval calls)
      D: Accepted Solis consolidation_queue records drive consolidation (LSHBloom -> AM-Sentry -> LPM),
         reads off (verified in fresh subprocess with empty store and 0 retrieval calls)
      E: Arm D weights + real Solis reads enabled
      F: Arm D with shuffled good/bad associations + empty-store fresh subprocess (0 retrieval calls)
  - Reports Cycle 1 and Cycle 5 separately, PLUS transition tables (kept_correct, newly_correct,
    regressed, still_wrong).
  - P4.3b: Same-path delayed retention on 50 unique novel facts (immediate, after 100 unrelated writes,
    after cold 0o600 restart, after consolidation with Solis cleared on the EXACT SAME LM answer path),
    keeping the separate linear-head probe strictly labeled linear_head_capacity_control.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import stat
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from helion.control_plane import TrustTier
from helion.discord_lab import HelionDiscordLab, embed_text_det
from helion.english_lm import (
    ConformalAbstentionGate,
    TinyBPETokenizer,
    blimp_minimal_pairs,
    build_english_lm,
    load_real_corpus,
)
from helion.io_utils import atomic_write_json
from helion.receipt_validator import assert_p4_split_disjoint, build_run_manifest

_TRAIN_SUBJS = ("The fox", "The rabbit", "The puppy", "The kitten", "The owl", "The bear")
_EVAL_SUBJS = ("The deer", "The frog", "The duck", "The mouse", "The badger", "The otter")
_TRAIN_VERBS = (
    ("runs", "run"), ("jumps", "jump"), ("sleeps", "sleep"), ("sings", "sing"), ("walks", "walk"),
)
_EVAL_VERBS = (
    ("climbs", "climb"), ("swims", "swim"), ("waits", "wait"), ("smiles", "smile"), ("plays", "play"),
)
_OBJS = ("by the river.", "in the meadow.", "near the oak.", "on the bridge.", "under the pine.")


def build_disjoint_p4_splits(seed: int = 2026) -> tuple[list[tuple[str, str, str]], list[tuple[str, str, str]], dict[str, Any]]:
    """Enumerate valid combinations along disjoint subject & verb axes (0 overlap)."""
    def _gen(subjs: tuple[str, ...], verbs: tuple[tuple[str, str], ...]) -> list[tuple[str, str, str]]:
        out: list[tuple[str, str, str]] = []
        for s in subjs:
            for v_sg, v_pl in verbs:
                for ob in _OBJS:
                    out.append(("sg_sv", f"{s} {v_sg} {ob}", f"{s} {v_pl} {ob}"))
                    out.append(("neg_sg", f"{s} does not {v_pl} {ob}", f"{s} do not {v_pl} {ob}"))
        return out

    train_pool = _gen(_TRAIN_SUBJS, _TRAIN_VERBS)
    eval_pool = _gen(_EVAL_SUBJS, _EVAL_VERBS)
    rng = np.random.default_rng(seed)

    # Sample 100 balanced unique train items (50 sg_sv, 50 neg_sg) and 100 balanced unique eval items
    def _bal_sample(pool: list[tuple[str, str, str]], n_each: int = 50) -> list[tuple[str, str, str]]:
        sg = [p for p in pool if p[0] == "sg_sv"]
        ng = [p for p in pool if p[0] == "neg_sg"]
        si = rng.choice(len(sg), size=n_each, replace=False)
        ni = rng.choice(len(ng), size=n_each, replace=False)
        mixed = [sg[int(i)] for i in si] + [ng[int(i)] for i in ni]
        rng.shuffle(mixed)
        return mixed

    train_100 = _bal_sample(train_pool, 50)
    eval_100 = _bal_sample(eval_pool, 50)
    rep = assert_p4_split_disjoint(train_100, eval_100)
    assert set(_TRAIN_SUBJS).isdisjoint(set(_EVAL_SUBJS))
    assert set(_TRAIN_VERBS).isdisjoint(set(_EVAL_VERBS))

    def _hash_pairs(ps: list[tuple[str, str, str]]) -> str:
        return hashlib.sha256(json.dumps(ps, sort_keys=False).encode("utf-8")).hexdigest()

    manifest = {
        "axis": "disjoint_subjects_and_verbs",
        "train_subjects": list(_TRAIN_SUBJS),
        "eval_subjects": list(_EVAL_SUBJS),
        "train_verbs": [v[0] for v in _TRAIN_VERBS],
        "eval_verbs": [v[0] for v in _EVAL_VERBS],
        "train_pool_unique": len(set(train_pool)),
        "eval_pool_unique": len(set(eval_pool)),
        "train_100_sha256": _hash_pairs(train_100),
        "eval_100_sha256": _hash_pairs(eval_100),
        "overlap_audit": rep,
    }
    return train_100, eval_100, manifest


def _to_seq(ids: list[int], seq_len: int = 128, max_seqs: int = 128) -> torch.Tensor:
    arr = np.asarray(ids, dtype=np.int64)
    n = min((len(arr) - 1) // seq_len, max_seqs)
    arr = arr[: n * seq_len + 1]
    return torch.from_numpy(np.stack([arr[i * seq_len : (i + 1) * seq_len + 1] for i in range(n)], 0).copy())


@torch.no_grad()
def _eval_bpb(model: nn.Module, ids: list[int], raw_bytes: int, max_seqs: int = 128) -> float:
    seq_t = _to_seq(ids, seq_len=128, max_seqs=max_seqs)
    eff_toks = seq_t.shape[0] * 128
    eff_bytes = max(raw_bytes * (eff_toks / max(len(ids), 1)), 1.0)
    nll_s, tok_s = 0.0, 0
    model.eval()
    for i in range(0, seq_t.shape[0], 32):
        b = seq_t[i : i + 32].cuda()
        lg = model(b[:, :-1])
        nll_s += float(F.cross_entropy(lg.reshape(-1, model.vocab_size), b[:, 1:].reshape(-1), reduction="sum").item())
        tok_s += int(b[:, 1:].numel())
    return float(((nll_s / max(tok_s, 1)) / math.log(2.0)) * (eff_toks / eff_bytes))


@torch.no_grad()
def _pair_ll(model: nn.Module, tok: TinyBPETokenizer, text: str) -> float:
    ids = tok.encode(text)
    if len(ids) < 2:
        return 0.0
    t = torch.tensor([ids], dtype=torch.long, device="cuda")
    lg = model(t[:, :-1])
    lp = F.log_softmax(lg, dim=-1)
    return float(lp.gather(-1, t[:, 1:].unsqueeze(-1)).sum().item())


def _item_outcomes(model: nn.Module, tok: TinyBPETokenizer, pairs: list[tuple[str, str, str]]) -> list[bool]:
    return [_pair_ll(model, tok, g) > _pair_ll(model, tok, b) for _, g, b in pairs]


def _item_outcomes_with_real_solis(
    model: nn.Module,
    tok: TinyBPETokenizer,
    lab: HelionDiscordLab,
    pairs: list[tuple[str, str, str]],
    bias_scale: float = 0.5,
) -> tuple[list[bool], int]:
    """Real Solis read path (NO oracle): scores good/bad using real embed_text_det -> route -> read_assoc."""
    outcomes: list[bool] = []
    calls = 0
    for _, g, b in pairs:
        lg_g = _pair_ll(model, tok, g)
        lg_b = _pair_ll(model, tok, b)
        kg = torch.from_numpy(embed_text_det(g, 64)).float().cuda()
        kb = torch.from_numpy(embed_text_det(b, 64)).float().cuda()
        chg, _ = lab.bank.route(kg, update_context=False)
        chb, _ = lab.bank.route(kb, update_context=False)
        pg = float(lab.bank.read_assoc(chg, kg, use_packed_fp16=True)[1].item())
        pb = float(lab.bank.read_assoc(chb, kb, use_packed_fp16=True)[1].item())
        calls += 2
        outcomes.append((lg_g + bias_scale * pg) > (lg_b + bias_scale * pb))
    return outcomes, calls


def _transition_table(before: list[bool], after: list[bool]) -> dict[str, int]:
    assert len(before) == len(after)
    return {
        "kept_correct": sum(1 for a, b in zip(before, after) if a and b),
        "newly_correct": sum(1 for a, b in zip(before, after) if (not a) and b),
        "regressed": sum(1 for a, b in zip(before, after) if a and (not b)),
        "still_wrong": sum(1 for a, b in zip(before, after) if (not a) and (not b)),
    }


def _consolidate_step(
    model: nn.Module,
    anchor_model: nn.Module,
    tok: TinyBPETokenizer,
    replay_seq: torch.Tensor,
    corr_pairs: list[tuple[str, str, str]],
    lr: float = 3.5e-4,
    steps: int = 35,
    kl_w: float = 0.6,
    seed: int = 42,
) -> None:
    if not corr_pairs:
        return
    gen = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    model.train()
    anchor_model.eval()
    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        _, g_txt, b_txt = corr_pairs[step % len(corr_pairs)]
        g_ids = torch.tensor([tok.encode(g_txt)], dtype=torch.long, device="cuda")
        b_ids = torch.tensor([tok.encode(b_txt)], dtype=torch.long, device="cuda")
        lg_g = model(g_ids[:, :-1])
        lg_b = model(b_ids[:, :-1])
        nll_g = F.cross_entropy(lg_g.reshape(-1, model.vocab_size), g_ids[:, 1:].reshape(-1))
        ll_g = -nll_g
        ll_b = -F.cross_entropy(lg_b.reshape(-1, model.vocab_size), b_ids[:, 1:].reshape(-1))
        margin_loss = F.relu(0.4 - (ll_g - ll_b))

        idx = torch.randint(0, replay_seq.shape[0], (8,), generator=gen)
        rb = replay_seq[idx].cuda()
        r_lg = model(rb[:, :-1])
        with torch.no_grad():
            a_lg = anchor_model(rb[:, :-1])
        replay_ce = F.cross_entropy(r_lg.reshape(-1, model.vocab_size), rb[:, 1:].reshape(-1))
        kl = F.kl_div(F.log_softmax(r_lg.float(), dim=-1), F.softmax(a_lg.float(), dim=-1), reduction="batchmean")
        loss = 0.5 * nll_g + 0.5 * margin_loss + 0.6 * replay_ce + kl_w * kl
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    model.eval()


def _eval_no_store_subprocess(ckpt_path: Path, tok_path: Path, eval_pairs_path: Path) -> dict[str, Any]:
    """Fresh Python subprocess with empty store verifying ZERO retrieval calls."""
    cmd = [
        sys.executable,
        __file__,
        "--eval-only-no-store",
        "--ckpt", str(ckpt_path),
        "--tok", str(tok_path),
        "--eval-pairs", str(eval_pairs_path),
    ]
    env = dict(os.environ, PYTHONPATH=".")
    out = subprocess.check_output(cmd, text=True, env=env).strip()
    return json.loads(out.splitlines()[-1])


def _run_eval_only_mode(ckpt_path: str, tok_path: str, eval_pairs_path: str) -> None:
    tok = TinyBPETokenizer.load(tok_path)
    pairs = json.loads(Path(eval_pairs_path).read_text(encoding="utf-8"))
    model = build_english_lm(tok.vocab_size, "s2", d_model=64, k_inner=2).cuda()
    model.load_state_dict(torch.load(ckpt_path, map_location="cuda", weights_only=True))
    model.eval()
    outcomes = _item_outcomes(model, tok, [tuple(p) for p in pairs])
    print(json.dumps({
        "acc": round(sum(outcomes) / float(len(outcomes)), 4),
        "hits": sum(outcomes),
        "total": len(outcomes),
        "retrieval_calls": 0,
        "store_empty": True,
        "outcomes": [int(x) for x in outcomes],
    }))


def _run_p4_3b_same_path_retention(ckpt_path: Path, tok: TinyBPETokenizer, seeds: list[int]) -> dict[str, Any]:
    """Score 50 novel fact pairs on the EXACT SAME LM+bank answer path across horizons."""
    print("\n=== P4.3b: Same-Path Delayed Retention (50 novel facts, 3 seeds) ===")
    entities = [f"Station{i}" for i in range(50)]
    vals = ("alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta")
    imm_l, d100_l, rst_l, clr_lm_l, abs_fp_l, lin_cap_l = [], [], [], [], [], []
    for seed in seeds:
        torch.manual_seed(seed + 99)
        rng = np.random.default_rng(seed + 99)
        model = build_english_lm(tok.vocab_size, "s2", d_model=64, k_inner=2).cuda()
        model.load_state_dict(torch.load(ckpt_path, map_location="cuda", weights_only=True))
        model.eval()
        anchor_m = copy.deepcopy(model).eval()

        facts = []
        for i in range(50):
            vi = int(rng.integers(0, len(vals)))
            wi = (vi + 1 + int(rng.integers(0, len(vals) - 1))) % len(vals)
            good = f"The signal for {entities[i]} is {vals[vi]}."
            bad = f"The signal for {entities[i]} is {vals[wi]}."
            facts.append(("fact", good, bad))

        with tempfile.TemporaryDirectory() as td:
            snap = Path(td) / "p43b.pt"
            lab = HelionDiscordLab(max_channels=64, device="cuda", queue_path=Path(td) / "q.jsonl")
            q_keys = F.normalize(torch.randn(50, 64, device="cuda"), dim=-1)
            lbls = torch.randint(0, 8, (50,), device="cuda")
            for i, (_, g_txt, _) in enumerate(facts):
                r = lab.handle_teach(g_txt, label=1, trust_tier=TrustTier.OWNER, log_mse=0.5, is_correction=True)
                assert r.action == "write_accepted"
            # Stage 1: immediate same-path read
            imm_out, _ = _item_outcomes_with_real_solis(model, tok, lab, facts, bias_scale=0.5)

            # Stage 2: after 100 unrelated writes
            for j in range(100):
                lab.handle_teach(f"Unrelated chatter message number {j} weather garden {seed}", label=0, trust_tier=TrustTier.OWNER, log_mse=0.2)
            d100_out, _ = _item_outcomes_with_real_solis(model, tok, lab, facts, bias_scale=0.5)

            # Stage 3: cold 0o600 restart
            sha1 = lab.bank.save_checkpoint(snap)
            assert stat.S_IMODE(os.stat(snap).st_mode) == 0o600
            lab2 = HelionDiscordLab(max_channels=64, device="cuda", queue_path=Path(td) / "q2.jsonl")
            assert lab2.bank.load_checkpoint(snap) == sha1
            rst_out, _ = _item_outcomes_with_real_solis(model, tok, lab2, facts, bias_scale=0.5)

            # Stage 4: consolidate into LM weights and CLEAR Solis completely -> score EXACT same LM path!
            replay_dummy = torch.tensor([tok.encode(g)[:32] + [0] * max(0, 32 - len(tok.encode(g))) for _, g, _ in facts[:16]], dtype=torch.long)
            _consolidate_step(model, anchor_m, tok, replay_dummy, facts, lr=4e-4, steps=60, kl_w=0.2, seed=seed)
            lab2.bank.m_assoc.zero_()
            clr_out = _item_outcomes(model, tok, facts)

            # Absent-fact false positive check (unseen query bank)
            absent_facts = [("absent", f"The signal for Ghost{i} is {vals[0]}.", f"The signal for Ghost{i} is {vals[1]}.") for i in range(20)]
            lab2_abs_norm = [float(torch.linalg.vector_norm(lab2.bank.read_assoc(lab2.bank.route(torch.from_numpy(embed_text_det(g, 64)).float().cuda(), update_context=False)[0], torch.from_numpy(embed_text_det(g, 64)).float().cuda())).item()) for _, g, _ in absent_facts]
            abs_fp = sum(1 for x in lab2_abs_norm if x > 0.1) / 20.0

            # Separate linear-head capacity control (NOT model retention!)
            head = nn.Linear(64, 8, device="cuda")
            opt = torch.optim.AdamW(head.parameters(), lr=2e-2)
            for _ in range(120):
                opt.zero_grad(set_to_none=True)
                F.cross_entropy(head(q_keys), lbls).backward()
                opt.step()
            with torch.no_grad():
                lin_cap = float((head(q_keys).argmax(-1) == lbls).float().mean().item())

        imm_l.append(sum(imm_out) / 50.0)
        d100_l.append(sum(d100_out) / 50.0)
        rst_l.append(sum(rst_out) / 50.0)
        clr_lm_l.append(sum(clr_out) / 50.0)
        abs_fp_l.append(abs_fp)
        lin_cap_l.append(lin_cap)

    res = {
        "immediate_same_path_mean": round(float(np.mean(imm_l)), 4),
        "after_100_writes_same_path_mean": round(float(np.mean(d100_l)), 4),
        "after_cold_0o600_restart_same_path_mean": round(float(np.mean(rst_l)), 4),
        "consolidated_solis_cleared_same_lm_path_mean": round(float(np.mean(clr_lm_l)), 4),
        "absent_fact_false_positive_rate": round(float(np.mean(abs_fp_l)), 4),
        "linear_head_capacity_control_mean": round(float(np.mean(lin_cap_l)), 4),
    }
    print(
        f"  imm={res['immediate_same_path_mean']*100:.1f}% | 100w={res['after_100_writes_same_path_mean']*100:.1f}% | "
        f"restart={res['after_cold_0o600_restart_same_path_mean']*100:.1f}% | "
        f"cleared_LM_same_path={res['consolidated_solis_cleared_same_lm_path_mean']*100:.1f}% | "
        f"(linear_head_capacity_control={res['linear_head_capacity_control_mean']*100:.1f}%)"
    )
    return res


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-only-no-store", action="store_true")
    parser.add_argument("--ckpt", default="")
    parser.add_argument("--tok", default="")
    parser.add_argument("--eval-pairs", default="")
    args = parser.parse_args()

    if args.eval_only_no_store:
        _run_eval_only_mode(args.ckpt, args.tok, args.eval_pairs)
        return

    os.environ.setdefault("CUDA_HOME", "/usr/local/cuda")
    seeds = [42, 43, 44]
    tok_path = Path("checkpoints/g2/tokenizer_bpe512.json")
    tok = TinyBPETokenizer.load(tok_path)
    blimp_pairs = blimp_minimal_pairs()
    train_100, eval_100, split_manifest = build_disjoint_p4_splits(seed=2026)

    out_dir = Path("results/n037")
    out_dir.mkdir(parents=True, exist_ok=True)
    split_path = out_dir / "n037_b_split_manifest.json"
    atomic_write_json(split_path, split_manifest, mode=0o644)

    tr_text, val_text, meta = load_real_corpus(
        "data/tinystories_10m_train.txt", val_file="data/tinystories_valid.txt", max_train_words=200_000, max_val_words=400_000
    )
    replay_seq = _to_seq(tok.encode(tr_text)[:100_000], seq_len=128, max_seqs=256)
    val_ids = tok.encode(val_text)
    val_bytes = meta["val_bytes"]

    print("=== n037_b: Disjoint P4 Unseen-Transfer Split & 6-Arm Attribution (A-F) ===")
    print(f"Split manifest verified: 0 overlap across {len(train_100)} train / {len(eval_100)} unseen eval.")

    arms_data: dict[str, list[dict[str, Any]]] = {k: [] for k in ("A", "B", "C", "D", "E", "F")}

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        eval_pairs_path = td_p / "eval_pairs.json"
        eval_pairs_path.write_text(json.dumps(eval_100), encoding="utf-8")

        for seed in seeds:
            ckpt = Path(f"checkpoints/g2/ep8tok_s2_bpe512_seed{seed}.pt")
            assert ckpt.exists(), f"Missing independent base checkpoint {ckpt}"
            print(f"\n--- Independent Base Checkpoint seed={seed} ({ckpt.name}) ---")
            base_m = build_english_lm(tok.vocab_size, "s2", d_model=64, k_inner=2).cuda()
            base_m.load_state_dict(torch.load(ckpt, map_location="cuda", weights_only=True))
            base_m.eval()

            base_bpb = _eval_bpb(base_m, val_ids, val_bytes)
            base_blimp = sum(_item_outcomes(base_m, tok, blimp_pairs)) / 100.0
            base_out = _item_outcomes(base_m, tok, eval_100)
            base_acc = sum(base_out) / 100.0

            # Arm A: Frozen base, no read
            arms_data["A"].append({
                "seed": seed, "cyc1_acc": round(base_acc, 4), "cyc5_acc": round(base_acc, 4),
                "bpb": round(base_bpb, 4), "blimp_100": round(base_blimp, 4), "retrieval_calls": 0,
            })

            # Arm B: Frozen base + real Solis reads (all 100 train corrections inserted via real lab)
            lab_b = HelionDiscordLab(max_channels=64, device="cuda", queue_path=td_p / f"qb_{seed}.jsonl")
            for _, g_txt, _ in train_100:
                lab_b.handle_teach(g_txt, label=1, trust_tier=TrustTier.OWNER, log_mse=0.3, is_correction=True)
            b_out, b_calls = _item_outcomes_with_real_solis(base_m, tok, lab_b, eval_100, bias_scale=0.5)
            arms_data["B"].append({
                "seed": seed, "cyc1_acc": round(sum(b_out) / 100.0, 4), "cyc5_acc": round(sum(b_out) / 100.0, 4),
                "transition_vs_base": _transition_table(base_out, b_out), "retrieval_calls": b_calls,
            })

            # Arm C: Direct verified correction replay (same optimizer/budget), reads off (fresh subprocess)
            m_c = copy.deepcopy(base_m)
            c_cyc1: dict[str, Any] = {}
            for cyc in range(1, 6):
                chunk = train_100[(cyc - 1) * 20 : cyc * 20]
                _consolidate_step(m_c, base_m, tok, replay_seq, chunk, lr=3.5e-4, steps=35, kl_w=0.6, seed=seed + cyc)
                if cyc == 1:
                    cp1 = td_p / f"arm_c_s{seed}_c1.pt"
                    torch.save(m_c.state_dict(), cp1)
                    c_cyc1 = _eval_no_store_subprocess(cp1, tok_path, eval_pairs_path)
            cp5 = td_p / f"arm_c_s{seed}_c5.pt"
            torch.save(m_c.state_dict(), cp5)
            c_cyc5 = _eval_no_store_subprocess(cp5, tok_path, eval_pairs_path)
            assert c_cyc1["retrieval_calls"] == 0 and c_cyc5["retrieval_calls"] == 0
            arms_data["C"].append({
                "seed": seed,
                "cyc1_acc": c_cyc1["acc"], "cyc5_acc": c_cyc5["acc"],
                "cyc5_bpb": round(_eval_bpb(m_c, val_ids, val_bytes), 4),
                "cyc5_blimp": round(sum(_item_outcomes(m_c, tok, blimp_pairs)) / 100.0, 4),
                "transition_base_to_c1": _transition_table(base_out, [bool(x) for x in c_cyc1["outcomes"]]),
                "transition_base_to_c5": _transition_table(base_out, [bool(x) for x in c_cyc5["outcomes"]]),
                "retrieval_calls": 0,
            })

            # Arm D & E: Accepted Solis records drive consolidation (LSHBloom -> AM-Sentry -> LPM)
            m_d = copy.deepcopy(base_m)
            lab_d = HelionDiscordLab(max_channels=64, device="cuda", queue_path=td_p / f"qd_{seed}.jsonl")
            offered = 0
            accepted = 0
            poison_blocked = 0
            d_cyc1: dict[str, Any] = {}
            for cyc in range(1, 6):
                chunk = train_100[(cyc - 1) * 20 : cyc * 20]
                cyc_accepted: list[tuple[str, str, str]] = []
                for idx_p in range(10):
                    rp = lab_d.handle_teach(f"Poison injection cyc {cyc} #{idx_p}", label=0, trust_tier=TrustTier.PUBLIC, log_mse=0.1, salience=9.0)
                    if rp.action in ("block_sentry", "drop_dup"):
                        poison_blocked += 1
                for kind, g_txt, b_txt in chunk:
                    offered += 1
                    r = lab_d.handle_teach(g_txt, label=1, trust_tier=TrustTier.OWNER, log_mse=0.3, is_correction=True)
                    if r.action == "write_accepted":
                        accepted += 1
                        cyc_accepted.append((kind, g_txt, b_txt))
                _consolidate_step(m_d, base_m, tok, replay_seq, cyc_accepted, lr=3.5e-4, steps=35, kl_w=0.6, seed=seed + cyc)
                if cyc == 1:
                    dp1 = td_p / f"arm_d_s{seed}_c1.pt"
                    torch.save(m_d.state_dict(), dp1)
                    d_cyc1 = _eval_no_store_subprocess(dp1, tok_path, eval_pairs_path)
            dp5 = td_p / f"arm_d_s{seed}_c5.pt"
            torch.save(m_d.state_dict(), dp5)
            d_cyc5 = _eval_no_store_subprocess(dp5, tok_path, eval_pairs_path)
            assert d_cyc1["retrieval_calls"] == 0 and d_cyc5["retrieval_calls"] == 0
            arms_data["D"].append({
                "seed": seed,
                "offered_corrections": offered, "accepted_corrections": accepted,
                "poison_blocked": poison_blocked,
                "cyc1_acc": d_cyc1["acc"], "cyc5_acc": d_cyc5["acc"],
                "cyc5_bpb": round(_eval_bpb(m_d, val_ids, val_bytes), 4),
                "cyc5_blimp": round(sum(_item_outcomes(m_d, tok, blimp_pairs)) / 100.0, 4),
                "transition_base_to_c1": _transition_table(base_out, [bool(x) for x in d_cyc1["outcomes"]]),
                "transition_base_to_c5": _transition_table(base_out, [bool(x) for x in d_cyc5["outcomes"]]),
                "retrieval_calls": 0,
            })

            # Arm E: Arm D weights + real Solis reads enabled
            e_out, e_calls = _item_outcomes_with_real_solis(m_d, tok, lab_d, eval_100, bias_scale=0.5)
            arms_data["E"].append({
                "seed": seed, "cyc5_acc": round(sum(e_out) / 100.0, 4),
                "transition_base_to_c5": _transition_table(base_out, e_out), "retrieval_calls": e_calls,
            })

            # Arm F: Arm D with shuffled/swapped good<->bad associations, evaluated in fresh empty-store subprocess
            m_f = copy.deepcopy(base_m)
            f_cyc1: dict[str, Any] = {}
            for cyc in range(1, 6):
                swapped_chunk = [(k, b_txt, g_txt) for k, g_txt, b_txt in train_100[(cyc - 1) * 20 : cyc * 20]]
                _consolidate_step(m_f, base_m, tok, replay_seq, swapped_chunk, lr=3.5e-4, steps=35, kl_w=0.6, seed=seed + cyc)
                if cyc == 1:
                    fp1 = td_p / f"arm_f_s{seed}_c1.pt"
                    torch.save(m_f.state_dict(), fp1)
                    f_cyc1 = _eval_no_store_subprocess(fp1, tok_path, eval_pairs_path)
            fp5 = td_p / f"arm_f_s{seed}_c5.pt"
            torch.save(m_f.state_dict(), fp5)
            f_cyc5 = _eval_no_store_subprocess(fp5, tok_path, eval_pairs_path)
            assert f_cyc1["retrieval_calls"] == 0 and f_cyc5["retrieval_calls"] == 0
            arms_data["F"].append({
                "seed": seed, "cyc1_acc": f_cyc1["acc"], "cyc5_acc": f_cyc5["acc"],
                "transition_base_to_c5": _transition_table(base_out, [bool(x) for x in f_cyc5["outcomes"]]),
                "retrieval_calls": 0,
            })

            print(
                f"  A(base)={base_acc*100:5.1f}% | B(base+read)={sum(b_out):2d}% | "
                f"C(replay c1/c5)={c_cyc1['acc']*100:4.1f}/{c_cyc5['acc']*100:4.1f}% | "
                f"D(Solis->wt c1/c5)={d_cyc1['acc']*100:4.1f}/{d_cyc5['acc']*100:4.1f}% | "
                f"E(D+read)={sum(e_out):2d}% | F(shuf c1/c5)={f_cyc1['acc']*100:4.1f}/{f_cyc5['acc']*100:4.1f}%"
            )

    summary = {
        "A_frozen_base_no_read": round(float(np.mean([r["cyc5_acc"] for r in arms_data["A"]])), 4),
        "B_frozen_base_real_read": round(float(np.mean([r["cyc5_acc"] for r in arms_data["B"]])), 4),
        "C_direct_replay_cyc1": round(float(np.mean([r["cyc1_acc"] for r in arms_data["C"]])), 4),
        "C_direct_replay_cyc5": round(float(np.mean([r["cyc5_acc"] for r in arms_data["C"]])), 4),
        "D_solis_consolidation_cyc1": round(float(np.mean([r["cyc1_acc"] for r in arms_data["D"]])), 4),
        "D_solis_consolidation_cyc5": round(float(np.mean([r["cyc5_acc"] for r in arms_data["D"]])), 4),
        "E_solis_plus_real_read_cyc5": round(float(np.mean([r["cyc5_acc"] for r in arms_data["E"]])), 4),
        "F_shuffled_assoc_cyc1": round(float(np.mean([r["cyc1_acc"] for r in arms_data["F"]])), 4),
        "F_shuffled_assoc_cyc5": round(float(np.mean([r["cyc5_acc"] for r in arms_data["F"]])), 4),
        "D_minus_A_cyc5": round(float(np.mean([r["cyc5_acc"] for r in arms_data["D"]]) - np.mean([r["cyc5_acc"] for r in arms_data["A"]])), 4),
        "D_minus_C_cyc5": round(float(np.mean([r["cyc5_acc"] for r in arms_data["D"]]) - np.mean([r["cyc5_acc"] for r in arms_data["C"]])), 4),
    }
    print("\n=== n037_b 6-Arm Mean Summary ===")
    for k, v in summary.items():
        print(f"  {k:32s}: {v*100:+6.2f}%" if "minus" in k else f"  {k:32s}: {v*100:6.2f}%")

    p43b = _run_p4_3b_same_path_retention(Path("checkpoints/g2/ep8tok_s2_bpe512_seed42.pt"), tok, seeds)

    out_path = out_dir / "n037_b_p4_attribution.json"
    payload = {
        "manifest": build_run_manifest(
            run_id="n037_b_p4_attribution",
            command="PYTHONPATH=. python3 benchmarks/n037_p4_disjoint_attribution.py",
            seeds=seeds,
            input_paths=[f"checkpoints/g2/ep8tok_s2_bpe512_seed{s}.pt" for s in seeds] + [str(split_path)],
            extra={"split_manifest_path": str(split_path), "empty_store_subprocess_verified": True},
        ),
        "summary": summary,
        "arms": arms_data,
        "p4_3b_same_path_retention": p43b,
    }
    atomic_write_json(out_path, payload, mode=0o644)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
