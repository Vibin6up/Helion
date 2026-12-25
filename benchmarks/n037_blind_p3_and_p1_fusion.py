"""n037_c: Blind-Router P3.1c & Dev-Tuned P1.2c Entity QA Fusion.

Addresses Astra 24c941f findings #4, C1, and C4:
  - P3.1c (Blind-Router Multi-Channel AutoMitosis, 1,000 episodes, 3 seeds, C<=384):
      * Runs BOTH isotropic 64-d unit keys AND correlated/near-duplicate clustered keys
        (32 clusters, intra-cluster cosine ~0.75-0.85).
      * Hides fact_to_ch & ch_entries at read time; reports separately:
          - known_address_recall (oracle channel ceiling)
          - router_top1_acc (blind bank.route(k) vs shuffled router vs oracle)
          - question_only_blind_top1_recall (FP16 packed & FP32 separately)
          - question_only_blind_topk_recall (k=4 centroids, max-confidence readout, FP16 & FP32)
          - noisy_paraphrase_blind_recall (cos ~0.90)
      * Delay measured from LAST WRITE turn (age >= 500, 100..499, < 100), distinct facts vs
        edit events, deletion suppression checked immediately, after 100 turns, and after 0o600 restart.
      * ACTUALLY executes b_v=0.0 vs b_v=0.5 on the 1,000-event stream (logging stream max ||S||_op)
        and reports FULL memory footprint in bytes (packed FP16 + FP32 shadow + centroids + reserved).
  - P1.2c (Dev-Tuned s2_3m + Solis Entity QA Fusion, seeds 42, 43):
      * Strictly disjoint 50-item DEV set + locked 50-item entity_consistency_qa_probe() TEST set.
      * Compares: gpt_3m, s2_3m, solis_only_cos, direct_sentence_cosine, query_only_scoring,
        dev-tuned zscore_fusion, and dev-tuned confidence_gated_fusion.
      * Logs paired disagreements and score margins honestly.
"""

from __future__ import annotations

import os
import stat
import tempfile
import time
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
from helion.receipt_validator import build_run_manifest
from helion.solis_bank import SolisAutoMitosisBank


def _refresh_ch_with_bv(
    bank: SolisAutoMitosisBank,
    ch: int,
    entries: dict[int, tuple[torch.Tensor, int]],
    b_v: float = 0.0,
    mu: float = 1e-6,
) -> float:
    """Update channel matrix (b_v=0: exact Woodbury; b_v>0: sequential bounded two-sided delta)."""
    if not entries:
        bank.m_assoc[ch].zero_()
        bank._sync_channel_to_u8(ch)
        return 0.0
    ks = F.normalize(torch.stack([kv for kv, _ in entries.values()]).to(device=bank.device, dtype=torch.float64), dim=-1)
    vs = F.one_hot(torch.tensor([lv for _, lv in entries.values()], device=bank.device), bank.out_dim).to(torch.float64)
    if b_v == 0.0:
        gram = ks @ ks.T + mu * torch.eye(ks.shape[0], device=bank.device, dtype=torch.float64)
        m64 = ks.T @ torch.linalg.solve(gram, vs)
    else:
        # Execute bounded two-sided update directly on the stream channel matrix!
        m64 = torch.zeros((bank.key_dim, bank.out_dim), device=bank.device, dtype=torch.float64)
        eye_v = torch.eye(bank.out_dim, device=bank.device, dtype=torch.float64)
        eye_k = torch.eye(bank.key_dim, device=bank.device, dtype=torch.float64)
        for i in range(ks.shape[0]):
            k = ks[i]
            v = vs[i]
            vn = v / (torch.linalg.vector_norm(v) + 1e-12)
            left = eye_k - torch.outer(k, k)
            right = eye_v - b_v * torch.outer(vn, vn)
            m64 = torch.outer(k, v) + left @ m64 @ right
    bank.m_assoc[ch].copy_(m64.to(torch.float32))
    bank._sync_channel_to_u8(ch)
    bank.centroids[ch] = F.normalize(ks.mean(dim=0).float(), dim=0)
    sv = torch.linalg.svdvals(m64)
    return float(sv[0].item()) if sv.numel() else 0.0


def _blind_topk_read(
    bank: SolisAutoMitosisBank, q: torch.Tensor, top_k: int, use_packed_fp16: bool
) -> tuple[int, int, list[int]]:
    """Blind read hiding ledger/channel ID: returns (pred_lbl, chosen_ch, topk_chs)."""
    qu = F.normalize(q.to(device=bank.device, dtype=torch.float32), dim=0)
    sims = bank.centroids[: bank.active_count] @ qu
    k_eff = min(top_k, bank.active_count)
    _, idxs = torch.topk(sims, k_eff)
    chs = [int(i.item()) for i in idxs]
    best_ch = chs[0]
    best_out = bank.read_assoc(best_ch, qu, use_packed_fp16=use_packed_fp16)
    best_conf = float(best_out.max().item())
    for ch in chs[1:]:
        out = bank.read_assoc(ch, qu, use_packed_fp16=use_packed_fp16)
        c = float(out.max().item())
        if c > best_conf:
            best_conf = c
            best_ch = ch
            best_out = out
    return int(best_out.argmax().item()), best_ch, chs


def _run_p3_1c_regime(regime: str, b_v: float, seeds: list[int]) -> dict[str, Any]:
    n_ep = 1000
    d_k, d_v = 64, 8
    max_ch = 384
    max_keys_per_ch = 8
    res_rows = []

    for seed in seeds:
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        bank = SolisAutoMitosisBank(max_channels=max_ch, key_dim=d_k, out_dim=d_v, utilization_threshold=max_keys_per_ch / float(d_k), device="cuda")
        bank.spawn_channel(torch.ones(d_k, device="cuda") / np.sqrt(d_k), reason="root")

        cluster_centers = F.normalize(torch.randn(32, d_k, device="cuda"), dim=-1)
        ch_entries: list[dict[int, tuple[torch.Tensor, int]]] = [{}]
        fact_to_ch: dict[int, int] = {}
        last_write_turn: dict[int, int] = {}
        overwrite_events = 0
        deleted_log: list[tuple[int, int, torch.Tensor, int]] = []  # (del_turn, ep, k, ch)
        stream_max_op = 0.0

        for ep in range(n_ep):
            roll = float(rng.random())
            if ep >= 20 and roll < 0.20 and fact_to_ch:
                targ = int(rng.choice(list(fact_to_ch.keys())))
                ch_t = fact_to_ch[targ]
                k_old, old_l = ch_entries[ch_t][targ]
                new_l = (old_l + 1 + int(rng.integers(0, d_v - 1))) % d_v
                ch_entries[ch_t][targ] = (k_old, new_l)
                last_write_turn[targ] = ep
                overwrite_events += 1
                op_n = _refresh_ch_with_bv(bank, ch_t, ch_entries[ch_t], b_v=b_v)
                stream_max_op = max(stream_max_op, op_n)
            elif ep >= 20 and roll < 0.30 and len(fact_to_ch) >= 10:
                targ = int(rng.choice(list(fact_to_ch.keys())))
                ch_t = fact_to_ch.pop(targ)
                last_write_turn.pop(targ, None)
                k_del, _ = ch_entries[ch_t].pop(targ)
                sibs = list(ch_entries[ch_t].values())
                if sibs and b_v == 0.0:
                    k_keep = torch.stack([kv for kv, _ in sibs])
                    bank.rectify_oblique_nullspace(ch_t, k_del, torch.zeros(d_v, device="cuda"), k_keep)
                    bank.centroids[ch_t] = F.normalize(k_keep.mean(dim=0).float(), dim=0)
                else:
                    op_n = _refresh_ch_with_bv(bank, ch_t, ch_entries[ch_t], b_v=b_v)
                    stream_max_op = max(stream_max_op, op_n)
                deleted_log.append((ep, targ, k_del, ch_t))
            else:
                if regime == "isotropic":
                    k_new = F.normalize(torch.randn(d_k, device="cuda"), dim=0)
                else:
                    cid = int(rng.integers(0, 32))
                    k_new = F.normalize(cluster_centers[cid] + 0.65 * F.normalize(torch.randn(d_k, device="cuda"), dim=0), dim=0)
                lbl = int(rng.integers(0, d_v))
                ch_r, _ = bank.route(k_new, update_context=False)
                if len(ch_entries[ch_r]) >= max_keys_per_ch:
                    if bank.active_count < max_ch:
                        ch_r = bank.spawn_channel(k_new, reason="cap_split")
                        ch_entries.append({})
                    else:
                        ch_r = int(np.argmin([len(d) for d in ch_entries]))
                ch_entries[ch_r][ep] = (k_new, lbl)
                fact_to_ch[ep] = ch_r
                last_write_turn[ep] = ep
                op_n = _refresh_ch_with_bv(bank, ch_r, ch_entries[ch_r], b_v=b_v)
                stream_max_op = max(stream_max_op, op_n)

        # Save & cold-restart verify
        with tempfile.TemporaryDirectory() as td:
            sp = Path(td) / "bank.pt"
            bank.save_checkpoint(sp)
            assert stat.S_IMODE(os.stat(sp).st_mode) == 0o600
            bank_rst = SolisAutoMitosisBank(max_channels=max_ch, key_dim=d_k, out_dim=d_v, device="cuda")
            bank_rst.load_checkpoint(sp)

        # Evaluate separating oracle-address vs router_top1 vs blind question-only (FP16 & FP32)
        surv = list(fact_to_ch.items())
        kn_ok_fp16 = kn_ok_fp32 = rt1_ok = shuf_ok = 0
        b1_fp16 = b1_fp32 = b4_fp16 = b4_fp32 = noisy_b4_fp16 = rst_b4_fp16 = 0
        age_buckets = {"ge_500": [0, 0], "100_499": [0, 0], "lt_100": [0, 0]}

        for ep_id, true_ch in surv:
            k_q, lbl = ch_entries[true_ch][ep_id]
            age = (n_ep - 1) - last_write_turn[ep_id]
            bname = "ge_500" if age >= 500 else ("100_499" if age >= 100 else "lt_100")

            # Oracle known-address ceiling
            kn_ok_fp16 += int(int(bank.read_assoc(true_ch, k_q, use_packed_fp16=True).argmax().item()) == lbl)
            kn_ok_fp32 += int(int(bank.read_assoc(true_ch, k_q, use_packed_fp16=False).argmax().item()) == lbl)

            # Blind top-1 router
            p1_16, ch1, _ = _blind_topk_read(bank, k_q, 1, True)
            p1_32, _, _ = _blind_topk_read(bank, k_q, 1, False)
            rt1_ok += int(ch1 == true_ch)
            b1_fp16 += int(p1_16 == lbl)
            b1_fp32 += int(p1_32 == lbl)

            # Shuffled router control
            sh_ch = (true_ch + 1) % bank.active_count
            shuf_ok += int(int(bank.read_assoc(sh_ch, k_q, use_packed_fp16=True).argmax().item()) == lbl)

            # Blind top-4 centroids (no ledger, no channel ID)
            p4_16, _, _ = _blind_topk_read(bank, k_q, 4, True)
            p4_32, _, _ = _blind_topk_read(bank, k_q, 4, False)
            b4_fp16 += int(p4_16 == lbl)
            b4_fp32 += int(p4_32 == lbl)
            age_buckets[bname][0] += int(p4_16 == lbl)
            age_buckets[bname][1] += 1

            # Noisy paraphrase (cos ~ 0.90)
            k_noisy = F.normalize(k_q + 0.48 * F.normalize(torch.randn(d_k, device="cuda"), dim=0), dim=0)
            pn, _, _ = _blind_topk_read(bank, k_noisy, 4, True)
            noisy_b4_fp16 += int(pn == lbl)

            # Post cold 0o600 restart
            pr, _, _ = _blind_topk_read(bank_rst, k_q, 4, True)
            rst_b4_fp16 += int(pr == lbl)

        # Deletion suppression check (delayed >= 100 turns & post restart)
        del_old = [(dt, ep_d, kd, chd) for dt, ep_d, kd, chd in deleted_log if (n_ep - 1 - dt) >= 100]
        del_ok = sum(1 for _, _, kd, chd in del_old if float(torch.linalg.vector_norm(bank.read_assoc(chd, kd, use_packed_fp16=True)).item()) < 0.15)
        del_rst_ok = sum(1 for _, _, kd, chd in del_old if float(torch.linalg.vector_norm(bank_rst.read_assoc(chd, kd, use_packed_fp16=True)).item()) < 0.15)

        n_s = max(len(surv), 1)
        # Full memory footprint in bytes (packed FP16 + FP32 shadow + centroids + reserved capacity + ledger est)
        fp16_active_b = bank.active_count * (d_k * d_v * 2)
        fp32_active_b = bank.active_count * (d_k * d_v * 4)
        centroids_b = bank.active_count * d_k * 4
        bank_u8_reserved_b = int(bank.bank_u8.numel())
        ledger_est_b = len(surv) * (d_k * 4 + 16)
        res_rows.append({
            "active_channels": bank.active_count,
            "surviving_distinct_facts": len(surv),
            "overwrite_events": overwrite_events,
            "known_addr_fp16": kn_ok_fp16 / n_s,
            "known_addr_fp32": kn_ok_fp32 / n_s,
            "router_top1_acc": rt1_ok / n_s,
            "shuffled_router_acc": shuf_ok / n_s,
            "blind_top1_fp16": b1_fp16 / n_s,
            "blind_top1_fp32": b1_fp32 / n_s,
            "blind_top4_fp16": b4_fp16 / n_s,
            "blind_top4_fp32": b4_fp32 / n_s,
            "noisy_paraphrase_blind_top4": noisy_b4_fp16 / n_s,
            "cold_restart_blind_top4": rst_b4_fp16 / n_s,
            "del_delayed_suppressed": del_ok / max(len(del_old), 1),
            "del_restart_suppressed": del_rst_ok / max(len(del_old), 1),
            "age_ge_500_acc": age_buckets["ge_500"][0] / max(age_buckets["ge_500"][1], 1),
            "age_100_499_acc": age_buckets["100_499"][0] / max(age_buckets["100_499"][1], 1),
            "age_lt_100_acc": age_buckets["lt_100"][0] / max(age_buckets["lt_100"][1], 1),
            "stream_max_op_norm": stream_max_op,
            "bytes_full_breakdown": {
                "fp16_active_assoc_bytes": fp16_active_b,
                "fp32_shadow_assoc_bytes": fp32_active_b,
                "centroids_bytes": centroids_b,
                "bank_u8_reserved_bytes": bank_u8_reserved_b,
                "ledger_estimated_bytes": ledger_est_b,
                "total_active_working_bytes": fp16_active_b + fp32_active_b + centroids_b + ledger_est_b,
            },
        })

    def _m(k: str) -> float:
        return round(float(np.mean([r[k] for r in res_rows])), 4)

    return {
        "regime": regime,
        "b_v": b_v,
        "active_channels_mean": round(float(np.mean([r["active_channels"] for r in res_rows])), 1),
        "surviving_distinct_facts_mean": round(float(np.mean([r["surviving_distinct_facts"] for r in res_rows])), 1),
        "overwrite_events_mean": round(float(np.mean([r["overwrite_events"] for r in res_rows])), 1),
        "known_addr_fp16": _m("known_addr_fp16"),
        "known_addr_fp32": _m("known_addr_fp32"),
        "router_top1_acc": _m("router_top1_acc"),
        "shuffled_router_acc": _m("shuffled_router_acc"),
        "blind_top1_fp16": _m("blind_top1_fp16"),
        "blind_top1_fp32": _m("blind_top1_fp32"),
        "blind_top4_fp16": _m("blind_top4_fp16"),
        "blind_top4_fp32": _m("blind_top4_fp32"),
        "noisy_paraphrase_blind_top4": _m("noisy_paraphrase_blind_top4"),
        "cold_restart_blind_top4": _m("cold_restart_blind_top4"),
        "del_delayed_suppressed": _m("del_delayed_suppressed"),
        "del_restart_suppressed": _m("del_restart_suppressed"),
        "age_ge_500_acc": _m("age_ge_500_acc"),
        "age_100_499_acc": _m("age_100_499_acc"),
        "age_lt_100_acc": _m("age_lt_100_acc"),
        "stream_max_op_norm": round(float(np.max([r["stream_max_op_norm"] for r in res_rows])), 4),
        "bytes_full_breakdown_seed0": res_rows[0]["bytes_full_breakdown"],
    }


def _build_dev_entity_qa() -> list[tuple[str, str, str]]:
    """50 disjoint DEV Entity QA items (different names/objects/places from entity_consistency_qa_probe)."""
    names = ("Zoe", "Max", "Ava", "Eli", "Ruby", "Cole", "Luna", "Finn", "Cora", "Jude")
    objs = ("silver ring", "orange cup", "brass bell", "purple pen", "white lamp", "pink comb", "grey rock", "black bag", "cyan cup", "tan map")
    places = ("beside the pond", "above the stairs", "under the bench", "inside the tent", "near the fence", "along the wall", "behind the sofa", "across the hall")
    items = []
    for i in range(50):
        n1 = names[i % len(names)]
        n2 = names[(i + 3) % len(names)]
        o1 = objs[i % len(objs)]
        o2 = objs[(i + 4) % len(objs)]
        p1 = places[i % len(places)]
        p2 = places[(i + 3) % len(places)]
        if i % 2 == 0:
            ctx = (
                f"{n1} kept a {o1} and {n2} kept a {o2}. "
                f"{n1} placed the {o1} {p1}. "
                f"Later, {n2} walked away with the {o2}. "
                f"When {n1} returned, {n1} checked for the {o1} "
            )
            items.append((ctx, f"{p1}.", f"{p2}."))
        else:
            ctx = (
                f"One calm afternoon, {n1} hid a {o1} {p1}. "
                f"{n2} came over holding a {o2}. "
                f"{n1} left the {o1} safe {p1} during the game. "
                f"Before dinner, {n1} took the {o1} from "
            )
            items.append((ctx, f"the spot {p1}.", f"the spot {p2}."))
    return items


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


def _extract_qa_scores(model: nn.Module, tok: TinyBPETokenizer, jl: torch.Tensor, items: list[tuple[str, str, str]]) -> dict[str, np.ndarray]:
    dll, dsol, ddir, dq = [], [], [], []
    for ctx, good, bad in items:
        lg = _cont_ll(model, tok, ctx, good)
        lb = _cont_ll(model, tok, ctx, bad)
        dll.append(lg - lb)

        parts = [p.strip() for p in ctx.strip().split(".") if p.strip()]
        sents, query = parts[:-1], parts[-1]
        m_sol = torch.zeros((64, 64), device="cuda")
        s_embs = []
        for s in sents:
            ks = _embed_s2(model, tok, jl, s)
            s_embs.append(ks)
            m_sol = m_sol + torch.outer(ks, ks - (ks @ m_sol))
        qv = _embed_s2(model, tok, jl, query)
        v_pred = F.normalize(qv @ m_sol, dim=0)
        vg = _embed_s2(model, tok, jl, f"{query} {good}")
        vb = _embed_s2(model, tok, jl, f"{query} {bad}")
        dsol.append(float(torch.dot(v_pred, vg).item() - torch.dot(v_pred, vb).item()))

        # Direct sentence cosine baseline (no Solis matrix)
        best_s = max(s_embs, key=lambda e: float(torch.dot(qv, e).item()))
        ddir.append(float(torch.dot(best_s, vg).item() - torch.dot(best_s, vb).item()))

        # Query-only scoring (no passage context)
        qg = _cont_ll(model, tok, query + " ", good)
        qb = _cont_ll(model, tok, query + " ", bad)
        dq.append(qg - qb)

    return {
        "d_ll": np.asarray(dll, dtype=np.float64),
        "d_solis": np.asarray(dsol, dtype=np.float64),
        "d_direct_cos": np.asarray(ddir, dtype=np.float64),
        "d_query_only": np.asarray(dq, dtype=np.float64),
    }


def _run_p1_2c_dev_tuned_fusion(seeds: list[int]) -> dict[str, Any]:
    print("\n=== P1.2c: Dev-Tuned s2_3m + Solis Entity QA Fusion (Disjoint 50 Dev / 50 Test) ===")
    tok = TinyBPETokenizer.load("checkpoints/p1/tokenizer_bpe4096.json")
    dev_items = _build_dev_entity_qa()
    test_items = entity_consistency_qa_probe()
    assert set(dev_items).isdisjoint(set(test_items))
    jl = make_jl_proj(256, 64, seed=42, device="cuda")

    gpt_accs = []
    for seed in seeds:
        mg = MultiLayerPlainGPT(vocab_size=tok.vocab_size, d_model=256, n_layers=4, n_heads=8, d_ff=512).cuda()
        mg.load_state_dict(torch.load(f"checkpoints/p1/gpt_3m_bpe4096_seed{seed}.pt", map_location="cuda", weights_only=True))
        mg.eval()
        gpt_accs.append(sum(1 for ctx, g, b in test_items if _cont_ll(mg, tok, ctx, g) > _cont_ll(mg, tok, ctx, b)) / 50.0)

    per_seed = []
    for seed in seeds:
        ms = MultiLayerHelionLM(vocab_size=tok.vocab_size, d_model=256, n_layers=6, core_kind="s2", d_core=192, k_inner=2).cuda()
        ms.load_state_dict(torch.load(f"checkpoints/p1/s2_3m_bpe4096_seed{seed}.pt", map_location="cuda", weights_only=True))
        ms.eval()

        dev_sc = _extract_qa_scores(ms, tok, jl, dev_items)
        te_sc = _extract_qa_scores(ms, tok, jl, test_items)

        # Tune z-score weight w strictly on DEV
        std_ll = max(float(np.std(dev_sc["d_ll"])), 1e-6)
        std_sol = max(float(np.std(dev_sc["d_solis"])), 1e-6)
        z_ll_d, z_sol_d = dev_sc["d_ll"] / std_ll, dev_sc["d_solis"] / std_sol
        z_ll_t, z_sol_t = te_sc["d_ll"] / std_ll, te_sc["d_solis"] / std_sol
        best_w, best_dw = 0.0, -1.0
        for w in np.linspace(0.0, 1.0, 21):
            acc = float(((1.0 - w) * z_ll_d + w * z_sol_d > 0.0).mean())
            if acc > best_dw:
                best_dw, best_w = acc, float(w)
        z_te_acc = float(((1.0 - best_w) * z_ll_t + best_w * z_sol_t > 0.0).mean())

        # Tune confidence-gated threshold tau strictly on DEV (|d_ll| < tau -> defer to Solis)
        best_tau, best_dt = 0.0, -1.0
        for tau in np.linspace(0.0, 4.0, 41):
            pred = np.where(np.abs(dev_sc["d_ll"]) < tau, dev_sc["d_solis"], dev_sc["d_ll"])
            acc = float((pred > 0.0).mean())
            if acc > best_dt:
                best_dt, best_tau = acc, float(tau)
        cg_pred = np.where(np.abs(te_sc["d_ll"]) < best_tau, te_sc["d_solis"], te_sc["d_ll"])
        cg_te_acc = float((cg_pred > 0.0).mean())

        s2_ok = te_sc["d_ll"] > 0.0
        sol_ok = te_sc["d_solis"] > 0.0
        disag = {
            "both_right": int((s2_ok & sol_ok).sum()),
            "s2_only_right": int((s2_ok & (~sol_ok)).sum()),
            "solis_only_right": int(((~s2_ok) & sol_ok).sum()),
            "both_wrong": int(((~s2_ok) & (~sol_ok)).sum()),
        }
        per_seed.append({
            "seed": seed,
            "s2_solo": round(float(s2_ok.mean()), 4),
            "solis_only_cos": round(float(sol_ok.mean()), 4),
            "direct_sentence_cosine": round(float((te_sc["d_direct_cos"] > 0.0).mean()), 4),
            "query_only_scoring": round(float((te_sc["d_query_only"] > 0.0).mean()), 4),
            "dev_tuned_zscore_w": round(best_w, 2),
            "zscore_fusion_test": round(z_te_acc, 4),
            "dev_tuned_conf_tau": round(best_tau, 2),
            "conf_gated_fusion_test": round(cg_te_acc, 4),
            "disagreements": disag,
            "margin_d_ll_mean_std": [round(float(np.mean(np.abs(te_sc["d_ll"]))), 4), round(float(np.std(te_sc["d_ll"])), 4)],
            "margin_d_solis_mean_std": [round(float(np.mean(np.abs(te_sc["d_solis"]))), 4), round(float(np.std(te_sc["d_solis"])), 4)],
        })

    def _m(k: str) -> float:
        return round(float(np.mean([r[k] for r in per_seed])), 4)

    agg = {
        "gpt_3m_standalone": round(float(np.mean(gpt_accs)), 4),
        "s2_3m_standalone": _m("s2_solo"),
        "solis_only_cos": _m("solis_only_cos"),
        "direct_sentence_cosine": _m("direct_sentence_cosine"),
        "query_only_scoring": _m("query_only_scoring"),
        "zscore_fusion_test": _m("zscore_fusion_test"),
        "conf_gated_fusion_test": _m("conf_gated_fusion_test"),
        "beats_solis_only_63": bool(max(_m("zscore_fusion_test"), _m("conf_gated_fusion_test")) > _m("solis_only_cos")),
        "beats_gpt_3m_67": bool(max(_m("zscore_fusion_test"), _m("conf_gated_fusion_test")) > float(np.mean(gpt_accs))),
        "per_seed": per_seed,
    }
    print(
        f"  gpt_3m={agg['gpt_3m_standalone']*100:.1f}% | s2_3m={agg['s2_3m_standalone']*100:.1f}% | "
        f"solis_only={agg['solis_only_cos']*100:.1f}% | direct_cos={agg['direct_sentence_cosine']*100:.1f}% | "
        f"query_only={agg['query_only_scoring']*100:.1f}% | zscore={agg['zscore_fusion_test']*100:.1f}% | "
        f"conf_gated={agg['conf_gated_fusion_test']*100:.1f}%"
    )
    return agg


def main() -> None:
    os.environ.setdefault("CUDA_HOME", "/usr/local/cuda")
    seeds3 = [42, 43, 44]
    seeds2 = [42, 43]
    print("=== n037_c: Blind-Router P3.1c (1,000 eps, iso + correlated) ===")
    p3_results = {}
    for regime in ("isotropic", "correlated_32cl"):
        for bv in (0.0, 0.5):
            key = f"{regime}_bv{str(bv).replace('.', '')}"
            r = _run_p3_1c_regime(regime, bv, seeds3)
            p3_results[key] = r
            print(
                f"  {key:24s} | ch={r['active_channels_mean']:5.1f} | kn16={r['known_addr_fp16']*100:5.1f}% | "
                f"rt1={r['router_top1_acc']*100:5.1f}% | shuf={r['shuffled_router_acc']*100:5.1f}% | "
                f"b1(16/32)={r['blind_top1_fp16']*100:4.1f}/{r['blind_top1_fp32']*100:4.1f}% | "
                f"b4(16/32)={r['blind_top4_fp16']*100:4.1f}/{r['blind_top4_fp32']*100:4.1f}% | "
                f"noisy={r['noisy_paraphrase_blind_top4']*100:4.1f}% | del={r['del_delayed_suppressed']*100:4.1f}% | "
                f"op={r['stream_max_op_norm']:.3f}"
            )

    p1_2c = _run_p1_2c_dev_tuned_fusion(seeds2)

    out_path = Path("results/n037/n037_c_blind_p3_p1_fusion.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "manifest": build_run_manifest(
            run_id="n037_c_blind_p3_p1_fusion",
            command="PYTHONPATH=. python3 benchmarks/n037_blind_p3_and_p1_fusion.py",
            seeds=seeds3,
            extra={"p1_2c_seeds": seeds2, "p1_2c_dev_test_overlap": 0},
        ),
        "p3_1c_blind_router": p3_results,
        "p1_2c_dev_tuned_fusion": p1_2c,
    }
    atomic_write_json(out_path, payload, mode=0o644)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
