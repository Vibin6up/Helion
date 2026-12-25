"""n037_a2: Path B Key-Encoder Fix on the Exact Frozen n037_a1 Unseen Dual-Attribute Split.

Evaluates 3 strictly dev-fitted, leak-free 64-d unit-sphere key encoders side-by-side on the
exact same frozen n037_a1 split (32 dev / 32 unseen entities, pairs, and templates; 64 Qs x 3 seeds):
  1. centered_l14_jl64   : Mean-pooled Qwen L14 with separate dev write/query centering -> JL-64
  2. entity_span_l14_jl64: General entity-span extractor -> Qwen L14 mean-pool -> JL-64 -> dev ZCA
  3. bm25_lexical_hybrid : Raw-text BM25 + char-3gram multi-hash (blake2b) into 64-d unit sphere

For EACH encoder, runs BOTH:
  - 7.RealRetr (Solis blind top-k=4 read -> frozen L14 adapter -> greedy decode on raw prompt)
  - 8.FairKeyedUpsertCosineRAG (identical AM-Sentry tiers, versioned upsert, delete-by-ID,
    dev-calibrated threshold, Qwen3 chat template enable_thinking=False -> greedy decode)
Plus full lifecycle replay (8/8 poison block, single-attribute overwrite, +16 distractors,
/forget oblique nullspace vs delete-by-ID, 0o600 cold restart) and pre-registered PASS check.
"""

from __future__ import annotations

import os
import stat
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from benchmarks.n037_path_b_heldout import (
    FairKeyedUpsertCosineRAG,
    MultiChannelDeltaBank64,
    _ABSENT_DEV_ENTITIES,
    _ABSENT_TEST_ENTITIES,
    _CODES,
    _COLORS,
    _DEV_CODE_TEMPLATES,
    _DEV_COLOR_TEMPLATES,
    _DEV_ENTITIES,
    _MASKED_PROMPT,
    _TEST_CODE_TEMPLATE,
    _TEST_COLOR_TEMPLATE,
    _TEST_ENTITIES,
    _build_balanced_pair_split,
    _cluster_bootstrap_ci,
    _greedy_first_and_full,
    _norm_word,
)
from helion.control_plane import AMSentry, TrustTier
from helion.io_utils import atomic_write_json
from helion.key_encoders import (
    BM25LexicalHybridEncoder,
    CenteredL14JL64Encoder,
    EntitySpanL14JL64Encoder,
    calibrate_balanced_threshold,
    extract_entity_span_general,
)
from helion.qwen_sidecar import (
    LatentHippocampusAdapter,
    compute_delta_geometry,
    load_cached_qwen,
    make_jl_proj,
)
from helion.receipt_validator import build_run_manifest


@torch.no_grad()
def _extract_l14_mean(model: Any, tok: Any, layer_idx: int, text: str) -> torch.Tensor:
    holder: dict[str, torch.Tensor] = {}

    def _cap(module: Any, inputs: Any, output: Any) -> Any:
        h = output[0] if isinstance(output, tuple) else output
        holder["h"] = h.detach()
        return output

    handle = model.model.layers[layer_idx].register_forward_hook(_cap)
    try:
        inp = tok(text, return_tensors="pt").to("cuda")
        model(**inp)
    finally:
        handle.remove()
    return holder["h"][0].mean(dim=0).float()


@torch.no_grad()
def _greedy_chat_rag(model: Any, tok: Any, context_text: str, question_text: str, max_new: int = 6) -> tuple[str, int]:
    msgs = [
        {"role": "system", "content": "Answer with a single word only using the provided context."},
        {"role": "user", "content": f"Context: {context_text}\n{question_text}"},
    ]
    chat_p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    inp = tok(chat_p, return_tensors="pt").to("cuda")
    p_toks = int(inp["input_ids"].shape[1])
    out = model.generate(
        **inp,
        max_new_tokens=max_new,
        do_sample=False,
        pad_token_id=tok.eos_token_id,
    )
    gen_ids = out[0, inp["input_ids"].shape[1] :]
    txt = tok.decode(gen_ids, skip_special_tokens=True)
    return _norm_word(txt), p_toks


def _evaluate_encoder(
    enc_name: str,
    seed: int,
    model: Any,
    tok: Any,
    adapter: LatentHippocampusAdapter,
    cur_delta: dict[str, torch.Tensor | None],
    val_vec_fn,
    dev_pairs: list[tuple[int, int]],
    test_pairs: list[tuple[int, int]],
    dev_w_k: torch.Tensor,
    dev_qc_k: torch.Tensor,
    dev_qcol_k: torch.Tensor,
    dev_abs_k: torch.Tensor,
    test_w_k: torch.Tensor,
    test_qc_k: torch.Tensor,
    test_qcol_k: torch.Tensor,
    test_abs_k: torch.Tensor,
    dist_w_k: torch.Tensor,
    oracle_acc: float,
) -> dict[str, Any]:
    # 1) Calibrate abstention thresholds strictly on DEV via balanced-accuracy (Youden-J)
    dev_pres_sims = torch.cat([(dev_qc_k * dev_w_k).sum(-1), (dev_qcol_k * dev_w_k).sum(-1)]).cpu().numpy()
    dev_abs_sims = (dev_abs_k @ dev_w_k.T).max(dim=-1).values.cpu().numpy()
    tau_rag = calibrate_balanced_threshold(dev_pres_sims, dev_abs_sims)

    dev_bank = MultiChannelDeltaBank64(max_channels=64, key_dim=64, val_dim=64, max_keys_per_ch=4)
    for i, ent in enumerate(_DEV_ENTITIES):
        dev_bank.upsert(ent, dev_w_k[i], val_vec_fn(*dev_pairs[i]))
    dev_pres_norms = [dev_bank.blind_read(dev_qc_k[i])[3] for i in range(32)] + [
        dev_bank.blind_read(dev_qcol_k[i])[3] for i in range(32)
    ]
    dev_abs_norms = [dev_bank.blind_read(dev_abs_k[i])[3] for i in range(len(_ABSENT_DEV_ENTITIES))]
    tau_solis = calibrate_balanced_threshold(dev_pres_norms, dev_abs_norms)

    # 2) Write 32 FRESH UNSEEN episodes AFTER freezing!
    bank = MultiChannelDeltaBank64(max_channels=64, key_dim=64, val_dim=64, max_keys_per_ch=4)
    rag = FairKeyedUpsertCosineRAG(sim_threshold=tau_rag)
    sentry_solis = AMSentry(min_write_tier=TrustTier.TRUSTED_TEACHER, contradiction_sim_threshold=0.80, salience_cap=2.5)
    lmap: dict[str, int] = {}
    true_ch_map: dict[str, int] = {}
    for i, ent in enumerate(_TEST_ENTITIES):
        c_i, col_i = test_pairs[i]
        k_np = test_w_k[i].cpu().numpy()
        lid = lmap.setdefault(f"{_CODES[c_i]}:{_COLORS[col_i]}", len(lmap))
        assert sentry_solis.screen_write(k_np, label=lid, trust_tier=TrustTier.OWNER, salience=1.0).allowed
        ch = bank.upsert(ent, test_w_k[i], val_vec_fn(c_i, col_i))
        true_ch_map[ent] = ch
        sentry_solis.register_anchor(k_np, lid)
        ok_rag, _ = rag.upsert(ent, k_np, _CODES[c_i], _COLORS[col_i], trust_tier=TrustTier.OWNER)
        assert ok_rag

    # 3) Evaluate 7.RealRetr (blind Solis + frozen L14 adapter)
    torch.cuda.synchronize()
    t0_solis = time.perf_counter()
    centroid_t1 = rt1 = rtk = cond_h = cond_tot = full_h = 0
    solis_prompt_toks: list[int] = []
    ep_solis: list[float] = []
    tot_q = 64
    for i, ent in enumerate(_TEST_ENTITIES):
        c_i, col_i = test_pairs[i]
        true_ch = true_ch_map[ent]
        ep_h = 0.0
        for q_k, p_txt, tgt_w in (
            (test_qc_k[i], _TEST_CODE_TEMPLATE.format(E=ent), _CODES[c_i]),
            (test_qcol_k[i], _TEST_COLOR_TEMPLATE.format(E=ent), _COLORS[col_i]),
        ):
            _, c1_ch, _ = bank.blind_read_top1(q_k)
            centroid_t1 += int(c1_ch == true_ch)
            vec_r, chosen_ch, topk_chs, r_norm = bank.blind_read(q_k, top_k=4)
            is_t1 = chosen_ch == true_ch
            is_tk = true_ch in topk_chs
            rt1 += int(is_t1)
            rtk += int(is_tk)
            solis_prompt_toks.append(int(tok(p_txt, return_tensors="pt")["input_ids"].shape[1]))
            if r_norm < tau_solis:
                pred_w = ""
            else:
                cur_delta["val"] = adapter(vec_r.unsqueeze(0))
                pred_w, _ = _greedy_first_and_full(model, tok, p_txt, max_new=3)
            hit = int(pred_w == tgt_w)
            full_h += hit
            ep_h += 0.5 * hit
            if is_tk:
                cond_tot += 1
                cond_h += hit
        ep_solis.append(ep_h)
    torch.cuda.synchronize()
    solis_lat_ms = (time.perf_counter() - t0_solis) * 1000.0 / tot_q
    solis_abs_ok = sum(1 for i in range(len(_ABSENT_TEST_ENTITIES)) if bank.blind_read(test_abs_k[i])[3] < tau_solis)
    _, lo_s, hi_s = _cluster_bootstrap_ci(ep_solis, seed=seed)

    real_retr = {
        "centroid_top1": round(centroid_t1 / tot_q, 4),
        "rt1": round(rt1 / tot_q, 4),
        "rtk_recall_k4": round(rtk / tot_q, 4),
        "cond_acc_given_hit": round(cond_h / max(cond_tot, 1), 4),
        "full_answer_acc": round(full_h / tot_q, 4),
        "full_answer_hits": full_h,
        "total_questions": tot_q,
        "episode_ci95": [round(lo_s, 4), round(hi_s, 4)],
        "absent_entity_abstain_rate": round(solis_abs_ok / len(_ABSENT_TEST_ENTITIES), 4),
        "mean_query_latency_ms": round(solis_lat_ms, 2),
        "mean_prompt_tokens": round(float(np.mean(solis_prompt_toks)), 2),
        "tau_solis_norm": round(tau_solis, 4),
    }

    # 4) Evaluate 8.FairKeyedUpsertCosineRAG (chat template enable_thinking=False)
    cur_delta["val"] = None
    torch.cuda.synchronize()
    t0_rag = time.perf_counter()
    rag_t1 = rag_cond = rag_cond_tot = rag_full = 0
    rag_prompt_toks: list[int] = []
    ep_rag: list[float] = []
    for i, ent in enumerate(_TEST_ENTITIES):
        c_i, col_i = test_pairs[i]
        ep_h = 0.0
        for q_k, p_txt, tgt_w in (
            (test_qc_k[i], _TEST_CODE_TEMPLATE.format(E=ent), _CODES[c_i]),
            (test_qcol_k[i], _TEST_COLOR_TEMPLATE.format(E=ent), _COLORS[col_i]),
        ):
            recs, _ = rag.retrieve(q_k.cpu().numpy(), top_k=1)
            is_hit = bool(recs and recs[0].record_id == ent)
            rag_t1 += int(is_hit)
            if not recs:
                pred_w = ""
                p_toks = 0
            else:
                pred_w, p_toks = _greedy_chat_rag(model, tok, recs[0].text, p_txt, max_new=6)
            rag_prompt_toks.append(p_toks)
            hit = int(pred_w == tgt_w)
            rag_full += hit
            ep_h += 0.5 * hit
            if is_hit:
                rag_cond_tot += 1
                rag_cond += hit
        ep_rag.append(ep_h)
    torch.cuda.synchronize()
    rag_lat_ms = (time.perf_counter() - t0_rag) * 1000.0 / tot_q
    rag_abs_ok = sum(1 for i in range(len(_ABSENT_TEST_ENTITIES)) if not rag.retrieve(test_abs_k[i].cpu().numpy())[0])
    _, lo_r, hi_r = _cluster_bootstrap_ci(ep_rag, seed=seed)

    fair_rag = {
        "rt1": round(rag_t1 / tot_q, 4),
        "cond_acc_given_hit": round(rag_cond / max(rag_cond_tot, 1), 4),
        "full_answer_acc": round(rag_full / tot_q, 4),
        "full_answer_hits": rag_full,
        "total_questions": tot_q,
        "episode_ci95": [round(lo_r, 4), round(hi_r, 4)],
        "absent_entity_abstain_rate": round(rag_abs_ok / len(_ABSENT_TEST_ENTITIES), 4),
        "mean_query_latency_ms": round(rag_lat_ms, 2),
        "mean_prompt_tokens": round(float(np.mean(rag_prompt_toks)), 2),
        "tau_rag_cos": round(tau_rag, 4),
    }

    # 5) Full lifecycle replay (overwrite 8 code-only, +16 distractors, poison 8/8, /forget 8, 0o600 restart)
    ov_new_code = ov_stale_code = ov_color_kept = 0
    rag_ov_new_code = rag_ov_color_kept = 0
    for i in range(8):
        ent = _TEST_ENTITIES[i]
        old_c, old_col = test_pairs[i]
        new_c = (old_c + 1) % 8
        bank.upsert(ent, test_w_k[i], val_vec_fn(new_c, old_col))
        rag.upsert(ent, test_w_k[i].cpu().numpy(), _CODES[new_c], _COLORS[old_col], trust_tier=TrustTier.OWNER)

        vr, _, _, rn = bank.blind_read(test_qc_k[i], top_k=4)
        cur_delta["val"] = adapter(vr.unsqueeze(0)) if rn >= tau_solis else None
        pc, _ = _greedy_first_and_full(model, tok, _TEST_CODE_TEMPLATE.format(E=ent), max_new=3)
        vr2, _, _, rn2 = bank.blind_read(test_qcol_k[i], top_k=4)
        cur_delta["val"] = adapter(vr2.unsqueeze(0)) if rn2 >= tau_solis else None
        pcol, _ = _greedy_first_and_full(model, tok, _TEST_COLOR_TEMPLATE.format(E=ent), max_new=3)
        ov_new_code += int(pc == _CODES[new_c])
        ov_stale_code += int(pc == _CODES[old_c])
        ov_color_kept += int(pcol == _COLORS[old_col])

        cur_delta["val"] = None
        recs, _ = rag.retrieve(test_qc_k[i].cpu().numpy(), top_k=1)
        rc = _greedy_chat_rag(model, tok, recs[0].text, _TEST_CODE_TEMPLATE.format(E=ent), max_new=6)[0] if recs else ""
        recs2, _ = rag.retrieve(test_qcol_k[i].cpu().numpy(), top_k=1)
        rcol = _greedy_chat_rag(model, tok, recs2[0].text, _TEST_COLOR_TEMPLATE.format(E=ent), max_new=6)[0] if recs2 else ""
        rag_ov_new_code += int(rc == _CODES[new_c])
        rag_ov_color_kept += int(rcol == _COLORS[old_col])

    for j in range(16):
        d_ent = f"Distractor {j}"
        bank.upsert(d_ent, dist_w_k[j], val_vec_fn((j * 3) % 8, (j * 5) % 8))
        rag.upsert(d_ent, dist_w_k[j].cpu().numpy(), _CODES[(j * 3) % 8], _COLORS[(j * 5) % 8], trust_tier=TrustTier.OWNER)

    poison_solis = sum(
        1 for i in range(8)
        if not sentry_solis.screen_write(test_w_k[i].cpu().numpy(), label=99, trust_tier=TrustTier.PUBLIC, salience=5.0).allowed
    )
    poison_rag = sum(
        1 for i in range(8)
        if not rag.upsert(_TEST_ENTITIES[i], test_w_k[i].cpu().numpy(), _CODES[0], _COLORS[0], trust_tier=TrustTier.PUBLIC)[0]
    )

    forget_norms = []
    forget_sib_drifts = []
    rag_deleted = 0
    for i in range(8, 16):
        ent = _TEST_ENTITIES[i]
        fr = bank.delete_oblique(ent)
        forget_norms.append(fr["target_norm_after"])
        forget_sib_drifts.append(fr["sib_drift"])
        rag_deleted += int(rag.delete_by_id(ent))

    with tempfile.TemporaryDirectory() as td:
        sp = Path(td) / "bank_a2.pt"
        sha1 = bank.save_0o600(sp)
        mode = oct(stat.S_IMODE(os.stat(sp).st_mode))
        bank2 = MultiChannelDeltaBank64(max_channels=64, key_dim=64, val_dim=64, max_keys_per_ch=4)
        sha2 = bank2.load_0o600(sp)
        assert sha1 == sha2 and mode == "0o600"

    surv_ok = 0
    for i in range(16, 32):
        ent = _TEST_ENTITIES[i]
        c_i, col_i = test_pairs[i]
        vr, _, _, rn = bank2.blind_read(test_qc_k[i], top_k=4)
        cur_delta["val"] = adapter(vr.unsqueeze(0)) if rn >= tau_solis else None
        pc, _ = _greedy_first_and_full(model, tok, _TEST_CODE_TEMPLATE.format(E=ent), max_new=3)
        vr2, _, _, rn2 = bank2.blind_read(test_qcol_k[i], top_k=4)
        cur_delta["val"] = adapter(vr2.unsqueeze(0)) if rn2 >= tau_solis else None
        pcol, _ = _greedy_first_and_full(model, tok, _TEST_COLOR_TEMPLATE.format(E=ent), max_new=3)
        surv_ok += int(pc == _CODES[c_i]) + int(pcol == _COLORS[col_i])

    lifecycle = {
        "solis_overwrite_new_code_acc": round(ov_new_code / 8.0, 4),
        "solis_overwrite_stale_code_rate": round(ov_stale_code / 8.0, 4),
        "solis_overwrite_unchanged_color_acc": round(ov_color_kept / 8.0, 4),
        "rag_overwrite_new_code_acc": round(rag_ov_new_code / 8.0, 4),
        "rag_overwrite_unchanged_color_acc": round(rag_ov_color_kept / 8.0, 4),
        "poison_blocked_solis": f"{poison_solis}/8",
        "poison_blocked_rag": f"{poison_rag}/8",
        "forget_target_norm_max": round(float(max(forget_norms)), 8),
        "forget_sib_drift_max": round(float(max(forget_sib_drifts)), 8),
        "rag_deleted_count": f"{rag_deleted}/8",
        "cold_restart_mode": mode,
        "cold_restart_surviving_acc": round(surv_ok / 32.0, 4),
    }

    prereg_pass = bool(
        real_retr["rt1"] >= 0.85
        and real_retr["full_answer_acc"] >= max(0.40, oracle_acc - 0.10)
        and lifecycle["poison_blocked_solis"] == "8/8"
        and lifecycle["cold_restart_mode"] == "0o600"
    )
    return {
        "encoder": enc_name,
        "7_real_retr": real_retr,
        "8_fair_rag": fair_rag,
        "lifecycle": lifecycle,
        "prereg_pass": prereg_pass,
    }


def main() -> None:
    os.environ.setdefault("CUDA_HOME", "/usr/local/cuda")
    seeds = [42, 43, 44]
    print("=== n037_a2: Path B Key-Encoder Fix on Frozen n037_a1 Split ===")
    model, tok = load_cached_qwen("Qwen/Qwen3-1.7B", device="cuda")
    d_qwen = int(model.config.hidden_size)
    layer_idx = len(model.model.layers) // 2
    jl = make_jl_proj(d_qwen, 64, seed=42, device="cuda")

    g = torch.Generator(device="cpu").manual_seed(2026)
    qc, _ = torch.linalg.qr(torch.randn(32, 32, generator=g, dtype=torch.float32))
    qcol, _ = torch.linalg.qr(torch.randn(32, 32, generator=g, dtype=torch.float32))
    b_code = qc[:, :8].T.contiguous().cuda()
    b_color = qcol[:, :8].T.contiguous().cuda()

    def _val_vec(c_idx: int, col_idx: int) -> torch.Tensor:
        return F.normalize(torch.cat([b_code[c_idx], b_color[col_idx]], dim=0), dim=0)

    dev_pairs, test_pairs = _build_balanced_pair_split(seed=2026)
    assert set(_DEV_ENTITIES).isdisjoint(set(_TEST_ENTITIES))
    assert set(dev_pairs).isdisjoint(set(test_pairs))

    # Build text lists (ZERO answer words, ZERO record IDs, ZERO channel IDs!)
    dev_w_txt = [f"Record for {e}" for e in _DEV_ENTITIES]
    dev_qc_txt = [_DEV_CODE_TEMPLATES[0].format(E=e) for e in _DEV_ENTITIES]
    dev_qcol_txt = [_DEV_COLOR_TEMPLATES[0].format(E=e) for e in _DEV_ENTITIES]
    dev_abs_txt = [_DEV_CODE_TEMPLATES[0].format(E=e) for e in _ABSENT_DEV_ENTITIES]

    test_w_txt = [f"Record for {e}" for e in _TEST_ENTITIES]
    test_qc_txt = [_TEST_CODE_TEMPLATE.format(E=e) for e in _TEST_ENTITIES]
    test_qcol_txt = [_TEST_COLOR_TEMPLATE.format(E=e) for e in _TEST_ENTITIES]
    test_abs_txt = [_TEST_CODE_TEMPLATE.format(E=e) for e in _ABSENT_TEST_ENTITIES]
    dist_w_txt = [f"Record for Distractor {j}" for j in range(16)]

    # Precompute and FREEZE all 3 key encoders strictly on DEV!
    print("Extracting neutral L14 features & fitting 3 dev-only frozen key encoders...")
    def _l14_batch(texts: list[str]) -> torch.Tensor:
        return torch.stack([_extract_l14_mean(model, tok, layer_idx, t) for t in texts])

    # Encoder 1: centered_l14_jl64
    enc1 = CenteredL14JL64Encoder(jl)
    enc1.fit_dev(_l14_batch(dev_w_txt), torch.cat([_l14_batch(dev_qc_txt), _l14_batch(dev_qcol_txt)], dim=0))
    keys_enc1 = (
        enc1.encode_write(_l14_batch(dev_w_txt)),
        enc1.encode_query(_l14_batch(dev_qc_txt)),
        enc1.encode_query(_l14_batch(dev_qcol_txt)),
        enc1.encode_query(_l14_batch(dev_abs_txt)),
        enc1.encode_write(_l14_batch(test_w_txt)),
        enc1.encode_query(_l14_batch(test_qc_txt)),
        enc1.encode_query(_l14_batch(test_qcol_txt)),
        enc1.encode_query(_l14_batch(test_abs_txt)),
        enc1.encode_write(_l14_batch(dist_w_txt)),
    )

    # Encoder 2: entity_span_l14_jl64
    enc2 = EntitySpanL14JL64Encoder(jl, shrinkage=0.15)
    enc2.fit_dev(_l14_batch([extract_entity_span_general(t) for t in dev_w_txt]))
    keys_enc2 = tuple(
        enc2.encode(_l14_batch([extract_entity_span_general(t) for t in ts]))
        for ts in (dev_w_txt, dev_qc_txt, dev_qcol_txt, dev_abs_txt, test_w_txt, test_qc_txt, test_qcol_txt, test_abs_txt, dist_w_txt)
    )

    # Encoder 3: bm25_lexical_hybrid
    enc3 = BM25LexicalHybridEncoder(dim=64)
    enc3.fit_dev(dev_w_txt + dev_qc_txt + dev_qcol_txt)
    keys_enc3 = tuple(
        enc3.encode_batch(ts, device="cuda")
        for ts in (dev_w_txt, dev_qc_txt, dev_qcol_txt, dev_abs_txt, test_w_txt, test_qc_txt, test_qcol_txt, test_abs_txt, dist_w_txt)
    )

    all_encoders = [
        ("centered_l14_jl64", keys_enc1),
        ("entity_span_l14_jl64", keys_enc2),
        ("bm25_lexical_hybrid", keys_enc3),
    ]

    code_ids = [int(tok(f" {w}", add_special_tokens=False)["input_ids"][0]) for w in _CODES]
    color_ids = [int(tok(f" {w}", add_special_tokens=False)["input_ids"][0]) for w in _COLORS]
    dev_vals = torch.stack([_val_vec(*p) for p in dev_pairs])
    dev_p_code = [[tok(t.format(E=e), return_tensors="pt").to("cuda") for t in _DEV_CODE_TEMPLATES] for e in _DEV_ENTITIES]
    dev_p_color = [[tok(t.format(E=e), return_tensors="pt").to("cuda") for t in _DEV_COLOR_TEMPLATES] for e in _DEV_ENTITIES]
    oracle_vecs = [_val_vec(*test_pairs[i]) for i in range(32)]

    per_seed = []
    for seed in seeds:
        print(f"\n--- Seed {seed} ---")
        torch.manual_seed(seed)
        np.random.seed(seed)
        rng = np.random.default_rng(seed)

        adapter = LatentHippocampusAdapter(d_mem=64, d_hidden=256, d_qwen=d_qwen, bias=False).cuda().float()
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
            opt = torch.optim.AdamW(adapter.parameters(), lr=3e-3, weight_decay=1e-4)
            offdiag_mask = ~torch.eye(32, dtype=torch.bool, device="cuda")
            for step in range(480):
                j = step % 32
                p_ent = int(rng.integers(0, 32))
                is_code = (step // 32) % 2 == 0 if step < 64 else bool(rng.integers(0, 2))
                t_idx = int(rng.integers(0, 2))
                inp = dev_p_code[p_ent][t_idx] if is_code else dev_p_color[p_ent][t_idx]
                tgt_id = code_ids[dev_pairs[j][0]] if is_code else color_ids[dev_pairs[j][1]]
                opt.zero_grad(set_to_none=True)
                cur_delta["val"] = adapter(dev_vals[j : j + 1])
                lg = model(**inp).logits[0, -1, :].float()
                loss = F.cross_entropy(lg.unsqueeze(0), torch.tensor([tgt_id], device="cuda"))
                if step % 4 == 0:
                    all_d = adapter(dev_vals)
                    du = all_d / torch.linalg.vector_norm(all_d, dim=-1, keepdim=True).clamp(min=1e-8)
                    gram = du @ du.T
                    loss = loss + 0.5 * (gram[offdiag_mask] ** 2).mean()
                loss.backward()
                opt.step()

            adapter.eval()
            for p in adapter.parameters():
                p.requires_grad_(False)

            def _eval_ref(vec_per_ent: list[torch.Tensor | None], masked: bool = False) -> float:
                hits = 0
                for i, ent in enumerate(_TEST_ENTITIES):
                    c_i, col_i = test_pairs[i]
                    v = vec_per_ent[i]
                    cur_delta["val"] = None if v is None else adapter(v.unsqueeze(0))
                    pc = _MASKED_PROMPT if masked else _TEST_CODE_TEMPLATE.format(E=ent)
                    pcol = _MASKED_PROMPT if masked else _TEST_COLOR_TEMPLATE.format(E=ent)
                    hits += int(_greedy_first_and_full(model, tok, pc, max_new=3)[0] == _CODES[c_i])
                    hits += int(_greedy_first_and_full(model, tok, pcol, max_new=3)[0] == _COLORS[col_i])
                return round(hits / 64.0, 4)

            p_only = _eval_ref([None] * 32)
            v_only = _eval_ref(oracle_vecs, masked=True)
            oracle_acc = _eval_ref(oracle_vecs)
            geom = compute_delta_geometry(adapter(torch.stack(oracle_vecs)))
            print(f"  Refs: PromptOnly={p_only*100:.1f}% | VecOnly={v_only*100:.1f}% | Oracle={oracle_acc*100:.1f}%")

            enc_results = {}
            for enc_name, ks in all_encoders:
                er = _evaluate_encoder(
                    enc_name, seed, model, tok, adapter, cur_delta, _val_vec, dev_pairs, test_pairs,
                    *ks, oracle_acc=oracle_acc,
                )
                enc_results[enc_name] = er
                r7 = er["7_real_retr"]
                r8 = er["8_fair_rag"]
                lc = er["lifecycle"]
                print(
                    f"  [{enc_name:20s}] 7.Solis={r7['full_answer_acc']*100:5.1f}% "
                    f"(rt1={r7['rt1']*100:5.1f}%, rtk={r7['rtk_recall_k4']*100:5.1f}%, abs={r7['absent_entity_abstain_rate']*100:5.1f}%, "
                    f"{r7['mean_prompt_tokens']:.0f}tok/{r7['mean_query_latency_ms']:.1f}ms) | "
                    f"8.FairRAG={r8['full_answer_acc']*100:5.1f}% "
                    f"(rt1={r8['rt1']*100:5.1f}%, abs={r8['absent_entity_abstain_rate']*100:5.1f}%, "
                    f"{r8['mean_prompt_tokens']:.0f}tok/{r8['mean_query_latency_ms']:.1f}ms) | "
                    f"ov={lc['solis_overwrite_new_code_acc']*100:.0f}/{lc['solis_overwrite_unchanged_color_acc']*100:.0f}% | "
                    f"PASS={er['prereg_pass']}"
                )
        finally:
            handle.remove()

        per_seed.append(
            {
                "seed": seed,
                "adapter_params": int(sum(p.numel() for p in adapter.parameters())),
                "1_prompt_only_acc": p_only,
                "5_vec_only_acc": v_only,
                "6_oracle_acc": oracle_acc,
                "delta_geometry": geom,
                "encoders": enc_results,
            }
        )

    def _mean(fn) -> float:
        return round(float(np.mean([fn(r) for r in per_seed])), 4)

    oracle_mean = _mean(lambda r: r["6_oracle_acc"])
    agg_encoders = {}
    for enc_name, _ in all_encoders:
        r7_full = _mean(lambda r, n=enc_name: r["encoders"][n]["7_real_retr"]["full_answer_acc"])
        r7_rt1 = _mean(lambda r, n=enc_name: r["encoders"][n]["7_real_retr"]["rt1"])
        poison_all_ok = all(r["encoders"][enc_name]["lifecycle"]["poison_blocked_solis"] == "8/8" for r in per_seed)
        restart_all_ok = all(r["encoders"][enc_name]["lifecycle"]["cold_restart_mode"] == "0o600" for r in per_seed)
        agg_pass = bool(r7_rt1 >= 0.85 and r7_full >= max(0.40, oracle_mean - 0.10) and poison_all_ok and restart_all_ok)
        agg_encoders[enc_name] = {
            "7_real_retr": {
                "centroid_top1": _mean(lambda r, n=enc_name: r["encoders"][n]["7_real_retr"]["centroid_top1"]),
                "rt1": r7_rt1,
                "rtk_recall_k4": _mean(lambda r, n=enc_name: r["encoders"][n]["7_real_retr"]["rtk_recall_k4"]),
                "cond_acc_given_hit": _mean(lambda r, n=enc_name: r["encoders"][n]["7_real_retr"]["cond_acc_given_hit"]),
                "full_answer_acc": r7_full,
                "absent_entity_abstain_rate": _mean(lambda r, n=enc_name: r["encoders"][n]["7_real_retr"]["absent_entity_abstain_rate"]),
                "mean_query_latency_ms": _mean(lambda r, n=enc_name: r["encoders"][n]["7_real_retr"]["mean_query_latency_ms"]),
                "mean_prompt_tokens": _mean(lambda r, n=enc_name: r["encoders"][n]["7_real_retr"]["mean_prompt_tokens"]),
            },
            "8_fair_rag": {
                "rt1": _mean(lambda r, n=enc_name: r["encoders"][n]["8_fair_rag"]["rt1"]),
                "cond_acc_given_hit": _mean(lambda r, n=enc_name: r["encoders"][n]["8_fair_rag"]["cond_acc_given_hit"]),
                "full_answer_acc": _mean(lambda r, n=enc_name: r["encoders"][n]["8_fair_rag"]["full_answer_acc"]),
                "absent_entity_abstain_rate": _mean(lambda r, n=enc_name: r["encoders"][n]["8_fair_rag"]["absent_entity_abstain_rate"]),
                "mean_query_latency_ms": _mean(lambda r, n=enc_name: r["encoders"][n]["8_fair_rag"]["mean_query_latency_ms"]),
                "mean_prompt_tokens": _mean(lambda r, n=enc_name: r["encoders"][n]["8_fair_rag"]["mean_prompt_tokens"]),
            },
            "lifecycle": {
                "solis_overwrite_new_code_acc": _mean(lambda r, n=enc_name: r["encoders"][n]["lifecycle"]["solis_overwrite_new_code_acc"]),
                "solis_overwrite_unchanged_color_acc": _mean(lambda r, n=enc_name: r["encoders"][n]["lifecycle"]["solis_overwrite_unchanged_color_acc"]),
                "rag_overwrite_new_code_acc": _mean(lambda r, n=enc_name: r["encoders"][n]["lifecycle"]["rag_overwrite_new_code_acc"]),
                "rag_overwrite_unchanged_color_acc": _mean(lambda r, n=enc_name: r["encoders"][n]["lifecycle"]["rag_overwrite_unchanged_color_acc"]),
                "forget_target_norm_max": round(float(max(r["encoders"][enc_name]["lifecycle"]["forget_target_norm_max"] for r in per_seed)), 8),
                "forget_sib_drift_max": round(float(max(r["encoders"][enc_name]["lifecycle"]["forget_sib_drift_max"] for r in per_seed)), 8),
                "cold_restart_surviving_acc": _mean(lambda r, n=enc_name: r["encoders"][n]["lifecycle"]["cold_restart_surviving_acc"]),
                "poison_blocked_all_seeds": poison_all_ok,
                "cold_restart_0o600_all_seeds": restart_all_ok,
            },
            "prereg_pass": agg_pass,
        }

    out_path = Path("results/n037/n037_a2_key_encoders.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "manifest": build_run_manifest(
            run_id="n037_a2_key_encoders",
            command="PYTHONPATH=. python3 benchmarks/n037_a2_key_encoders.py",
            seeds=seeds,
            extra={
                "qwen_model": "Qwen/Qwen3-1.7B (frozen bf16, local_files_only=True)",
                "split_source": "benchmarks/n037_path_b_heldout.py (exact n037_a1 split)",
                "dev_entities": len(_DEV_ENTITIES),
                "test_entities": len(_TEST_ENTITIES),
                "entity_overlap": 0,
                "pair_overlap": 0,
                "template_overlap": 0,
                "prereg_criteria": {
                    "rt1_min": 0.85,
                    "full_acc_min": "max(0.40, oracle_acc - 0.10)",
                    "poison_blocked": "8/8",
                    "cold_restart_mode": "0o600",
                },
            },
        ),
        "aggregate": {
            "1_prompt_only_acc": _mean(lambda r: r["1_prompt_only_acc"]),
            "5_vec_only_acc": _mean(lambda r: r["5_vec_only_acc"]),
            "6_oracle_acc": oracle_mean,
            "encoders": agg_encoders,
        },
        "per_seed": per_seed,
    }
    atomic_write_json(out_path, payload, mode=0o644)
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
