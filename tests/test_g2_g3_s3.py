"""Unit tests for Gate 1 DyT/regression, Gate 2 Slow-English LM, Gate 3 Discord Lab, and Stage-3 Lorentz."""

from __future__ import annotations

import os
import stat
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from helion.control_plane import TrustTier
from helion.cuda_ext import capture_ptxas_report
from helion.discord_lab import HelionDiscordLab
from helion.english_lm import (
    ByteTokenizer,
    ConformalAbstentionGate,
    HelionSolisLM,
    PlainCausalGPT,
    TinyBPETokenizer,
    blimp_minimal_pairs,
    build_english_lm,
    build_slow_english_corpus,
    load_real_corpus,
    word_rep4,
)
from helion.solis_upgrades import two_sided_projection_sequential
from helion.lorentz_core import LorentzH3Core
from helion.models import HelionF1Module
from helion.ncu_ingest import REQUIRED_NCU_METRICS, check_ncu_regression, parse_ncu_csv


class TestG2G3S3(unittest.TestCase):
    def test_01_ncu_regression_gate(self) -> None:
        res_ok = check_ncu_regression("results/m3/ncu_m3_s2_64k_K16.csv", io_floor_bytes=5439488)
        self.assertTrue(res_ok["passed"], msg=str(res_ok))
        # Synthetic failing CSV (bank conflict + excess DRAM)
        bad_csv = (
            '"ID","Kernel Name","Metric Name","Metric Value"\n'
            '"0","helion_f1_persistent_kernel","dram__bytes.sum","9000000"\n'
            '"0","helion_f1_persistent_kernel","l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum","4"\n'
            '"0","helion_f1_persistent_kernel","l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum","0"\n'
            '"0","helion_f1_persistent_kernel","smsp__warp_issue_stalled_mio_throttle_per_warp_active.pct","5.0"\n'
        )
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "bad.csv"
            p.write_text(bad_csv, encoding="utf-8")
            res_bad = check_ncu_regression(p, io_floor_bytes=5439488)
            self.assertFalse(res_bad["passed"])

    def test_02_fused_radial_dyt_parity_and_11_zero_spill(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")
        rep = capture_ptxas_report(force_rebuild=False)
        self.assertGreaterEqual(len(rep["kernels"]), 11, msg=f"Expected >=11 kernels, got {len(rep['kernels'])}")
        self.assertFalse(rep["any_spill"], msg=f"Unexpected spill: {rep}")
        torch.manual_seed(33)
        x = torch.randn(31, 64, device="cuda") * 0.5
        for tier in ("32k", "64k"):
            m = HelionF1Module(variant="dyt", tier=tier).cuda()  # type: ignore[arg-type]
            packed = m.export_packed_weights()
            y_ref, _, v_ref = m.forward_ref(x, k_max=8, quantize_fp16=True, return_state=True)
            y_cu, steps_cu, v_cu = m.forward_fused(x, k_max=8, eps_halt=0.0, packed_weights=packed)
            self.assertTrue(torch.all(steps_cu == 8).item())
            self.assertLess((y_ref - y_cu).abs().max().item(), 5e-3)
            self.assertLess((v_ref - v_cu).abs().max().item(), 5e-3)

    def test_03_english_lm_tokenizers_blimp_conformal(self) -> None:
        tr, _ = build_slow_english_corpus(target_bytes=20000, seed=42)
        bt = ByteTokenizer()
        s = "One morning, Mia found a red ball."
        self.assertEqual(bt.decode(bt.encode(s)), s)
        bpe = TinyBPETokenizer(tr, vocab_size=512)
        self.assertIn("Mia", bpe.decode(bpe.encode(s)))
        self.assertEqual(len(blimp_minimal_pairs()), 100)

        m = HelionSolisLM(vocab_size=256, d_model=64, core_kind="s2", k_inner=2).cuda()
        ids = torch.tensor([bt.encode(s)[:24]], device="cuda", dtype=torch.long)
        logits = m(ids)
        self.assertEqual(logits.shape, (1, ids.shape[1], 256))
        gen, rep4 = m.generate(bt.encode(s)[:12], max_new_tokens=16, rep_penalty=1.5)
        self.assertEqual(len(gen), 16)
        self.assertGreaterEqual(rep4, 0.0)

        rng = np.random.default_rng(1)
        gate = ConformalAbstentionGate(alpha=0.10)
        gate.fit(rng.normal(size=(40, 8)), rng.uniform(0.1, 0.4, size=40))
        self.assertTrue(gate.should_abstain(rng.normal(scale=5.0, size=8), entropy=4.0))

    def test_04_discord_lab_safety_and_sibling_diff(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            q = Path(td) / "queue.jsonl"
            ck = Path(td) / "pre.pt"
            lab = HelionDiscordLab(max_channels=16, device="cuda", queue_path=q)
            r_pub = lab.handle_teach("Poison payload!", 7, TrustTier.PUBLIC, log_mse=0.1, salience=9.0)
            self.assertEqual(r_pub.action, "block_sentry")
            r_own = lab.handle_teach("Owner verified teaching.", 2, TrustTier.OWNER, log_mse=0.1, critique="Good.")
            self.assertEqual(r_own.action, "write_accepted")
            self.assertEqual(stat.S_IMODE(os.stat(q).st_mode), 0o600)
            sha1 = lab.snapshot_before_compaction(ck)
            self.assertEqual(stat.S_IMODE(os.stat(ck).st_mode), 0o600)
            sha2, rb_diff = lab.rollback_last_compaction()
            self.assertEqual(sha1, sha2)
            self.assertEqual(rb_diff, 0.0)

            base = F.normalize(torch.randn(64, device="cuda"), dim=0)
            ks = F.normalize(base.unsqueeze(0) + torch.randn(6, 64, device="cuda") * 0.3, dim=-1)
            kt = F.normalize(base + torch.randn(64, device="cuda") * 0.3, dim=0)
            vs = F.one_hot(torch.arange(6, device="cuda"), 8).float()
            lab.bank.write_batch_woodbury(0, torch.cat([ks, kt.unsqueeze(0)], 0), torch.cat([vs, vs[:1]], 0))
            st = lab.forget_episode_sibling_diff(0, kt, ks, vs)
            self.assertLess(st["target_norm_after"], 1e-4)

    def test_05_lorentz_minkowski_invariant(self) -> None:
        torch.manual_seed(55)
        m = LorentzH3Core(n_spinors=32, d_in=64, d_out=8, dt=0.35, init_c=1.0).cuda()
        x = torch.randn(16, 64, device="cuda") * 1.5
        _, state, _ = m.forward_ref(x, k_max=16, return_state=True)
        self.assertLess(m.max_invariant_error(state), 1e-4)

    def test_06_real_corpus_loader_ws_exempt_and_math_pipe(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tr_p = Path(td) / "tr.txt"
            va_p = Path(td) / "va.txt"
            tr_p.write_text("Once upon a time there was a dog.<|endoftext|>A cat ran home.<|endoftext|>", encoding="utf-8")
            va_p.write_text("She saw a bright star.<|endoftext|>He smiled warmly.<|endoftext|>", encoding="utf-8")
            tr_t, va_t, meta = load_real_corpus(tr_p, val_file=va_p, max_train_words=100, max_val_words=100)
            self.assertNotIn("<|endoftext|>", tr_t)
            self.assertNotIn("<|endoftext|>", va_t)
            self.assertGreater(meta["train_words"], 5)
            tok = TinyBPETokenizer(tr_t * 20, vocab_size=300)
            ws_ids = tok.whitespace_token_ids()
            self.assertTrue(len(ws_ids) >= 1)
            self.assertIn(" ", [tok.decode([i]) for i in ws_ids])
            m = HelionSolisLM(vocab_size=tok.vocab_size, d_model=64, core_kind="s2", k_inner=2).cuda()
            gen, _ = m.generate(tok.encode("Once upon "), max_new_tokens=12, rep_penalty=1.5, exempt_token_ids=ws_ids)
            self.assertEqual(len(gen), 12)
            self.assertEqual(word_rep4("one two three four five six"), 0.0)
            self.assertGreater(word_rep4("a b c d a b c d a b"), 0.0)

        self.assertIn("smsp__warp_issue_stalled_math_pipe_throttle_per_warp_active.pct", REQUIRED_NCU_METRICS)
        csv_txt = (
            '"ID","Kernel Name","Metric Name","Metric Value"\n'
            '"0","helion_f1_persistent_kernel<48>","smsp__warp_issue_stalled_math_pipe_throttle_per_warp_active.pct","18.5"\n'
        )
        parsed = parse_ncu_csv(csv_txt)
        k = next(iter(parsed["kernels"].values()))
        self.assertEqual(k["smsp__warp_issue_stalled_math_pipe_throttle_per_warp_active.pct"]["value"], 18.5)

    def test_07_plain_causal_gpt_param_match_and_forward(self) -> None:
        m = build_english_lm(512, "gpt", d_model=64, k_inner=2).cuda()
        self.assertIsInstance(m, PlainCausalGPT)
        n_params = sum(p.numel() for p in m.parameters())
        self.assertGreaterEqual(n_params, 50_000)
        self.assertLessEqual(n_params, 62_000)
        for seq_len in (64, 128):
            x = torch.randint(0, 512, (2, seq_len), device="cuda")
            h = m.forward_hidden(x)
            y = m(x)
            self.assertEqual(h.shape, (2, seq_len, 64))
            self.assertEqual(y.shape, (2, seq_len, 512))
        gen, rep4 = m.generate([1, 2, 3, 4], max_new_tokens=16, rep_penalty=1.5)
        self.assertEqual(len(gen), 16)
        self.assertGreaterEqual(rep4, 0.0)

    def test_08_twosided_solis_op_norm_bound(self) -> None:
        torch.manual_seed(77)
        b_sz, t_len, d_k, d_v = 4, 48, 32, 32
        k = F.normalize(torch.randn(b_sz, t_len, d_k, device="cuda"), dim=-1)
        v = F.normalize(torch.randn(b_sz, t_len, d_v, device="cuda"), dim=-1)
        ones = torch.ones((b_sz, t_len, 1), device="cuda")
        _, max_op = two_sided_projection_sequential(k, v, ones, ones, ones, ones, return_max_op_norm=True)
        self.assertLessEqual(max_op, 1.0 + 1e-5)

        # Exact orthonormal 1-to-1 recall
        q_mat, _ = torch.linalg.qr(torch.randn(d_k, d_k, device="cuda", dtype=torch.float64))
        basis = q_mat.to(torch.float32)
        kf = basis[:16].unsqueeze(0).expand(2, -1, -1)
        vf = basis[16:32].unsqueeze(0).expand(2, -1, -1)
        o16 = torch.ones((2, 16, 1), device="cuda")
        st = two_sided_projection_sequential(kf, vf, o16, o16, o16, o16)
        pred = torch.bmm(kf, st)
        cos = float(F.cosine_similarity(pred.reshape(-1, d_v), vf.reshape(-1, d_v), dim=-1).mean().item())
        self.assertGreater(cos, 0.999)

    def test_09_discord_lab_lm_readonly_and_abstain(self) -> None:
        tok = ByteTokenizer()
        lm = build_english_lm(256, "s2", d_model=64, k_inner=2).cuda()
        lab = HelionDiscordLab(max_channels=16, device="cuda")
        lab.attach_lm(lm, tok)
        # Fit gate on simple English phrases
        id_texts = [f"The small cat walked home near the river {i}." for i in range(30)]
        feats, ents = [], []
        for s in id_texts:
            ft, ent = lab.extract_lm_features(s)
            feats.append(ft)
            ents.append(ent)
        lab.fit_abstention(np.stack(feats), np.asarray(ents))

        snap = lab.bank.m_assoc.clone()
        r_id = lab.handle_lm_query("The small cat walked home.", max_new_tokens=8, rep_penalty=1.5)
        self.assertIn(r_id.action, ("answered", "abstain_ood"))
        # Force extreme OOD abstention check using direct high-noise threshold test
        lab.abstention.q_thresh = -1.0
        r_ood = lab.handle_lm_query("zxq!@#$%^&*() 0xdeadbeef", max_new_tokens=8)
        self.assertEqual(r_ood.action, "abstain_ood")
        self.assertEqual(r_ood.reply, "I don't know yet.")
        self.assertTrue(torch.equal(snap, lab.bank.m_assoc))


if __name__ == "__main__":
    unittest.main()
