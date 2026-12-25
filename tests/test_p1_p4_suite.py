"""Unit tests for the Helion x Solis Speed, Accuracy, RSI & Path B Suite."""

from __future__ import annotations

import math
import unittest

import numpy as np
import torch
import torch.nn.functional as F

from helion.cuda_ext import capture_ptxas_report, f1_w8a16_forward, query_w8a16_attrs
from helion.english_lm import (
    ConformalAbstentionGate,
    MultiLayerHelionLM,
    MultiLayerPlainGPT,
    build_english_lm,
    entity_consistency_qa_probe,
)
from helion.packing import W8A16_64K_D_IN, W8A16_64K_D_OUT, W8A16_64K_D_STATE, W8A16_64K_N_S, pack_weights_w8a16_64k
from helion.qwen_sidecar import LatentHippocampusAdapter, PlainVectorRAG
from helion.solis_upgrades import gdn2_sequential


class TestP1P4Suite(unittest.TestCase):
    def test_01_token_indexed_cosine_math(self) -> None:
        # Verify token-indexed cosine stays high during small-batch ep=0 (vs step-indexed trap)
        tr_toks = 23_704_299
        total_toks = 8 * tr_toks
        lr_after_ep0 = 3e-3 * (0.1 + 0.45 * (1.0 + math.cos(math.pi * (tr_toks / total_toks))))
        self.assertGreater(lr_after_ep0, 2.8e-3)

    def test_02_bucketed_conformal_gate(self) -> None:
        rng = np.random.default_rng(7)
        feats_s = rng.normal(0.0, 0.5, size=(40, 16))
        feats_l = rng.normal(2.0, 0.5, size=(40, 16))
        ents = rng.uniform(0.5, 1.0, size=80)
        lens = np.concatenate([np.full(40, 40), np.full(40, 140)])
        gate = ConformalAbstentionGate(alpha=0.10)
        gate.fit_bucketed(np.vstack([feats_s, feats_l]), ents, lens, edges=(64, 128), alpha=0.05)
        self.assertFalse(gate.should_abstain_len(feats_s[0], 0.7, 40))
        self.assertTrue(gate.should_abstain_len(rng.normal(10.0, 0.5, size=16), 3.0, 40))

    def test_03_w8a16_12_kernels_zero_spill_and_exec(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")
        rep = capture_ptxas_report(force_rebuild=False)
        self.assertEqual(len(rep["kernels"]), 12)
        self.assertFalse(rep["any_spill"])
        attrs = query_w8a16_attrs()
        self.assertEqual(attrs["local_bytes_per_thread"], 0)
        self.assertEqual(attrs["matrix_weight_params"], 52224)

        torch.manual_seed(11)
        wc = torch.randn(W8A16_64K_D_STATE, 3, W8A16_64K_N_S, device="cuda") * 0.05
        wi = torch.randn(W8A16_64K_D_IN, 3, W8A16_64K_N_S, device="cuda") * 0.05
        wo = torch.randn(W8A16_64K_D_OUT, 3, W8A16_64K_N_S, device="cuda") * 0.05
        bc = torch.zeros(3, W8A16_64K_N_S, device="cuda")
        p1 = torch.zeros(3, W8A16_64K_N_S, device="cuda")
        p2 = torch.ones(W8A16_64K_N_S, device="cuda")
        p3 = torch.full((W8A16_64K_N_S,), 0.2, device="cuda")
        blob, _ = pack_weights_w8a16_64k(wc, wi, wo, bc, p1, p2, p3, device="cuda")
        self.assertEqual(blob.numel(), 65536)
        y, st, _ = f1_w8a16_forward(blob, torch.randn(16, 64, device="cuda"), k_max=4)
        self.assertEqual(tuple(y.shape), (16, 16))
        self.assertTrue(torch.all(st == 4).item())

    def test_04_step_b1_exact_gdn2_parity(self) -> None:
        m = build_english_lm(512, "s2", d_model=64, k_inner=2).cuda().eval()
        ids = torch.tensor([[1, 5, 12, 33, 7, 9]], dtype=torch.long, device="cuda")
        with torch.no_grad():
            x = m.emb(ids)
            k = F.normalize(m.w_k(x), dim=-1)
            v = m.w_v(x)
            a = torch.sigmoid(m.w_alpha(x)).clamp(0.5, 0.999)
            b = 2.0 * torch.sigmoid(m.w_erase(x))
            w = torch.sigmoid(m.w_write(x))
            s_seq = gdn2_sequential(k, v, a, b, w)

            st = m.init_b1_state("cuda", torch.float32)
            for t in range(ids.shape[1]):
                _, _, st = m.step_b1(ids[0, t : t + 1], st)
            self.assertLess((s_seq - st).abs().max().item(), 1e-5)

    def test_05_multilayer_3m_param_match(self) -> None:
        m_s2 = MultiLayerHelionLM(vocab_size=4096, d_model=256, n_layers=6, core_kind="s2", d_core=192, k_inner=2)
        m_lru = MultiLayerHelionLM(vocab_size=4096, d_model=256, n_layers=5, core_kind="rg_lru", d_core=192, k_inner=2)
        m_gpt = MultiLayerPlainGPT(vocab_size=4096, d_model=256, n_layers=4, n_heads=8, d_ff=512)
        counts = [sum(p.numel() for p in m.parameters()) for m in (m_s2, m_lru, m_gpt)]
        for c in counts:
            self.assertGreater(c, 2_500_000)
            self.assertLess(c, 4_200_000)
        x = torch.randint(0, 4096, (2, 16))
        for m in (m_s2, m_lru, m_gpt):
            self.assertEqual(tuple(m(x).shape), (2, 16, 4096))

    def test_06_entity_qa_and_plain_rag(self) -> None:
        items = entity_consistency_qa_probe()
        self.assertEqual(len(items), 50)
        rag = PlainVectorRAG()
        k = np.eye(8)[0]
        rag.add(k, "hello", 3)
        lbl, _ = rag.query(k)
        self.assertEqual(lbl, 3)
        self.assertEqual(rag.naive_forget_exact("hello"), 1)
        ad = LatentHippocampusAdapter(64, 128, 256)
        self.assertEqual(tuple(ad(torch.randn(1, 64)).shape), (1, 256))


if __name__ == "__main__":
    unittest.main()
