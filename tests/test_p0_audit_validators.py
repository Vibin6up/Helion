"""P0 Audit & Validator Tests (Astra 24c941f remediation).

Covers:
  - Causal vector-following gate sensitivity (legacy vs strict gate)
  - Strict release-mode receipt validator (missing file, missing/dup seed, corrupt denom,
    contradictory passing aggregate, passing naive negative control)
  - P4 split-leakage validator (explicitly flags 50/50 overlap on legacy fixture; enforces 0)
  - Exact finite-sample split-conformal order statistics & group-disjoint bucketing
"""

from __future__ import annotations

import copy
import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from benchmarks.p4_rsi_closed_loop import _build_transfer_grammar_sets
from helion.english_lm import ConformalAbstentionGate, exact_conformal_threshold
from helion.qwen_sidecar import check_tier3_causal_follow_gate, check_tier3_collapse_gate
from helion.receipt_validator import (
    assert_p4_split_disjoint,
    assert_valid_tier3_collapse_receipt,
    validate_p4_split_disjoint,
    validate_tier3_collapse_receipt,
)


class TestP0AuditValidators(unittest.TestCase):
    def test_01_causal_follow_gate_sensitivity(self) -> None:
        p = Path("results/path_b/path_b_tier3_collapse_control.json")
        self.assertTrue(p.exists(), "Historical n036 receipt must exist")
        doc = json.loads(p.read_text(encoding="utf-8"))
        agg = dict(doc["anti_collapse_counterfactual"]["aggregate"])

        # Real receipt passes both legacy and strict gates
        self.assertTrue(check_tier3_collapse_gate(agg))
        self.assertTrue(check_tier3_causal_follow_gate(agg))

        # Forcing swapped-target follow to 0.0: legacy stays True (documented gap), strict MUST fail
        zero_swap = dict(agg, on_shuffled_follows_swapped_target=0.0)
        self.assertTrue(check_tier3_collapse_gate(zero_swap))
        self.assertFalse(check_tier3_causal_follow_gate(zero_swap))

        # Missing or non-finite field must also fail strict gate
        missing_swap = {k: v for k, v in agg.items() if k != "on_shuffled_follows_swapped_target"}
        self.assertFalse(check_tier3_causal_follow_gate(missing_swap))
        nan_swap = dict(agg, on_shuffled_follows_swapped_target=float("nan"))
        self.assertFalse(check_tier3_causal_follow_gate(nan_swap))

    def test_02_strict_receipt_validator_release_mode(self) -> None:
        p = Path("results/path_b/path_b_tier3_collapse_control.json")
        self.assertTrue(p.exists())
        # Real archived n036 receipt passes strict validator
        assert_valid_tier3_collapse_receipt(p)
        base_doc = json.loads(p.read_text(encoding="utf-8"))

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)

            # (a) Missing file
            errs_missing = validate_tier3_collapse_receipt(td_p / "nonexistent.json")
            self.assertTrue(any("Missing receipt" in e for e in errs_missing))

            # (b) Missing seed 44
            d_miss = copy.deepcopy(base_doc)
            d_miss["anti_collapse_counterfactual"]["per_seed"] = [
                r for r in d_miss["anti_collapse_counterfactual"]["per_seed"] if r["seed"] != 44
            ]
            fp = td_p / "miss_seed.json"
            fp.write_text(json.dumps(d_miss), encoding="utf-8")
            self.assertTrue(validate_tier3_collapse_receipt(fp))

            # (c) Duplicate seed 42
            d_dup = copy.deepcopy(base_doc)
            d_dup["anti_collapse_counterfactual"]["per_seed"][1] = copy.deepcopy(
                d_dup["anti_collapse_counterfactual"]["per_seed"][0]
            )
            fp = td_p / "dup_seed.json"
            fp.write_text(json.dumps(d_dup), encoding="utf-8")
            errs_dup = validate_tier3_collapse_receipt(fp)
            self.assertTrue(any("duplicate seed" in e for e in errs_dup), msg=str(errs_dup))

            # (d) Corrupt denominator (n_facts=15 and non-integer rate)
            d_den = copy.deepcopy(base_doc)
            d_den["anti_collapse_counterfactual"]["per_seed"][0]["n_facts"] = 15
            fp = td_p / "bad_denom.json"
            fp.write_text(json.dumps(d_den), encoding="utf-8")
            errs_den = validate_tier3_collapse_receipt(fp)
            self.assertTrue(any("corrupt denominator" in e for e in errs_den), msg=str(errs_den))

            d_frac = copy.deepcopy(base_doc)
            d_frac["anti_collapse_counterfactual"]["per_seed"][0]["on_matched"] = 0.97
            fp = td_p / "bad_frac.json"
            fp.write_text(json.dumps(d_frac), encoding="utf-8")
            errs_frac = validate_tier3_collapse_receipt(fp)
            self.assertTrue(any("integer count" in e for e in errs_frac), msg=str(errs_frac))

            # (e) Passing aggregate with failing seed
            d_con = copy.deepcopy(base_doc)
            d_con["anti_collapse_counterfactual"]["per_seed"][0]["on_mean"] = 0.25
            d_con["anti_collapse_counterfactual"]["per_seed"][0]["gate_passed"] = False
            fp = td_p / "contra.json"
            fp.write_text(json.dumps(d_con), encoding="utf-8")
            errs_con = validate_tier3_collapse_receipt(fp)
            self.assertTrue(
                any("contradictory passing aggregate" in e or "failed check_tier3_causal_follow_gate" in e for e in errs_con),
                msg=str(errs_con),
            )

            # (f) Passing naive-collapse negative control
            d_neg = copy.deepcopy(base_doc)
            neg = d_neg["naive_collapse_control"]
            for r in neg["per_seed"]:
                r["on_mean"] = 0.0
                r["on_shuffled"] = 0.0
                r["delta_geometry"]["mean_pairwise_cos"] = 0.2
                r["gate_passed"] = True
            neg["aggregate"]["on_mean"] = 0.0
            neg["aggregate"]["on_shuffled"] = 0.0
            neg["aggregate"]["delta_geometry"]["mean_pairwise_cos"] = 0.2
            neg["aggregate"]["gate_passed"] = True
            fp = td_p / "bad_neg.json"
            fp.write_text(json.dumps(d_neg), encoding="utf-8")
            errs_neg = validate_tier3_collapse_receipt(fp)
            self.assertTrue(any("MUST fail" in e for e in errs_neg), msg=str(errs_neg))

    def test_03_p4_split_leakage_flags_legacy_and_enforces_zero(self) -> None:
        tr, te = _build_transfer_grammar_sets()
        rep = validate_p4_split_disjoint(tr, te)
        self.assertEqual(rep["train_total"], 100)
        self.assertEqual(rep["train_unique"], 10)
        self.assertEqual(rep["eval_total"], 50)
        self.assertEqual(rep["eval_unique"], 10)
        self.assertEqual(rep["eval_row_overlap_with_train"], 50)
        self.assertEqual(rep["unique_overlap_train_eval"], 10)
        self.assertEqual(rep["unique_unseen_eval"], 0)
        self.assertFalse(rep["disjoint"])
        with self.assertRaises(ValueError):
            assert_p4_split_disjoint(tr, te)

        # Disjoint split passes cleanly
        good_tr = [("sg_sv", "The fox runs.", "The fox run.")]
        good_rp = [("sg_sv", "The bear sleeps.", "The bear sleep.")]
        good_ev = [("sg_sv", "The deer swims.", "The deer swim.")]
        ok = assert_p4_split_disjoint(good_tr, good_ev, replay_pairs=good_rp)
        self.assertTrue(ok["disjoint"])
        self.assertEqual(ok["unique_unseen_eval"], 1)

        # Replay overlap must fail
        with self.assertRaises(ValueError):
            assert_p4_split_disjoint(good_tr, good_rp, replay_pairs=good_rp)

    def test_04_exact_split_conformal_order_statistic_and_group_disjoint(self) -> None:
        # 1..20, alpha=0.10 -> k = ceil(21 * 0.90) = 19 -> exact order stat 19.0 (NOT 19.05!)
        thr1, k1, h1 = exact_conformal_threshold(np.arange(1.0, 21.0), alpha=0.10)
        self.assertEqual(k1, 19)
        self.assertEqual(thr1, 19.0)
        self.assertFalse(h1)

        # 1..19, alpha=0.05 -> k = ceil(20 * 0.95) = 19 -> exact order stat 19.0
        thr2, k2, h2 = exact_conformal_threshold(np.arange(1.0, 20.0), alpha=0.05)
        self.assertEqual(k2, 19)
        self.assertEqual(thr2, 19.0)
        self.assertFalse(h2)

        # 1..10, alpha=0.05 -> k = ceil(11 * 0.95) = 11 > 10 -> (+inf, 11, heuristic=True)
        thr3, k3, h3 = exact_conformal_threshold(np.arange(1.0, 11.0), alpha=0.05)
        self.assertEqual(k3, 11)
        self.assertTrue(math.isinf(thr3) and thr3 > 0)
        self.assertTrue(h3)

        # Group-disjoint fit_bucketed + diagnostics
        rng = np.random.default_rng(7)
        feats = rng.normal(size=(120, 8))
        ents = rng.uniform(1.0, 2.0, size=120)
        lens = np.array([40] * 60 + [80] * 40 + [140] * 20)
        groups = np.arange(120)
        gate = ConformalAbstentionGate(alpha=0.10, entropy_weight=0.0, shrinkage=0.20)
        gate.fit_bucketed(feats, ents, lens, edges=(64, 128), alpha=0.10, group_ids=groups)
        diag = gate.bucket_diagnostics()
        self.assertTrue(diag["global"]["group_disjoint"])
        self.assertFalse(diag["global"]["is_heuristic"])
        self.assertTrue(diag["bucket_0"]["group_disjoint"])
        self.assertFalse(diag["bucket_0"]["is_heuristic"])
        # Bucket 2 has 20 total -> 12 fit / 8 cal (< 9 needed for alpha=0.10) -> MUST be labeled heuristic!
        self.assertTrue(diag["bucket_2"]["is_heuristic"])
        self.assertEqual(diag["bucket_2"]["n_cal"], 8)


if __name__ == "__main__":
    unittest.main()
