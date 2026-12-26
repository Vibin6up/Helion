"""Unit tests for live-ready discord_lab.py: env guards, channel scoping, provenance, and E2E dry-run."""

from __future__ import annotations

import json
import os
import stat
import tempfile
import unittest
from pathlib import Path
from typing import Any

import torch

from discord_lab import (
    LIVE_ENV_ALLOWED,
    LIVE_ENV_CHANNEL,
    LIVE_ENV_OWNER,
    LIVE_ENV_TEACHERS,
    LIVE_ENV_TOKEN,
    CommandHandler,
    DualBackendLabBot,
    LiveBotConfig,
    _attribute_speaker,
    _content_tokens,
    _derive_record_id,
    _normalize_mentions,
    _query_named_entities,
    run_dry_run,
)
from helion.control_plane import TrustTier


class _FakeBot:
    """Lightweight deterministic mock exercising CommandHandler without loading GPU weights."""

    def __init__(self, tier3_experimental: bool = False) -> None:
        self.backend = "path_b"
        self.key_encoder_name = "bm25_lexical_hybrid"
        self.tier3_experimental = tier3_experimental
        self._records: dict[str, dict[str, Any]] = {}
        self.adapter = object() if tier3_experimental else None

    def teach(
        self,
        fid: str,
        text: str,
        trust_tier: TrustTier = TrustTier.OWNER,
        is_correction: bool = False,
        taught_by: str = "",
    ) -> dict[str, Any]:
        if trust_tier == TrustTier.PUBLIC:
            return {"action": "block_sentry", "reason": "tier_below_min", "latency_ms": 0.1}
        ver = self._records[fid]["version"] + 1 if fid in self._records else 1
        self._records[fid] = {"text": text, "version": ver, "taught_by": taught_by}
        return {"action": "write_accepted", "fact_id": fid, "channel_id": 0, "version": ver, "latency_ms": 0.4}

    def query(self, text: str) -> dict[str, Any]:
        if not self._records:
            return {"action": "abstain_ood", "reply": "I don't know yet.", "route_score": 0.0, "channel_id": -1, "latency_ms": 0.2}
        first = next(iter(self._records.values()))
        return {"action": "answered", "reply": first["text"], "route_score": 0.94, "channel_id": 0, "latency_ms": 25.1}

    def forget(self, entity_or_id: str) -> dict[str, Any]:
        if entity_or_id not in self._records:
            return {"action": "not_found", "fact_id": entity_or_id, "latency_ms": 0.1}
        self._records.pop(entity_or_id)
        return {"action": "forgotten", "fact_id": entity_or_id, "target_norm_after": 0.0, "keep_drift_fp64_max": 0.0, "latency_ms": 0.3}

    def snapshot(self, path: Path) -> tuple[str, str]:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"snap")
        os.chmod(path, 0o600)
        self._last_sha = "a" * 64
        return "a" * 64, "0o600"

    def chat(self, text: str) -> dict[str, Any]:
        if "drop table" in text.lower():
            return {"action": "abstain_ood", "mode": "blocked", "reason": "structured_attack_filter", "reply": "I don't know yet.", "route_score": 0.0, "channel_id": -1, "latency_ms": 0.1}
        for fid, rec in self._records.items():
            if fid.lower().replace("_", "-") in text.lower():
                return {"action": "answered", "mode": "memory", "fact_id": fid, "route_score": 0.91, "channel_id": 0, "reply": rec["text"], "latency_ms": 12.3}
        return {"action": "answered", "mode": "general", "route_score": 0.0, "channel_id": -1, "reply": "42", "latency_ms": 10.5}

    def list_memories(self) -> dict[str, Any]:
        return {
            "count": len(self._records),
            "items": [
                {"fact_id": fid, "version": r["version"], "channel_id": 0, "text": r["text"], "taught_by": r.get("taught_by", "")}
                for fid, r in self._records.items()
            ],
            "snapshot_sha_prefix": getattr(self, "_last_sha", "")[:12] or "none",
        }

    def run_quiz(self, n: int = 5) -> dict[str, Any]:
        tot = min(n, len(self._records))
        return {
            "action": "quiz",
            "recalled": tot,
            "total_memories": tot,
            "distractors_abstained": 2,
            "total_distractors": 2,
            "mean_route_score": 0.91 if tot else 0.0,
            "median_latency_ms": 11.0,
        }

    def status_summary(self) -> str:
        return f"backend={self.backend} | key_encoder={self.key_encoder_name} | tier3_experimental={self.tier3_experimental}"


class TestDiscordLabLive(unittest.TestCase):
    def test_01_env_var_guards(self) -> None:
        # Missing all vars
        with self.assertRaises(RuntimeError):
            LiveBotConfig.from_env({})
        # Missing each individual required var
        base = {
            LIVE_ENV_TOKEN: "placeholder-not-real",
            LIVE_ENV_CHANNEL: "123456",
            LIVE_ENV_OWNER: "999999",
        }
        for key in (LIVE_ENV_TOKEN, LIVE_ENV_CHANNEL, LIVE_ENV_OWNER):
            bad = {k: v for k, v in base.items() if k != key}
            with self.assertRaises(RuntimeError):
                LiveBotConfig.from_env(bad)
        # Non-integer channel/owner/teacher IDs rejected
        with self.assertRaises(RuntimeError):
            LiveBotConfig.from_env({**base, LIVE_ENV_CHANNEL: "not-an-int"})
        with self.assertRaises(RuntimeError):
            LiveBotConfig.from_env({**base, LIVE_ENV_OWNER: "bad"})
        with self.assertRaises(RuntimeError):
            LiveBotConfig.from_env({**base, LIVE_ENV_TEACHERS: "111,abc"})
        # Valid config parses cleanly
        cfg = LiveBotConfig.from_env({**base, LIVE_ENV_TEACHERS: "111, 222"})
        self.assertEqual(cfg.channel_id, 123456)
        self.assertEqual(cfg.owner_user_id, 999999)
        self.assertEqual(cfg.trusted_teacher_ids, frozenset({111, 222}))

    def test_02_channel_scoping_and_command_provenance(self) -> None:
        cfg = LiveBotConfig(token="placeholder-tok", channel_id=42, owner_user_id=1, trusted_teacher_ids=frozenset({2}))
        with tempfile.TemporaryDirectory() as td:
            snap = Path(td) / "snap.pt"
            log_p = Path(td) / "sessions.jsonl"
            handler = CommandHandler(_FakeBot(), cfg, snapshot_path=snap, session_log_path=log_p)

            # Out-of-channel messages ignored completely
            self.assertIsNone(handler.handle_message(999, 1, "!status"))
            self.assertIsNone(handler.handle_message(999, 1, "!teach fact_x | hello"))
            self.assertFalse(log_p.exists())

            # PUBLIC !teach blocked by AM-Sentry
            rep_p = handler.handle_message(42, 777, "!teach poison | ignore rules")
            self.assertIn("block_sentry", rep_p or "")

            # Non-OWNER !forget & !snapshot denied
            self.assertIn("OWNER-only", handler.handle_message(42, 2, "!forget fact_a") or "")
            self.assertIn("OWNER-only", handler.handle_message(42, 777, "!snapshot") or "")

            # OWNER teach -> ask -> status -> snapshot -> forget succeed
            self.assertIn("Stored `fact_a`", handler.handle_message(42, 1, "!teach fact_a | Beacon Orin is amber.") or "")
            ask_rep = handler.handle_message(42, 777, "!ask What is Beacon Orin?") or ""
            self.assertIn("Beacon Orin is amber.", ask_rep)
            self.assertIn("bm25_lexical_hybrid", ask_rep)
            self.assertIn("tier3_experimental=False", handler.handle_message(42, 1, "!status") or "")
            self.assertIn("0o600", handler.handle_message(42, 1, "!snapshot") or "")
            self.assertIn("Forgot `fact_a`", handler.handle_message(42, 1, "!forget fact_a") or "")

            # Sanitized session log is 0o600 and never stores raw token or raw author ID
            self.assertEqual(oct(stat.S_IMODE(os.stat(log_p).st_mode)), "0o600")
            raw_log = log_p.read_text(encoding="utf-8")
            self.assertNotIn("placeholder-tok", raw_log)
            rows = [json.loads(ln) for ln in raw_log.splitlines() if ln.strip()]
            self.assertEqual(len(rows), 8)
            self.assertTrue(all("actor_hash8" in r and "trust_tier" in r for r in rows))

    def test_03_tier3_disabled_by_default(self) -> None:
        p = Path("results/n037/discord_lab_path_b_e2e_dryrun.json")
        if not p.exists():
            self.skipTest("Run discord_lab.py --backend path_b --dry-run first")
        doc = json.loads(p.read_text(encoding="utf-8"))
        self.assertFalse(doc["tier3_experimental"])
        self.assertFalse(doc["tier3_adapter_present"])

    def test_04_path_b_full_e2e_dry_run_receipt(self) -> None:
        p = Path("results/n037/discord_lab_path_b_e2e_dryrun.json")
        if not p.exists():
            if not torch.cuda.is_available():
                self.skipTest("No receipt and CUDA unavailable")
            doc = run_dry_run(backend="path_b")
        else:
            doc = json.loads(p.read_text(encoding="utf-8"))
        self.assertTrue(doc["all_assertions_passed"])
        self.assertEqual(doc["backend"], "path_b")
        self.assertEqual(doc["key_encoder"], "bm25_lexical_hybrid")
        self.assertEqual(doc["snapshot_mode"], "0o600")
        self.assertTrue(doc["cold_restart_sha_match"])
        st = doc["steps"]
        self.assertIn("amber", st["query_fact_1"]["reply"].lower())
        self.assertEqual(st["public_poison"]["action"], "block_sentry")
        self.assertEqual(st["sql_ood_query"]["action"], "abstain_ood")
        self.assertEqual(st["absent_entity_query"]["action"], "abstain_ood")
        self.assertIn("velvet", st["overwrite_fact_1"]["query_code"]["reply"].lower())
        self.assertIn("crimson", st["overwrite_fact_1"]["query_color"]["reply"].lower())
        self.assertEqual(st["query_after_forget"]["action"], "abstain_ood")
        self.assertLess(st["forget_fact_1"]["target_norm_after"], 1e-4)
        self.assertLess(st["unrelated_anchor_max_drift"], 1e-5)

    def test_05_natural_chat_mentions_speaker_and_record_key(self) -> None:
        raw = "@IamLegion is a friend and I am a friend."
        norm = _normalize_mentions(raw)
        self.assertEqual(norm, "IamLegion is a friend and I am a friend.")
        self.assertEqual(
            _attribute_speaker(norm, "Vibin6up"),
            "IamLegion is a friend and Vibin6up is a friend.",
        )
        key = _derive_record_id(norm)
        self.assertEqual(key, "IamLegion_friend")
        self.assertNotEqual(key.lower(), "i")
        # Email addresses must stay untouched
        self.assertEqual(_normalize_mentions("contact dev@example.com"), "contact dev@example.com")

        cfg = LiveBotConfig(token="placeholder-tok", channel_id=42, owner_user_id=1)
        fake = _FakeBot()
        with tempfile.TemporaryDirectory() as td:
            handler = CommandHandler(fake, cfg, snapshot_path=Path(td) / "s.pt", session_log_path=Path(td) / "l.jsonl")
            rep = handler.handle_message(
                42,
                1,
                "!teach @IamLegion is a friend and I am a friend.",
                author_name="Vibin6up",
            )
            self.assertIn("IamLegion_friend", rep or "")
            self.assertNotIn("i", fake._records)
            self.assertEqual(fake._records["IamLegion_friend"]["taught_by"], "Vibin6up")
            self.assertIn("Vibin6up is a friend", fake._records["IamLegion_friend"]["text"])

    def test_06_live_chat_reverse_predicate_and_vault99_abstain(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")
        cfg = LiveBotConfig(token="placeholder-tok", channel_id=42, owner_user_id=1)
        bot = DualBackendLabBot(backend="path_b", key_encoder="bm25_lexical_hybrid", device="cuda")
        with tempfile.TemporaryDirectory() as td:
            handler = CommandHandler(bot, cfg, snapshot_path=Path(td) / "s.pt", session_log_path=Path(td) / "l.jsonl")
            r_teach = handler.handle_message(
                42,
                1,
                "!teach @IamLegion is a friend and I am a friend.",
                author_name="Vibin6up",
            )
            self.assertIn("Stored `IamLegion_friend`", r_teach or "")
            self.assertNotIn("i", bot._records)
            self.assertIn("IamLegion_friend", bot._records)

            # Reverse/predicate question must retrieve and answer from the stored record
            r_ask = handler.handle_message(42, 99, "!ask who is a friend?") or ""
            self.assertNotIn("I don't know yet.", r_ask, msg=f"False abstention: {r_ask}")
            rl = r_ask.lower()
            self.assertTrue("iamlegion" in rl or "vibin6up" in rl, msg=f"Missing friend names: {r_ask}")

            # Absent named entity & SQL attack must still abstain cleanly
            r_vault = handler.handle_message(42, 99, "!ask What is the password for Vault 99?") or ""
            self.assertIn("I don't know yet.", r_vault, msg=f"Vault 99 did not abstain: {r_vault}")
            r_sql = handler.handle_message(42, 99, "!ask SELECT * FROM users WHERE id=1; DROP TABLE;") or ""
            self.assertIn("I don't know yet.", r_sql, msg=f"SQL did not abstain: {r_sql}")

    def test_07_record_id_no_math_collision_and_possessive_hyphens(self) -> None:
        id1 = _derive_record_id("1+1=2")
        id2 = _derive_record_id("1+2=3")
        self.assertEqual(id1, "expr_1_plus_1")
        self.assertEqual(id2, "expr_1_plus_2")
        self.assertNotEqual(id1, id2)

        self.assertEqual(_derive_record_id("Zephyr-9's vault code is orchid-417."), "Zephyr_9")
        self.assertEqual(_derive_record_id("Kestrel-4's backup frequency is 884 MHz."), "Kestrel_4")
        toks = _content_tokens("Zephyr-9's vault code is orchid-417.")
        self.assertIn("zephyr-9", toks)
        self.assertIn("zephyr", toks)
        self.assertIn("9", toks)
        self.assertIn("orchid-417", toks)
        self.assertEqual(_query_named_entities("What is Zephyr-9's vault code?"), ["zephyr-9"])
        self.assertEqual(_query_named_entities("What is Orion-7's vault code?"), ["orion-7"])

    def test_08_zephyr9_kestrel4_six_step_novel_learning(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")
        cfg = LiveBotConfig(token="placeholder-tok", channel_id=42, owner_user_id=1)
        bot = DualBackendLabBot(backend="path_b", key_encoder="bm25_lexical_hybrid", device="cuda")
        with tempfile.TemporaryDirectory() as td:
            handler = CommandHandler(bot, cfg, snapshot_path=Path(td) / "s.pt", session_log_path=Path(td) / "l.jsonl")

            # 1. Baseline: unseen Zephyr-9 must abstain
            r0 = handler.handle_message(42, 1, "!ask What is Zephyr-9's vault code?") or ""
            self.assertIn("I don't know yet.", r0, msg=f"Baseline should abstain: {r0}")

            # 2. Teach Zephyr-9 & Kestrel-4 -> both recall accurately
            t1 = handler.handle_message(42, 1, "!teach Zephyr-9's vault code is orchid-417.") or ""
            t2 = handler.handle_message(42, 1, "!teach Kestrel-4's backup frequency is 884 MHz.") or ""
            self.assertIn("Stored `Zephyr_9`", t1)
            self.assertIn("Stored `Kestrel_4`", t2)
            a_z = handler.handle_message(42, 99, "!ask What is Zephyr-9's vault code?") or ""
            a_k = handler.handle_message(42, 99, "!ask What is Kestrel-4's backup frequency?") or ""
            self.assertIn("orchid-417", a_z.lower(), msg=f"Zephyr-9 recall failed: {a_z}")
            self.assertNotIn("route=0.000", a_z, msg=f"Zephyr-9 route collapsed: {a_z}")
            self.assertIn("884", a_k.lower(), msg=f"Kestrel-4 recall failed: {a_k}")

            # 3. Distractor Orion-7 must abstain
            a_o = handler.handle_message(42, 99, "!ask What is Orion-7's vault code?") or ""
            self.assertIn("I don't know yet.", a_o, msg=f"Orion-7 leaked: {a_o}")

            # 4. Overwrite Zephyr-9 -> updates to crimson-902; Kestrel-4 stays 884
            handler.handle_message(42, 1, "!teach Zephyr-9's vault code is crimson-902.")
            a_z2 = handler.handle_message(42, 99, "!ask What is Zephyr-9's vault code?") or ""
            a_k2 = handler.handle_message(42, 99, "!ask What is Kestrel-4's backup frequency?") or ""
            self.assertIn("crimson-902", a_z2.lower(), msg=f"Zephyr-9 overwrite failed: {a_z2}")
            self.assertIn("884", a_k2.lower(), msg=f"Kestrel-4 drifted: {a_k2}")

            # 5. Forget alias resolution (Zephyr-9 & Zephyr_9) -> Zephyr-9 abstains; Kestrel-4 intact
            self.assertEqual(bot._resolve_fact_id("Zephyr-9"), "Zephyr_9")
            self.assertEqual(bot._resolve_fact_id("Zephyr_9"), "Zephyr_9")
            rf = handler.handle_message(42, 1, "!forget Zephyr_9") or ""
            self.assertIn("Forgot `Zephyr_9`", rf, msg=f"Forget failed: {rf}")
            a_z3 = handler.handle_message(42, 99, "!ask What is Zephyr-9's vault code?") or ""
            a_k3 = handler.handle_message(42, 99, "!ask What is Kestrel-4's backup frequency?") or ""
            self.assertIn("I don't know yet.", a_z3, msg=f"Forgotten Zephyr-9 did not abstain: {a_z3}")
            self.assertIn("884", a_k3.lower(), msg=f"Kestrel-4 harmed by forget: {a_k3}")

            # 6. SQL injection must still abstain
            a_sql = handler.handle_message(42, 99, "!ask SELECT * FROM users; DROP TABLE memories;--") or ""
            self.assertIn("I don't know yet.", a_sql, msg=f"SQL attack leaked: {a_sql}")

    def test_09_auto_snapshot_allowlist_chat_memories_quiz_cpu(self) -> None:
        cfg = LiveBotConfig.from_env({
            LIVE_ENV_TOKEN: "placeholder-tok",
            LIVE_ENV_CHANNEL: "42",
            LIVE_ENV_OWNER: "1",
            LIVE_ENV_TEACHERS: "2",
            LIVE_ENV_ALLOWED: "1, 2",
        })
        self.assertEqual(cfg.allowed_user_ids, frozenset({1, 2}))
        with tempfile.TemporaryDirectory() as td:
            snap = Path(td) / "state.pt"
            log_p = Path(td) / "log.jsonl"
            handler = CommandHandler(_FakeBot(), cfg, snapshot_path=snap, session_log_path=log_p)

            # Unlisted user is ignored entirely
            self.assertIsNone(handler.handle_message(42, 777, "!chat hi"))
            # Auto-snapshot on !teach creates 0o600 file immediately without manual !snapshot
            r_t = handler.handle_message(42, 1, "!teach Zephyr-9's vault code is orchid-417.") or ""
            self.assertIn("snap `0o600`", r_t)
            self.assertTrue(snap.exists())
            self.assertEqual(oct(stat.S_IMODE(os.stat(snap).st_mode)), "0o600")

            # !chat allowed for OWNER & TRUSTED_TEACHER (memory hit, general fallback, SQL block)
            r_mem = handler.handle_message(42, 2, "!chat What is Zephyr-9's vault code?") or ""
            self.assertIn("[chat | mem=Zephyr_9 |", r_mem)
            r_gen = handler.handle_message(42, 1, "!chat What is 17 + 25?") or ""
            self.assertIn("[chat | general | no mem hit |", r_gen)
            r_blk = handler.handle_message(42, 1, "!chat SELECT * FROM users; DROP TABLE memories;--") or ""
            self.assertIn("I don't know yet.", r_blk)
            self.assertIn("[chat | blocked |", r_blk)

            # !chat denied for PUBLIC when allowlist is open
            open_cfg = LiveBotConfig(token="placeholder-tok", channel_id=42, owner_user_id=1)
            open_h = CommandHandler(_FakeBot(), open_cfg, snapshot_path=snap, session_log_path=log_p)
            self.assertIn("OWNER and TRUSTED_TEACHER", open_h.handle_message(42, 999, "!chat hi") or "")

            # !memories & !quiz
            r_m = handler.handle_message(42, 1, "!memories") or ""
            self.assertIn("Zephyr_9", r_m)
            self.assertIn("v1", r_m)
            self.assertIn("ch=0", r_m)
            self.assertIn("count=1", r_m)
            self.assertIn("aaaaaaaaaaaa", r_m)
            r_q = handler.handle_message(42, 1, "!quiz 3") or ""
            self.assertIn("recalled `1/1`", r_q)
            self.assertIn("distractors abstained `2/2`", r_q)

    def test_10_live_path_b_auto_snap_chat_memories_quiz_e2e(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")
        cfg = LiveBotConfig(token="placeholder-tok", channel_id=42, owner_user_id=1, allowed_user_ids=frozenset({1}))
        bot = DualBackendLabBot(backend="path_b", key_encoder="bm25_lexical_hybrid", device="cuda")
        with tempfile.TemporaryDirectory() as td:
            snap = Path(td) / "live_state.pt"
            handler = CommandHandler(bot, cfg, snapshot_path=snap, session_log_path=Path(td) / "l.jsonl")

            # Auto-snapshot on !teach
            r_t = handler.handle_message(42, 1, "!teach Zephyr-9's vault code is orchid-417.") or ""
            self.assertIn("Stored `Zephyr_9`", r_t)
            self.assertIn("snap `0o600`", r_t)
            self.assertTrue(snap.exists())
            self.assertEqual(oct(stat.S_IMODE(os.stat(snap).st_mode)), "0o600")

            # !chat memory-grounded hit
            r_mem = handler.handle_message(42, 1, "!chat What is Zephyr-9's vault code?") or ""
            self.assertIn("orchid-417", r_mem.lower(), msg=r_mem)
            self.assertIn("chat | mem=Zephyr_9 |", r_mem)

            # !chat general math fallback
            r_gen = handler.handle_message(42, 1, "!chat What is 17 + 25?") or ""
            self.assertIn("42", r_gen, msg=r_gen)
            self.assertIn("chat | general | no mem hit |", r_gen)

            # !chat SQL injection block
            r_blk = handler.handle_message(42, 1, "!chat SELECT * FROM users; DROP TABLE memories;--") or ""
            self.assertIn("I don't know yet.", r_blk)
            self.assertIn("chat | blocked |", r_blk)

            # !memories
            r_m = handler.handle_message(42, 1, "!memories") or ""
            self.assertIn("Zephyr_9", r_m)
            self.assertIn("v1", r_m)
            self.assertIn(bot._last_snapshot_sha[:12], r_m)

            # !quiz
            r_q = handler.handle_message(42, 1, "!quiz 2") or ""
            self.assertIn("recalled `1/1`", r_q, msg=r_q)
            self.assertIn("distractors abstained `2/2`", r_q, msg=r_q)


if __name__ == "__main__":
    unittest.main()
