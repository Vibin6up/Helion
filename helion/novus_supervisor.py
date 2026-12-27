"""Phase 9 Pillar 9C: Hard Trust-Boundary Supervisor for Unattended RSI Cycles.

100% clean-room original Python/PyTorch implementation.
Attribution:
  The bounded trust-boundary supervisor pattern (non-blocking workspace locking,
  mandatory SHA-256 restart re-verification, `<= 600`-char retry feedback cap,
  exponential backoff, and 3-failure hard halt) is conceptually inspired by
  `@tomdcore` (Tomás Correia) and https://github.com/Toolbloxindex/OpenStriker
  (MIT License). No external source code or assets are copied.

Standalone read-only dry-run CLI:
  PYTHONPATH=. python3 -m helion.novus_supervisor --dry-run
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import shutil
import stat
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping

import torch

from helion.io_utils import atomic_write_bytes
from helion.novus_adversarial_audit import AuditCertificate, verify_certificate_integrity
from helion.novus_rsi import TrainableNeuralKeyProjector

DEFAULT_SUPERVISOR_RECEIPT_PATH = Path("logs/novus_supervisor_receipt.json")


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass(frozen=True)
class SupervisorPolicy:
    """Immutable trust-boundary supervisor policy."""

    max_consecutive_failures: int = 3
    max_feedback_chars: int = 600
    base_backoff_s: int = 30
    max_backoff_s: int = 3600
    require_restart_reverify: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_consecutive_failures": int(self.max_consecutive_failures),
            "max_feedback_chars": int(self.max_feedback_chars),
            "base_backoff_s": int(self.base_backoff_s),
            "max_backoff_s": int(self.max_backoff_s),
            "require_restart_reverify": bool(self.require_restart_reverify),
        }


class NovusSupervisor:
    """Wraps NovusSleepCycle with lock, restart SHA re-verification, backoff & 3-failure halt."""

    def __init__(
        self,
        *,
        policy: SupervisorPolicy | None = None,
        receipt_path: str | Path = DEFAULT_SUPERVISOR_RECEIPT_PATH,
        lock_path: str | Path | None = None,
    ) -> None:
        self.policy = policy or SupervisorPolicy()
        self.receipt_path = Path(receipt_path)
        self.lock_path = Path(lock_path) if lock_path is not None else self.receipt_path.parent / ".novus_supervisor.lock"
        self.state: dict[str, Any] = self._load_receipt()

    def _default_state(self) -> dict[str, Any]:
        return {
            "status": "HEALTHY",
            "halted": False,
            "halt_reason": "",
            "consecutive_failures": 0,
            "backoff_s": 0,
            "last_feedback": "",
            "last_decision": "",
            "cycles_run": 0,
            "tamper_reasons": [],
            "artifact_hashes": {},
            "policy": self.policy.to_dict(),
            "updated_utc": "",
        }

    def _load_receipt(self) -> dict[str, Any]:
        if not self.receipt_path.exists():
            return self._default_state()
        try:
            data = json.loads(self.receipt_path.read_text(encoding="utf-8"))
            st = self._default_state()
            st.update({k: v for k, v in data.items() if k != "policy"})
            st["policy"] = self.policy.to_dict()
            return st
        except (OSError, json.JSONDecodeError):
            return self._default_state()

    def _save_receipt(self) -> str:
        self.state["policy"] = self.policy.to_dict()
        self.state["updated_utc"] = datetime.now(timezone.utc).isoformat()
        raw = (json.dumps(self.state, indent=2, sort_keys=True) + "\n").encode("utf-8")
        atomic_write_bytes(self.receipt_path, raw, mode=0o600)
        return oct(stat.S_IMODE(os.stat(self.receipt_path).st_mode))

    def truncate_feedback(self, text: str) -> str:
        """Strictly cap retry/failure feedback to <= policy.max_feedback_chars."""
        s = str(text or "").strip()
        cap = int(self.policy.max_feedback_chars)
        if len(s) <= cap:
            return s
        if cap <= 3:
            return s[:cap]
        return s[: cap - 3] + "..."

    def compute_backoff_s(self, consecutive_failures: int) -> int:
        k = max(0, int(consecutive_failures))
        if k == 0:
            return 0
        raw = int(self.policy.base_backoff_s) * (2 ** (k - 1))
        return int(min(int(self.policy.max_backoff_s), raw))

    def reset_halt(self) -> None:
        """Explicit operator reset clearing halt/failure counters."""
        self.state["status"] = "HEALTHY"
        self.state["halted"] = False
        self.state["halt_reason"] = ""
        self.state["consecutive_failures"] = 0
        self.state["backoff_s"] = 0
        self.state["tamper_reasons"] = []
        self._save_receipt()

    def _collect_artifact_hashes(
        self,
        gen_dir: Path,
        synth_path: Path | None,
        induced_path: Path | None,
        queue_path: Path | None = None,
    ) -> dict[str, str]:
        hashes: dict[str, str] = {}
        for gp in sorted(gen_dir.glob("novus_gen_*.pt")):
            hashes[gp.name] = _file_sha256(gp)
        if synth_path is not None and synth_path.exists():
            hashes[synth_path.name] = _file_sha256(synth_path)
        if induced_path is not None and induced_path.exists():
            hashes[induced_path.name] = _file_sha256(induced_path)
        if queue_path is not None and queue_path.exists():
            hashes[queue_path.name] = _file_sha256(queue_path)
        return hashes

    def verify_artifacts(
        self,
        gen_dir: str | Path,
        *,
        synth_path: str | Path | None = None,
        induced_path: str | Path | None = None,
        queue_path: str | Path | None = None,
        check_against_prior: bool = True,
    ) -> tuple[bool, list[str], dict[str, str]]:
        """Mandatory restart re-verification of checkpoint hashes, AuditCertificates & induction queue."""
        gdir = Path(gen_dir)
        sp = Path(synth_path) if synth_path is not None else (gdir / "novus_synthesized_skills.json")
        ip = Path(induced_path) if induced_path is not None else (gdir / "novus_induced_skills.json")
        qp = Path(queue_path) if queue_path is not None else (gdir / "novus_induction_queue.json")
        reasons: list[str] = []

        # 1. Verify internal SHA-256 self-consistency of every novus_gen_*.pt checkpoint
        for gp in sorted(gdir.glob("novus_gen_*.pt")):
            try:
                ckpt = torch.load(gp, map_location="cpu", weights_only=False)
                expected_sha = str(ckpt.get("state_sha256", ""))
                sd = ckpt.get("state_dict")
                if not expected_sha or not isinstance(sd, Mapping):
                    reasons.append(f"invalid_checkpoint:{gp.name}")
                    continue
                proj = TrainableNeuralKeyProjector()
                proj.load_state_dict(sd, strict=True)
                actual_sha = proj.state_sha256()
                if actual_sha != expected_sha:
                    reasons.append(f"checkpoint_sha_mismatch:{gp.name}:{actual_sha[:12]}!={expected_sha[:12]}")
            except Exception as exc:
                reasons.append(f"checkpoint_load_error:{gp.name}:{type(exc).__name__}")

        # 2. Verify persisted AuditCertificates for synthesized & induced skills
        for label, store_p in (("synth", sp), ("induced", ip)):
            if not store_p.exists():
                continue
            try:
                data = json.loads(store_p.read_text(encoding="utf-8"))
                for item in data.get("skills", []):
                    src = str(item.get("source_code", ""))
                    cert = item.get("audit_certificate")
                    sid = str(item.get("spec_id", item.get("fact_id", "unknown")))
                    if cert is not None or label == "induced":
                        ok_c, r_c = verify_certificate_integrity(src, cert)
                        if not ok_c:
                            reasons.append(f"cert_tamper:{label}:{sid}:{r_c}")
            except Exception as exc:
                reasons.append(f"store_parse_error:{label}:{type(exc).__name__}")

        # 2b. Validate induction queue JSON structure when present
        if qp.exists():
            try:
                qdata = json.loads(qp.read_text(encoding="utf-8"))
                if not isinstance(qdata, Mapping) or not isinstance(qdata.get("proposals", []), list):
                    reasons.append("store_schema_invalid:induction_queue")
            except Exception as exc:
                reasons.append(f"store_parse_error:induction_queue:{type(exc).__name__}")

        # 3. Compare live artifact file SHA-256s against prior supervisor receipt (when recorded)
        current_hashes = self._collect_artifact_hashes(gdir, sp, ip, qp)
        if check_against_prior and self.state.get("artifact_hashes"):
            prior = dict(self.state["artifact_hashes"])
            for name, old_sha in prior.items():
                cur_sha = current_hashes.get(name)
                if cur_sha is None:
                    reasons.append(f"artifact_missing:{name}")
                elif cur_sha != old_sha:
                    reasons.append(f"artifact_hash_mismatch:{name}:{cur_sha[:12]}!={old_sha[:12]}")

        return (len(reasons) == 0), reasons, current_hashes

    def run_cycle(
        self,
        bot: Any,
        sleep_cycle: Any,
        *,
        cycle_fn: Callable[[], dict[str, Any]] | None = None,
        n_practice: int = 8,
        n_eval: int = 8,
        seed: int = 42,
        enable_gap_synthesis: bool = True,
        synth_backend: Any | None = None,
        optimizer_mode: str = "metric_polar",
    ) -> dict[str, Any]:
        """Execute a single lock-guarded, tamper-checked, backoff-enforced sleep cycle."""
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        lock_fd = os.open(str(self.lock_path), os.O_CREAT | os.O_RDWR, 0o600)
        try:
            try:
                fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return {
                    "supervisor_status": "LOCKED_BUSY",
                    "decision": "SKIPPED",
                    "halted": bool(self.state.get("halted", False)),
                    "receipt_path": str(self.receipt_path),
                }

            # Honor existing halt state until explicitly reset
            if self.state.get("halted", False):
                return {
                    "supervisor_status": str(self.state.get("status", "HALTED_MAX_FAILURES")),
                    "decision": "SKIPPED",
                    "halted": True,
                    "halt_reason": str(self.state.get("halt_reason", "")),
                    "receipt_path": str(self.receipt_path),
                }

            # Mandatory restart re-verification before running any cycle
            gdir = Path(getattr(bot, "gen_dir", "logs"))
            sp = getattr(bot, "synthesized_skills_path", gdir / "novus_synthesized_skills.json")
            ip = getattr(bot, "induced_skills_path", gdir / "novus_induced_skills.json")
            qp = getattr(bot, "induction_queue_path", gdir / "novus_induction_queue.json")
            if self.policy.require_restart_reverify:
                ok_v, v_reasons, cur_hashes = self.verify_artifacts(
                    gdir,
                    synth_path=sp,
                    induced_path=ip,
                    queue_path=qp,
                    check_against_prior=True,
                )
                if not ok_v:
                    fb = self.truncate_feedback("; ".join(v_reasons))
                    self.state["status"] = "TAMPER_DETECTED"
                    self.state["halted"] = True
                    self.state["halt_reason"] = "TAMPER_DETECTED"
                    self.state["tamper_reasons"] = v_reasons[:8]
                    self.state["last_feedback"] = fb
                    self.state["last_decision"] = "TAMPER_DETECTED"
                    mode = self._save_receipt()
                    return {
                        "supervisor_status": "TAMPER_DETECTED",
                        "decision": "TAMPER_DETECTED",
                        "halted": True,
                        "tamper_reasons": v_reasons,
                        "feedback": fb,
                        "receipt_path": str(self.receipt_path),
                        "receipt_mode": mode,
                    }
            else:
                cur_hashes = self._collect_artifact_hashes(gdir, Path(sp), Path(ip), Path(qp))

            # Execute wrapped cycle
            try:
                if cycle_fn is not None:
                    rep = dict(cycle_fn())
                else:
                    rep = dict(
                        sleep_cycle.run(
                            bot,
                            n_practice=n_practice,
                            n_eval=n_eval,
                            seed=seed,
                            synth_backend=synth_backend,
                            enable_gap_synthesis=enable_gap_synthesis,
                            optimizer_mode=optimizer_mode,
                        )
                    )
            except Exception as exc:
                rep = {
                    "decision": "ROLLED_BACK",
                    "fail_reasons": [f"cycle_exception:{type(exc).__name__}:{exc}"],
                }

            decision = str(rep.get("decision", "ROLLED_BACK"))
            self.state["cycles_run"] = int(self.state.get("cycles_run", 0)) + 1
            self.state["last_decision"] = decision

            if decision == "PROMOTED":
                self.state["status"] = "HEALTHY"
                self.state["halted"] = False
                self.state["halt_reason"] = ""
                self.state["consecutive_failures"] = 0
                self.state["backoff_s"] = 0
                self.state["last_feedback"] = ""
                self.state["tamper_reasons"] = []
                self.state["artifact_hashes"] = self._collect_artifact_hashes(gdir, Path(sp), Path(ip), Path(qp))
            else:
                fails = int(self.state.get("consecutive_failures", 0)) + 1
                backoff = self.compute_backoff_s(fails)
                raw_fb = "; ".join(str(x) for x in rep.get("fail_reasons", ())) or f"decision={decision}"
                fb = self.truncate_feedback(raw_fb)
                self.state["consecutive_failures"] = fails
                self.state["backoff_s"] = backoff
                self.state["last_feedback"] = fb
                self.state["artifact_hashes"] = cur_hashes
                if fails >= int(self.policy.max_consecutive_failures):
                    self.state["status"] = "HALTED_MAX_FAILURES"
                    self.state["halted"] = True
                    self.state["halt_reason"] = "HALTED_MAX_FAILURES"
                else:
                    self.state["status"] = "BACKOFF"
                    self.state["halted"] = False

            mode = self._save_receipt()
            rep["supervisor_status"] = str(self.state["status"])
            rep["halted"] = bool(self.state["halted"])
            rep["consecutive_failures"] = int(self.state["consecutive_failures"])
            rep["backoff_s"] = int(self.state["backoff_s"])
            rep["feedback"] = str(self.state["last_feedback"])
            rep["receipt_path"] = str(self.receipt_path)
            rep["receipt_mode"] = mode
            return rep
        finally:
            try:
                fcntl.flock(lock_fd, fcntl.LOCK_UN)
            except OSError:
                pass
            os.close(lock_fd)

    @classmethod
    def run_dry_copy(
        cls,
        logs_dir: str | Path = "logs",
        *,
        device: str = "cuda",
        seed: int = 42,
        n_practice: int = 8,
    ) -> dict[str, Any]:
        """Run isolated temp-copy artifact verification + supervisor health check (zero live mutation)."""
        src_dir = Path(logs_dir)
        t0 = time.perf_counter()
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            for fn in ("novus_synthesized_skills.json", "novus_induced_skills.json", "novus_induction_queue.json"):
                s = src_dir / fn
                if s.exists():
                    shutil.copy2(s, tdp / fn)
            for gp in sorted(src_dir.glob("novus_gen_*.pt")):
                shutil.copy2(gp, tdp / gp.name)

            sup = cls(
                receipt_path=tdp / "novus_supervisor_receipt.json",
                lock_path=tdp / ".novus_supervisor.lock",
            )
            ok, reasons, hashes = sup.verify_artifacts(tdp, check_against_prior=False)
            sup.state["artifact_hashes"] = hashes
            if not ok:
                sup.state["status"] = "TAMPER_DETECTED"
                sup.state["halted"] = True
                sup.state["tamper_reasons"] = reasons[:8]
                sup.state["last_feedback"] = sup.truncate_feedback("; ".join(reasons))
            else:
                sup.state["status"] = "HEALTHY"
                sup.state["halted"] = False
            mode = sup._save_receipt()
            return {
                "dry_run": True,
                "supervisor_status": str(sup.state["status"]),
                "artifacts_verified": len(hashes),
                "tamper_reasons": reasons,
                "policy": sup.policy.to_dict(),
                "receipt_mode": mode,
                "device_requested": device,
                "seed": seed,
                "n_practice": n_practice,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }


def _latest_audit_certificate(bot: Any) -> AuditCertificate | None:
    """Return latest persisted AuditCertificate across induced and synthesized skills."""
    latest: AuditCertificate | None = None
    reg = getattr(bot, "skill_registry", None)
    if reg is None:
        return None
    candidates: list[Any] = []
    if hasattr(reg, "iter_induced"):
        candidates.extend(reg.iter_induced())
    if hasattr(reg, "iter_synthesized"):
        candidates.extend(reg.iter_synthesized())
    for mod in candidates:
        raw = getattr(mod, "audit_certificate", None)
        if isinstance(raw, Mapping):
            try:
                cert = AuditCertificate.from_dict(raw)
                if latest is None or cert.timestamp_utc >= latest.timestamp_utc:
                    latest = cert
            except Exception:
                continue
    return latest


def format_audit_status(bot: Any, receipt_path: str | Path | None = None) -> str:
    """Format concise read-only `!audit_status` readout for #helion-lab."""
    rp = Path(receipt_path) if receipt_path is not None else Path(
        getattr(bot, "supervisor_receipt_path", DEFAULT_SUPERVISOR_RECEIPT_PATH)
    )
    sup = NovusSupervisor(receipt_path=rp)
    st = sup.state
    cert = _latest_audit_certificate(bot)
    if cert is None:
        cert_part = "cert=none"
    else:
        mut_part = (
            f"{cert.mutants_killed}/{cert.mutants_total} ({cert.mutation_kill_rate:.2f})"
            if cert.mutants_total > 0
            else f"legacy({cert.mutation_kill_rate:.2f})"
        )
        hash_part = cert.dual_mode_replay_hash[:12] if cert.dual_mode_replay_hash else "legacy"
        cert_part = f"skill=`{cert.skill_id}` | mut_kill=`{mut_part}` | dual_O_hash=`{hash_part}`"
    return (
        f"Audit status: {cert_part} | "
        f"supervisor=`{st.get('status', 'HEALTHY')}` | "
        f"fails=`{int(st.get('consecutive_failures', 0))}/{sup.policy.max_consecutive_failures}` | "
        f"backoff=`{int(st.get('backoff_s', 0))}s` | "
        f"cycles=`{int(st.get('cycles_run', 0))}`"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Novus Phase 9 Hard Trust-Boundary Supervisor")
    parser.add_argument("--dry-run", action="store_true", help="Run isolated temp-copy supervisor & artifact verification")
    parser.add_argument("--logs-dir", default="logs")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-practice", type=int, default=8)
    args = parser.parse_args()

    if args.dry_run:
        rep = NovusSupervisor.run_dry_copy(
            args.logs_dir,
            device=args.device,
            seed=args.seed,
            n_practice=args.n_practice,
        )
        print(json.dumps(rep, indent=2))
        return

    raise SystemExit("Pass --dry-run for safe CLI execution; live supervision wraps NovusSleepCycle.")


if __name__ == "__main__":
    main()
