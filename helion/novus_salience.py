"""Phase 4 Pillar 2: Two-Phase Sleep Salience Aging & Surgical forget_episode() Hygiene.

Metadata-only salience ledger (0o600 JSON). ZERO blanket or oscillatory weight decay is ever
applied to SolisCore or TrainableNeuralKeyProjector weights:
  - Hard pin protection: core facts (Novus_trusted, Helion_GPU) and skill_* cards stay pinned
    and are never decayed or evicted.
  - Wake phase Hebbian boost: retrieving an unpinned episodic slot boosts salience (+0.35, cap 1.0).
  - Sleep phase dimensionless aging: unpinned slots decay once per discrete Sleep/Evolve cycle
    by gamma=0.95. Any unpinned slot dropping below evict_threshold=0.35 is surgically removed
    via exact oblique-nullspace forget_episode() (zero collateral drift on surviving slots).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable

from helion.io_utils import atomic_write_bytes

DEFAULT_SALIENCE_PATH = Path("logs/novus_salience.json")
_DEFAULT_PINNED_IDS = frozenset({"Novus_trusted", "Helion_GPU"})


def is_default_pinned(fact_id: str) -> bool:
    return fact_id.startswith("skill_") or fact_id in _DEFAULT_PINNED_IDS


@dataclass
class SalienceSlot:
    fact_id: str
    pinned: bool = False
    salience: float = 0.85
    hits: int = 0
    last_cycle: int = 0


class SalienceLedger:
    """Persistent 0o600 metadata ledger driving Sleep-phase salience aging & surgical eviction."""

    def __init__(
        self,
        path: str | Path | None = None,
        *,
        gamma: float = 0.95,
        evict_threshold: float = 0.35,
        wake_boost: float = 0.35,
        initial_salience: float = 0.85,
    ) -> None:
        self.path = Path(path) if path is not None else None
        self.gamma = float(gamma)
        self.evict_threshold = float(evict_threshold)
        self.wake_boost = float(wake_boost)
        self.initial_salience = float(initial_salience)
        self.cycle: int = 0
        self.slots: dict[str, SalienceSlot] = {}
        self.prune_history: list[dict[str, Any]] = []
        if self.path is not None and self.path.exists():
            self.load()

    def register_slot(
        self,
        fact_id: str,
        *,
        pinned: bool | None = None,
        salience: float | None = None,
        save_now: bool = True,
    ) -> SalienceSlot:
        eff_pin = is_default_pinned(fact_id) if pinned is None else bool(pinned)
        if fact_id in self.slots:
            slot = self.slots[fact_id]
            if pinned is not None:
                slot.pinned = eff_pin
            elif is_default_pinned(fact_id):
                slot.pinned = True
            if slot.pinned:
                slot.salience = 1.0
            elif salience is not None:
                slot.salience = float(min(1.0, max(0.0, salience)))
            slot.last_cycle = self.cycle
        else:
            init_sal = 1.0 if eff_pin else float(self.initial_salience if salience is None else salience)
            slot = SalienceSlot(
                fact_id=fact_id,
                pinned=eff_pin,
                salience=min(1.0, max(0.0, init_sal)),
                hits=0,
                last_cycle=self.cycle,
            )
            self.slots[fact_id] = slot
        if save_now:
            self.save()
        return slot

    def pin(self, fact_id: str) -> bool:
        if fact_id not in self.slots:
            return False
        self.slots[fact_id].pinned = True
        self.slots[fact_id].salience = 1.0
        self.save()
        return True

    def unpin(self, fact_id: str) -> bool:
        if fact_id not in self.slots:
            return False
        self.slots[fact_id].pinned = False
        self.save()
        return True

    def record_wake_hit(self, fact_id: str, *, save_now: bool = True) -> SalienceSlot | None:
        if fact_id not in self.slots:
            return None
        slot = self.slots[fact_id]
        slot.hits += 1
        slot.last_cycle = self.cycle
        if slot.pinned:
            slot.salience = 1.0
        else:
            slot.salience = round(min(1.0, slot.salience + self.wake_boost), 6)
        if save_now:
            self.save()
        return slot

    def remove_slot(self, fact_id: str, *, save_now: bool = True) -> None:
        if self.slots.pop(fact_id, None) is not None and save_now:
            self.save()

    def get_slot(self, fact_id: str) -> SalienceSlot | None:
        return self.slots.get(fact_id)

    def sleep_prune(
        self,
        forget_fn: Callable[[str], dict[str, Any]],
        active_fact_ids: Iterable[str] | None = None,
    ) -> dict[str, Any]:
        """Advance discrete Sleep cycle, decay unpinned slots by gamma, and surgically evict below threshold."""
        self.cycle += 1
        active_set = set(active_fact_ids) if active_fact_ids is not None else None
        decayed_count = 0
        to_evict: list[str] = []
        for fid, slot in list(self.slots.items()):
            if active_set is not None and fid not in active_set:
                self.slots.pop(fid, None)
                continue
            if slot.pinned or is_default_pinned(fid):
                slot.pinned = True
                slot.salience = 1.0
                continue
            slot.salience = round(slot.salience * self.gamma, 6)
            decayed_count += 1
            if slot.salience < self.evict_threshold:
                to_evict.append(fid)

        evicted_ids: list[str] = []
        max_keep_drift = 0.0
        for fid in to_evict:
            res = forget_fn(fid)
            if res.get("action") == "forgotten":
                evicted_ids.append(fid)
                drift = float(res.get("keep_drift_fp64_max", 0.0))
                max_keep_drift = max(max_keep_drift, drift)
                self.slots.pop(fid, None)

        summary: dict[str, Any] = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "cycle": self.cycle,
            "gamma": self.gamma,
            "evict_threshold": self.evict_threshold,
            "decayed_count": decayed_count,
            "evicted_ids": evicted_ids,
            "evicted_count": len(evicted_ids),
            "kept_count": len(self.slots),
            "max_keep_drift": max_keep_drift,
        }
        self.prune_history.append(summary)
        self.prune_history = self.prune_history[-64:]
        self.save()
        return summary

    def save(self) -> None:
        if self.path is None:
            return
        payload = {
            "cycle": self.cycle,
            "gamma": self.gamma,
            "evict_threshold": self.evict_threshold,
            "wake_boost": self.wake_boost,
            "initial_salience": self.initial_salience,
            "slots": {fid: asdict(s) for fid, s in sorted(self.slots.items())},
            "prune_history": self.prune_history[-64:],
        }
        raw = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
        atomic_write_bytes(self.path, raw, mode=0o600)

    def load(self) -> None:
        if self.path is None or not self.path.exists():
            return
        data = json.loads(self.path.read_text(encoding="utf-8"))
        self.cycle = int(data.get("cycle", 0))
        self.slots = {
            fid: SalienceSlot(
                fact_id=str(s["fact_id"]),
                pinned=bool(s.get("pinned", False)),
                salience=float(s.get("salience", self.initial_salience)),
                hits=int(s.get("hits", 0)),
                last_cycle=int(s.get("last_cycle", 0)),
            )
            for fid, s in data.get("slots", {}).items()
        }
        self.prune_history = list(data.get("prune_history", []))
