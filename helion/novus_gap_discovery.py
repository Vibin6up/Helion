"""Phase 7 Pillar 7A: Geometric Gap Discovery & Autonomous Curriculum Engine.

100% clean-room original Python/NumPy/PyTorch implementation.
Pure spinor-space clustering on the unit hypersphere S^{d-1} with ZERO regex, stemming,
or keyword routing crutches:
  - AbstainGapTracker logs sanitized verifiable miss/abstain events (SHA-256 task signature +
    normalized neural_rsi query vector + nearest Solis cosine distance — never raw private text)
    into a bounded 0o600 JSONL ring buffer (max_entries=256).
  - GeometricGapClusterer clusters unresolved miss vectors by cosine coherence (>= 0.70,
    min_cluster_size=2) and verifies each cluster centroid lies outside existing skill cones.
  - FrontierSkillCatalog exposes unmastered verifiable skill specs (including Phase 5 specs plus
    skill_rc_time_constant and skill_heat_capacity).
  - AutonomousCurriculumEngine matches outside-cone clusters to unmastered frontier specs purely
    by neural_rsi spinor cosine similarity and proposes AT MOST 1 skill per sleep cycle.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from helion.io_utils import atomic_write_bytes

DEFAULT_GAP_BUFFER_PATH = Path("logs/novus_gap_buffer.jsonl")


def _to_unit_list(vec: Any) -> list[float]:
    if hasattr(vec, "detach"):
        arr = vec.detach().to("cpu").numpy().astype(np.float64, copy=False).reshape(-1)
    else:
        arr = np.asarray(vec, dtype=np.float64).reshape(-1)
    n = float(np.linalg.norm(arr))
    if not math.isfinite(n) or n < 1e-12:
        raise ValueError("Gap vector must be finite and non-zero")
    arr = arr / n
    return [round(float(x), 6) for x in arr]


def sanitize_task_signature(query_text: str) -> str:
    """Return a 16-hex SHA-256 signature of normalized query text (never stores raw private text)."""
    norm = " ".join(str(query_text).lower().strip().split())
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class GapEvent:
    ts: str
    task_signature: str
    domain: str
    query_vector: list[float]
    nearest_slot_id: str
    nearest_slot_cos: float
    cosine_distance: float
    resolved: bool = False
    unit_signature: dict[str, Any] | None = None


@dataclass(frozen=True)
class GapCluster:
    cluster_id: int
    size: int
    coherence: float
    centroid: np.ndarray
    max_existing_skill_cos: float
    nearest_existing_skill: str
    outside_existing_cones: bool
    task_signatures: tuple[str, ...]


@dataclass(frozen=True)
class CurriculumProposal:
    spec_id: str
    module_id: str
    cluster_size: int
    coherence: float
    match_cosine: float
    max_existing_skill_cos: float
    task_signatures: tuple[str, ...]


class AbstainGapTracker:
    """Bounded 0o600 JSONL ring buffer tracking sanitized unresolved capability gaps."""

    def __init__(self, path: str | Path = DEFAULT_GAP_BUFFER_PATH, *, max_entries: int = 256) -> None:
        self.path = Path(path)
        self.max_entries = max(1, int(max_entries))

    def load_events(self, *, unresolved_only: bool = True) -> list[GapEvent]:
        if not self.path.exists():
            return []
        events: list[GapEvent] = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
                ev = GapEvent(
                    ts=str(d.get("ts", "")),
                    task_signature=str(d["task_signature"]),
                    domain=str(d.get("domain", "unknown")),
                    query_vector=[float(x) for x in d["query_vector"]],
                    nearest_slot_id=str(d.get("nearest_slot_id", "")),
                    nearest_slot_cos=float(d.get("nearest_slot_cos", 0.0)),
                    cosine_distance=float(d.get("cosine_distance", 1.0)),
                    resolved=bool(d.get("resolved", False)),
                    unit_signature=(
                        dict(d["unit_signature"])
                        if isinstance(d.get("unit_signature"), Mapping)
                        else None
                    ),
                )
            except (KeyError, ValueError, json.JSONDecodeError):
                continue
            if unresolved_only and ev.resolved:
                continue
            events.append(ev)
        return events

    def _write_events(self, events: Sequence[GapEvent]) -> None:
        trimmed = list(events)[-self.max_entries :]
        raw = "".join(json.dumps(asdict(e), sort_keys=True) + "\n" for e in trimmed).encode("utf-8")
        atomic_write_bytes(self.path, raw, mode=0o600)

    def record_gap(
        self,
        query_text: str,
        query_vector: Any,
        *,
        domain: str = "verifiable",
        nearest_slot_id: str = "",
        nearest_slot_cos: float = 0.0,
        unit_signature: Mapping[str, Any] | None = None,
    ) -> GapEvent:
        unit_vec = _to_unit_list(query_vector)
        cos_val = round(float(nearest_slot_cos), 6)
        sanitized_sig: dict[str, Any] | None = None
        if unit_signature is not None:
            sanitized_sig = {
                "input_units": [str(u) for u in unit_signature.get("input_units", ())],
                "output_unit": str(unit_signature.get("output_unit", "")),
            }
        else:
            try:
                from helion.novus_auto_induction import UnitSignatureExtractor

                extracted = UnitSignatureExtractor().extract_from_query(query_text)
                if extracted is not None:
                    sanitized_sig = {
                        "input_units": [str(u) for u in extracted["input_units"]],
                        "output_unit": str(extracted["output_unit"]),
                    }
            except Exception:
                sanitized_sig = None
        ev = GapEvent(
            ts=datetime.now(timezone.utc).isoformat(),
            task_signature=sanitize_task_signature(query_text),
            domain=str(domain),
            query_vector=unit_vec,
            nearest_slot_id=str(nearest_slot_id),
            nearest_slot_cos=cos_val,
            cosine_distance=round(max(0.0, 1.0 - cos_val), 6),
            resolved=False,
            unit_signature=sanitized_sig,
        )
        events = self.load_events(unresolved_only=False)
        events.append(ev)
        self._write_events(events)
        return ev

    def record(
        self,
        query_text: str,
        query_vector: Any,
        *,
        domain: str = "verifiable",
        nearest_slot_id: str = "",
        nearest_slot_cos: float = 0.0,
    ) -> GapEvent:
        """Alias for record_gap()."""
        return self.record_gap(
            query_text,
            query_vector,
            domain=domain,
            nearest_slot_id=nearest_slot_id,
            nearest_slot_cos=nearest_slot_cos,
        )

    def mark_resolved(self, task_signatures: Sequence[str]) -> int:
        sig_set = set(task_signatures)
        if not sig_set:
            return 0
        events = self.load_events(unresolved_only=False)
        changed = 0
        updated: list[GapEvent] = []
        for ev in events:
            if not ev.resolved and ev.task_signature in sig_set:
                updated.append(GapEvent(**{**asdict(ev), "resolved": True}))
                changed += 1
            else:
                updated.append(ev)
        if changed > 0:
            self._write_events(updated)
        return changed

    def count(self, *, unresolved_only: bool = True) -> int:
        return len(self.load_events(unresolved_only=unresolved_only))


class GeometricGapClusterer:
    """Pure unit-sphere cosine clusterer detecting coherent gaps outside existing skill cones."""

    def __init__(
        self,
        *,
        min_cluster_size: int = 2,
        coherence_threshold: float = 0.70,
        mastered_cone_threshold: float = 0.72,
    ) -> None:
        self.min_cluster_size = max(2, int(min_cluster_size))
        self.coherence_threshold = float(coherence_threshold)
        self.mastered_cone_threshold = float(mastered_cone_threshold)

    def cluster(
        self,
        events: Sequence[GapEvent],
        existing_skill_anchors: Mapping[str, Any] | None = None,
    ) -> list[GapCluster]:
        if len(events) < self.min_cluster_size:
            return []

        vecs: list[np.ndarray] = []
        sigs: list[str] = []
        for ev in events:
            arr = np.asarray(ev.query_vector, dtype=np.float64).reshape(-1)
            n = float(np.linalg.norm(arr))
            if not math.isfinite(n) or n < 1e-12:
                continue
            vecs.append(arr / n)
            sigs.append(ev.task_signature)

        if len(vecs) < self.min_cluster_size:
            return []

        # Greedy spherical clustering with centroid normalization
        groups: list[list[int]] = []
        centroids: list[np.ndarray] = []
        for i, v in enumerate(vecs):
            best_g = -1
            best_sim = -1.0
            for gi, cent in enumerate(centroids):
                sim = float(np.dot(v, cent))
                if sim > best_sim:
                    best_sim = sim
                    best_g = gi
            if best_g >= 0 and best_sim >= self.coherence_threshold:
                groups[best_g].append(i)
                mean_v = np.mean([vecs[k] for k in groups[best_g]], axis=0)
                mn = float(np.linalg.norm(mean_v))
                if mn > 1e-12:
                    centroids[best_g] = mean_v / mn
            else:
                groups.append([i])
                centroids.append(v.copy())

        anchor_items: list[tuple[str, np.ndarray]] = []
        if existing_skill_anchors:
            for fid, av in existing_skill_anchors.items():
                if hasattr(av, "detach"):
                    a = av.detach().to("cpu").numpy().astype(np.float64, copy=False).reshape(-1)
                else:
                    a = np.asarray(av, dtype=np.float64).reshape(-1)
                an = float(np.linalg.norm(a))
                if an > 1e-12 and a.shape == vecs[0].shape:
                    anchor_items.append((str(fid), a / an))

        clusters: list[GapCluster] = []
        for g_idx, idxs in enumerate(groups):
            if len(idxs) < self.min_cluster_size:
                continue
            cent = centroids[g_idx]
            coherence = float(np.mean([float(np.dot(vecs[k], cent)) for k in idxs]))
            if coherence < self.coherence_threshold:
                continue
            max_cos = -1.0
            nearest = ""
            for fid, au in anchor_items:
                c = float(np.dot(cent, au))
                if c > max_cos:
                    max_cos = c
                    nearest = fid
            max_cos_clean = 0.0 if not anchor_items else round(max_cos, 6)
            clusters.append(
                GapCluster(
                    cluster_id=len(clusters),
                    size=len(idxs),
                    coherence=round(coherence, 6),
                    centroid=cent,
                    max_existing_skill_cos=max_cos_clean,
                    nearest_existing_skill=nearest,
                    outside_existing_cones=(max_cos_clean < self.mastered_cone_threshold),
                    task_signatures=tuple(dict.fromkeys(sigs[k] for k in idxs)),
                )
            )
        # Prioritize largest and most coherent outside-cone clusters
        clusters.sort(key=lambda c: (c.outside_existing_cones, c.size, c.coherence), reverse=True)
        return clusters


class FrontierSkillCatalog:
    """Clean-room catalog of verifiable frontier skill specifications."""

    def __init__(self) -> None:
        from helion.novus_skill_synth import SYNTHESIS_SPECS

        self._specs = dict(SYNTHESIS_SPECS)

    def all_specs(self) -> dict[str, Any]:
        return dict(self._specs)

    def unmastered_specs(self, skill_registry: Any | None) -> list[Any]:
        out: list[Any] = []
        for sid in sorted(self._specs.keys()):
            if skill_registry is not None and skill_registry.lookup(sid) is not None:
                continue
            out.append(self._specs[sid])
        return out


class AutonomousCurriculumEngine:
    """Matches outside-cone spinor gap clusters to unmastered frontier specs (max 1/cycle)."""

    max_proposals_per_cycle: int = 1

    def __init__(
        self,
        catalog: FrontierSkillCatalog | None = None,
        clusterer: GeometricGapClusterer | None = None,
        *,
        match_threshold: float = 0.35,
    ) -> None:
        self.catalog = catalog or FrontierSkillCatalog()
        self.clusterer = clusterer or GeometricGapClusterer()
        self.match_threshold = float(match_threshold)

    @torch.no_grad()
    def _project_text(self, bot: Any, text: str) -> np.ndarray:
        q_base = bot._encode_base_key_tensor(text)
        proj = getattr(bot, "neural_projector", None)
        if proj is not None:
            dev = next(proj.parameters()).device
            vec = proj(q_base.to(device=dev, dtype=torch.float32).unsqueeze(0))[0]
            arr = vec.detach().to("cpu").numpy().astype(np.float64, copy=False).reshape(-1)
        else:
            arr = q_base.detach().to("cpu").numpy().astype(np.float64, copy=False).reshape(-1)
        n = float(np.linalg.norm(arr))
        return arr / max(n, 1e-12)

    @torch.no_grad()
    def _active_skill_anchors(self, bot: Any) -> dict[str, np.ndarray]:
        anchors: dict[str, np.ndarray] = {}
        proj = getattr(bot, "neural_projector", None)
        records = getattr(bot, "_records", {})
        base_keys = getattr(bot, "_base_keys", {})
        for fid, rec in records.items():
            if not fid.startswith("skill_"):
                continue
            bk = base_keys.get(fid)
            if bk is None:
                bk = bot._encode_base_key_tensor(rec.text).detach().clone()
                base_keys[fid] = bk
            if proj is not None:
                dev = next(proj.parameters()).device
                pv = proj(bk.to(device=dev, dtype=torch.float32).unsqueeze(0))[0]
                arr = pv.detach().to("cpu").numpy().astype(np.float64, copy=False).reshape(-1)
            else:
                arr = bk.detach().to("cpu").numpy().astype(np.float64, copy=False).reshape(-1)
            n = float(np.linalg.norm(arr))
            if n > 1e-12:
                anchors[fid] = arr / n
        return anchors

    def _spec_prototype_centroid(self, bot: Any, spec: Any) -> np.ndarray:
        samples = spec.sample_cases("train", n=2, seed=17, scale=1)
        vecs = [self._project_text(bot, spec.rule_card)]
        for ex in samples:
            vecs.append(self._project_text(bot, ex["question"]))
        mean_v = np.mean(vecs, axis=0)
        n = float(np.linalg.norm(mean_v))
        return mean_v / max(n, 1e-12)

    def propose_next_skill(
        self,
        bot: Any,
        tracker: AbstainGapTracker,
        *,
        existing_skill_anchors: Mapping[str, Any] | None = None,
    ) -> CurriculumProposal | None:
        """Return at most 1 unmastered frontier skill proposal from unresolved spinor gap clusters."""
        events = tracker.load_events(unresolved_only=True)
        if not events:
            return None
        anchors = (
            dict(existing_skill_anchors)
            if existing_skill_anchors is not None
            else self._active_skill_anchors(bot)
        )
        clusters = self.clusterer.cluster(events, existing_skill_anchors=anchors)
        outside = [c for c in clusters if c.outside_existing_cones]
        if not outside:
            return None

        unmastered = self.catalog.unmastered_specs(getattr(bot, "skill_registry", None))
        if not unmastered:
            return None

        spec_protos = [(sp, self._spec_prototype_centroid(bot, sp)) for sp in unmastered]
        best_prop: CurriculumProposal | None = None
        best_score = -1.0
        for cl in outside:
            for sp, proto in spec_protos:
                if proto.shape != cl.centroid.shape:
                    continue
                sim = float(np.dot(cl.centroid, proto))
                if sim >= self.match_threshold and sim > best_score:
                    best_score = sim
                    best_prop = CurriculumProposal(
                        spec_id=str(sp.spec_id),
                        module_id=str(sp.module_id),
                        cluster_size=cl.size,
                        coherence=cl.coherence,
                        match_cosine=round(sim, 6),
                        max_existing_skill_cos=cl.max_existing_skill_cos,
                        task_signatures=cl.task_signatures,
                    )
        return best_prop

    def summarize_gaps(self, bot: Any, tracker: AbstainGapTracker) -> dict[str, Any]:
        events = tracker.load_events(unresolved_only=True)
        anchors = self._active_skill_anchors(bot)
        clusters = self.clusterer.cluster(events, existing_skill_anchors=anchors)
        unmastered = [sp.spec_id for sp in self.catalog.unmastered_specs(getattr(bot, "skill_registry", None))]
        proposal = self.propose_next_skill(bot, tracker, existing_skill_anchors=anchors)
        outside = [c for c in clusters if c.outside_existing_cones]
        pending_induction = bool(outside and proposal is None)
        return {
            "unresolved_events": len(events),
            "cluster_count": len(clusters),
            "outside_cone_clusters": len(outside),
            "unmastered_specs": unmastered,
            "next_proposal": asdict(proposal) if proposal is not None else None,
            "pending_induction": pending_induction,
            "pending_clusters": [
                {"cluster_id": c.cluster_id, "size": c.size, "coherence": c.coherence, "max_existing_skill_cos": c.max_existing_skill_cos}
                for c in outside
            ]
            if pending_induction
            else [],
        }
