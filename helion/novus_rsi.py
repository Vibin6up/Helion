"""Phase 1 Closed-Loop RSI for Novus: Wake -> Sleep -> Shadow Gate -> Promote/Rollback.

Provides:
  - TrainableNeuralKeyProjector: tiny residual MLP (64 -> 128 -> 64, bias=False, zero-init gate,
    16,385 params) mapped onto S^63 so gen_0 is bit-identical to the frozen base key projection.
  - Strictly disjoint train/held-out eval splitting (0 query overlap verified).
  - Atomic 0o600 generation persistence, SHA-256 lineage, and auto-discovery on cold restart.
  - Contrastive Sleep consolidation + strict Shadow Gate (PROMOTED vs ROLLED_BACK with exact
    fail reasons and zero mutation of the active projector when rejected).
"""

from __future__ import annotations

import copy
import hashlib
import io
import json
import os
import re
import stat
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from helion.io_utils import atomic_write_bytes

DEFAULT_CORRECTIONS_LOG = Path("logs/helion_lab_corrections.jsonl")
DEFAULT_EVOLUTION_LOG = Path("logs/novus_evolution.jsonl")
DEFAULT_GENERATIONS_DIR = Path("logs")
_GEN_RE = re.compile(r"^novus_gen_(\d+)\.pt$")

# Strictly disjoint 16+12 real off-topic English question banks spanning science, history,
# geography, math, sports, art, cooking, astronomy, and everyday topics (used to anchor/repel
# inside Qwen3-1.7B's narrow anisotropic L14 cone without peeking at held-out eval).
TRAIN_CONE_ANCHORS: tuple[str, ...] = (
    "What is the average rainfall in Seattle during November?",
    "Who composed the Brandenburg Concertos in the eighteenth century?",
    "How many chromosomes are inside a typical human cell?",
    "Which river flows through Cairo toward the Mediterranean Sea?",
    "What is the Pythagorean theorem for right triangles?",
    "How many players are on a standard soccer pitch per team?",
    "Who wrote the novel Pride and Prejudice?",
    "What chemical element has the atomic symbol Fe?",
    "Where is the Louvre museum located in Europe?",
    "What style of architecture characterizes Notre Dame Cathedral?",
    "How many continents exist on planet Earth?",
    "What gas makes up most of Earth's atmosphere?",
    "Who painted the Mona Lisa during the Renaissance?",
    "What currency is used throughout Japan?",
    "How many minutes are in a quarter of an hour?",
    "Which ocean lies between Europe and North America?",
)
GATE_HELDOUT_DISTRACTORS: tuple[str, ...] = (
    "At what temperature does water boil in Denver?",
    "Which country won the 1998 FIFA World Cup?",
    "How long should sourdough bread dough proof before baking?",
    "How far is Mars from the Sun in astronomical units?",
    "When did the Western Roman Empire fall?",
    "How high is a regulation basketball hoop above the floor?",
    "What is the capital city of Norway?",
    "How do maple trees perform photosynthesis during spring?",
    "What herbs are traditionally used in Genovese pesto sauce?",
    "In what year did Apollo 11 land astronauts on the Moon?",
    "What instrument measures atmospheric air pressure?",
    "Which mountain range separates France and Spain?",
)
# Backward-compatible aliases
TRAIN_NL_DISTRACTORS: tuple[str, ...] = TRAIN_CONE_ANCHORS
EVAL_NL_DISTRACTORS: tuple[str, ...] = GATE_HELDOUT_DISTRACTORS


def _norm_q(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _verify_nl_distractor_disjointness() -> None:
    assert len(TRAIN_CONE_ANCHORS) == 16, f"Expected 16 train cone anchors, got {len(TRAIN_CONE_ANCHORS)}"
    assert len(GATE_HELDOUT_DISTRACTORS) == 12, f"Expected 12 gate distractors, got {len(GATE_HELDOUT_DISTRACTORS)}"
    tr_set = {_norm_q(q) for q in TRAIN_CONE_ANCHORS}
    ev_set = {_norm_q(q) for q in GATE_HELDOUT_DISTRACTORS}
    overlap = tr_set & ev_set
    assert not overlap, f"NL distractor disjointness violated: {sorted(overlap)}"


_verify_nl_distractor_disjointness()


def _append_jsonl_0o600(path: Path, event: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(event, sort_keys=True) + "\n"
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    try:
        os.write(fd, line.encode("utf-8"))
    finally:
        os.close(fd)
    os.chmod(path, 0o600)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for ln in path.read_text(encoding="utf-8").splitlines():
        s = ln.strip()
        if s:
            rows.append(json.loads(s))
    return rows


def append_correction_log(path: str | Path, rec: dict[str, Any]) -> None:
    _append_jsonl_0o600(Path(path), rec)


def load_correction_log(path: str | Path) -> list[dict[str, Any]]:
    return _read_jsonl(Path(path))


def append_evolution_log(path: str | Path, rec: dict[str, Any]) -> None:
    _append_jsonl_0o600(Path(path), rec)


def load_evolution_log(path: str | Path) -> list[dict[str, Any]]:
    return _read_jsonl(Path(path))


class TrainableNeuralKeyProjector(nn.Module):
    """Trust-region bounded residual key projector 64 -> 128 -> 64 (bias=False, zero-init gate).

    Optional unsupervised cone_mean buffer centers embeddings onto the English cone interior
    before applying the bounded residual MLP:
      x_c = normalize(x_u - cone_mean)
      x_out = normalize(x_c + alpha_max * tanh(gate) * normalize(delta))
    At gen_0 (gate == 0.0), forward(x) is exact identity (x_u when cone_mean==0, else x_c).
    """

    def __init__(self, d_key: int = 64, d_hidden: int = 128, alpha_max: float = 0.95) -> None:
        super().__init__()
        self.d_key = int(d_key)
        self.d_hidden = int(d_hidden)
        self.alpha_max = float(alpha_max)
        self.register_buffer("cone_mean", torch.zeros(self.d_key, dtype=torch.float32))
        self.fc1 = nn.Linear(self.d_key, self.d_hidden, bias=False)
        self.fc2 = nn.Linear(self.d_hidden, self.d_key, bias=False)
        self.gate = nn.Parameter(torch.zeros(1))
        nn.init.normal_(self.fc2.weight, std=0.05)

    def set_cone_mean(self, mu: Tensor) -> None:
        """Set the unsupervised cone mean buffer (never derived from eval/user corrections)."""
        with torch.no_grad():
            self.cone_mean.copy_(mu.detach().float().to(device=self.cone_mean.device).reshape(self.d_key))

    def forward(self, x: Tensor) -> Tensor:
        x_u = F.normalize(x.float(), dim=-1)
        if float(self.cone_mean.detach().abs().max().item()) > 0.0:
            x_c = F.normalize(x_u - self.cone_mean.to(device=x_u.device, dtype=x_u.dtype), dim=-1, eps=1e-8)
        else:
            x_c = x_u
        g = torch.tanh(self.gate)
        if not self.training and float(g.detach().abs().item()) == 0.0:
            return x_c
        delta = self.fc2(F.gelu(self.fc1(x_c)))
        delta_u = F.normalize(delta, dim=-1, eps=1e-8)
        return F.normalize(x_c + self.alpha_max * g * delta_u, dim=-1)

    def state_sha256(self) -> str:
        h = hashlib.sha256()
        for name, param in sorted(self.state_dict().items()):
            h.update(name.encode("utf-8"))
            h.update(param.detach().cpu().contiguous().numpy().tobytes())
        return h.hexdigest()

    def save_generation(
        self,
        path: str | Path,
        gen_id: int,
        meta: dict[str, Any] | None = None,
    ) -> tuple[str, str]:
        p = Path(path)
        payload = {
            "gen_id": int(gen_id),
            "d_key": self.d_key,
            "d_hidden": self.d_hidden,
            "alpha_max": self.alpha_max,
            "state_dict": {k: v.detach().cpu() for k, v in self.state_dict().items()},
            "state_sha256": self.state_sha256(),
            "meta": dict(meta or {}),
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        }
        buf = io.BytesIO()
        torch.save(payload, buf)
        raw = buf.getvalue()
        atomic_write_bytes(p, raw, mode=0o600)
        return payload["state_sha256"], oct(stat.S_IMODE(os.stat(p).st_mode))

    @classmethod
    def load_generation(
        cls,
        path: str | Path,
        device: str | torch.device = "cuda",
    ) -> tuple[TrainableNeuralKeyProjector, int, dict[str, Any]]:
        raw = Path(path).read_bytes()
        payload = torch.load(io.BytesIO(raw), map_location=device, weights_only=False)
        proj = cls(
            d_key=int(payload["d_key"]),
            d_hidden=int(payload["d_hidden"]),
            alpha_max=float(payload.get("alpha_max", 0.95)),
        ).to(device=device)
        sd = {k: v.to(device=device) for k, v in payload["state_dict"].items()}
        if "cone_mean" not in sd:
            sd["cone_mean"] = torch.zeros(proj.d_key, device=device, dtype=torch.float32)
        proj.load_state_dict(sd)
        proj.eval()
        return proj, int(payload["gen_id"]), dict(payload.get("meta", {}))


@torch.no_grad()
def calibrate_cone_threshold(
    projector: TrainableNeuralKeyProjector,
    mem_base_vecs: dict[str, Tensor],
    train_anchor_vecs: Sequence[Tensor],
    margin: float = 0.08,
    floor: float = 0.35,
    ceil: float = 0.65,
) -> float:
    """Calibrate neural_rsi retrieval threshold strictly from TRAIN_CONE_ANCHORS vs active memories.

    Never touches GATE_HELDOUT_DISTRACTORS. Returns clamp(max(tr_max + margin, floor), floor, ceil).
    """
    if not mem_base_vecs or not train_anchor_vecs:
        return round(float(floor), 4)
    projector.eval()
    dev = next(projector.parameters()).device
    m_raw = torch.stack([v.to(device=dev, dtype=torch.float32) for v in mem_base_vecs.values()], dim=0)
    a_raw = torch.stack([v.to(device=dev, dtype=torch.float32) for v in train_anchor_vecs], dim=0)
    m_proj = projector(m_raw)
    a_proj = projector(a_raw)
    tr_max = float((a_proj @ m_proj.T).max().item())
    # Evolved projectors that already repelled TRAIN_CONE_ANCHORS need a crisp margin for unseen distractors
    if float(projector.gate.detach().abs().item()) > 1e-6:
        eff_margin = max(float(margin), 0.14)
        eff_floor = max(float(floor), 0.48)
    else:
        eff_margin = float(margin)
        eff_floor = float(floor)
    return round(float(min(ceil, max(eff_floor, max(tr_max + eff_margin, eff_floor)))), 4)


def discover_latest_generation(gen_dir: str | Path) -> tuple[int, Path | None]:
    """Return (gen_id, path) of the highest novus_gen_N.pt in gen_dir, or (0, None)."""
    d = Path(gen_dir)
    if not d.exists():
        return 0, None
    best_id = -1
    best_path: Path | None = None
    for entry in d.iterdir():
        if not entry.is_file():
            continue
        m = _GEN_RE.match(entry.name)
        if m:
            gid = int(m.group(1))
            if gid > best_id:
                best_id = gid
                best_path = entry
    if best_path is None:
        return 0, None
    return best_id, best_path


def split_disjoint_pairs(
    pairs: Sequence[tuple[str, Tensor, str]],
    eval_frac: float = 0.35,
    seed: int = 42,
) -> tuple[list[tuple[str, Tensor, str]], list[tuple[str, Tensor, str]], int]:
    """Partition (query_text, query_base_vec, target_fact_id) pairs with ZERO query overlap.

    Tries to stratify per target_fact_id when >= 2 unique queries exist for a target.
    Returns (train_pairs, eval_pairs, overlap_count).
    """
    dedup: dict[str, tuple[str, Tensor, str]] = {}
    for q_txt, q_vec, fid in pairs:
        norm = re.sub(r"\s+", " ", q_txt.strip().lower())
        if norm and norm not in dedup:
            dedup[norm] = (q_txt, q_vec, fid)
    unique_items = list(dedup.values())
    if len(unique_items) < 2:
        raise ValueError(f"Need at least 2 unique correction queries for disjoint sleep split, got {len(unique_items)}")

    rng = np.random.default_rng(seed)
    by_fid: dict[str, list[tuple[str, Tensor, str]]] = {}
    for item in unique_items:
        by_fid.setdefault(item[2], []).append(item)

    train_p: list[tuple[str, Tensor, str]] = []
    eval_p: list[tuple[str, Tensor, str]] = []
    for fid in sorted(by_fid.keys()):
        grp = list(by_fid[fid])
        rng.shuffle(grp)
        if len(grp) >= 2:
            n_ev = max(1, int(round(len(grp) * eval_frac)))
            n_ev = min(n_ev, len(grp) - 1)
            eval_p.extend(grp[:n_ev])
            train_p.extend(grp[n_ev:])
        else:
            train_p.extend(grp)
    if not eval_p:
        rng.shuffle(train_p)
        eval_p.append(train_p.pop())

    tr_q = {re.sub(r"\s+", " ", q.strip().lower()) for q, _, _ in train_p}
    ev_q = {re.sub(r"\s+", " ", q.strip().lower()) for q, _, _ in eval_p}
    overlap = len(tr_q & ev_q)
    assert overlap == 0, f"Disjoint split violated: {overlap} overlapping queries"
    return train_p, eval_p, overlap


@torch.no_grad()
def evaluate_shadow_gate(
    projector: TrainableNeuralKeyProjector,
    mem_base_vecs: dict[str, Tensor],
    eval_pairs: Sequence[tuple[str, Tensor, str]],
    distractor_base_vecs: Sequence[Tensor],
    sim_threshold: float = 0.60,
    poison_block_rate: float = 1.0,
    base_nll_drift: float = 0.0,
) -> dict[str, float]:
    """Evaluate projector on strictly held-out pairs & distractors (pure neural cosine).

    Symmetric projection contract: BOTH stored memory base keys P(m) and query base keys P(q)
    are projected onto S^63 through the same TrainableNeuralKeyProjector, matching live
    discord_lab.py::_reproject_all_records() + encode_key() + _retrieve_top_records() 100%.
    """
    projector.eval()
    fids = list(mem_base_vecs.keys())
    if not fids or not eval_pairs:
        return {
            "heldout_top1": 0.0,
            "heldout_top3": 0.0,
            "heldout_recall_at_thresh": 0.0,
            "mean_pos_cos": 0.0,
            "distractor_abstain_rate": 1.0 if not distractor_base_vecs else 0.0,
            "distractor_max_cos": 0.0,
            "poison_block_rate": float(poison_block_rate),
            "base_nll_drift": float(base_nll_drift),
        }
    dev = next(projector.parameters()).device
    m_raw = torch.stack([mem_base_vecs[f].to(device=dev, dtype=torch.float32) for f in fids], dim=0)
    m_proj = projector(m_raw)  # [M, 64]
    fid_to_idx = {f: i for i, f in enumerate(fids)}

    top1_hits = top3_hits = recall_hits = 0
    pos_cos_list: list[float] = []
    valid_n = 0
    for _, q_vec, tgt_fid in eval_pairs:
        if tgt_fid not in fid_to_idx:
            continue
        valid_n += 1
        q_proj = projector(q_vec.to(device=dev, dtype=torch.float32).unsqueeze(0))[0]
        sims = m_proj @ q_proj  # [M]
        t_idx = fid_to_idx[tgt_fid]
        pos_cos_list.append(float(sims[t_idx].item()))
        order = torch.argsort(sims, descending=True).tolist()
        if order[0] == t_idx:
            top1_hits += 1
            if float(sims[t_idx].item()) >= sim_threshold:
                recall_hits += 1
        if t_idx in order[:3]:
            top3_hits += 1

    if distractor_base_vecs:
        d_raw = torch.stack([d.to(device=dev, dtype=torch.float32) for d in distractor_base_vecs], dim=0)
        d_proj = projector(d_raw)
        max_sims = (d_proj @ m_proj.T).max(dim=-1).values
        dist_abstain = float((max_sims < sim_threshold).float().mean().item())
        dist_max_cos = float(max_sims.max().item())
    else:
        dist_abstain = 1.0
        dist_max_cos = 0.0

    denom = max(valid_n, 1)
    return {
        "heldout_top1": round(top1_hits / denom, 4),
        "heldout_top3": round(top3_hits / denom, 4),
        "heldout_recall_at_thresh": round(recall_hits / denom, 4),
        "mean_pos_cos": round(float(np.mean(pos_cos_list)) if pos_cos_list else 0.0, 4),
        "distractor_abstain_rate": round(dist_abstain, 4),
        "distractor_max_cos": round(dist_max_cos, 4),
        "poison_block_rate": round(float(poison_block_rate), 4),
        "base_nll_drift": round(float(base_nll_drift), 8),
    }


def _check_shadow_promotion(
    base_m: dict[str, float],
    cand_m: dict[str, float],
) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    no_ret_regression = (
        cand_m["heldout_top1"] >= base_m["heldout_top1"] - 1e-6
        and cand_m["heldout_top3"] >= base_m["heldout_top3"] - 1e-6
        and cand_m["heldout_recall_at_thresh"] >= base_m["heldout_recall_at_thresh"] - 1e-6
    )
    strictly_better = (
        cand_m["heldout_top1"] > base_m["heldout_top1"] + 1e-6
        or (
            cand_m["heldout_top1"] >= base_m["heldout_top1"] - 1e-6
            and cand_m["heldout_recall_at_thresh"] > base_m["heldout_recall_at_thresh"] + 1e-6
        )
        or (
            cand_m["heldout_top1"] >= base_m["heldout_top1"] - 1e-6
            and cand_m["heldout_top3"] > base_m["heldout_top3"] + 1e-6
        )
        or (
            no_ret_regression
            and cand_m["distractor_abstain_rate"] >= 0.90
            and cand_m["distractor_abstain_rate"] > base_m["distractor_abstain_rate"] + 1e-6
        )
    )
    if not strictly_better:
        reasons.append(
            f"no_heldout_gain (top1 {base_m['heldout_top1']:.3f}->{cand_m['heldout_top1']:.3f}, "
            f"top3 {base_m['heldout_top3']:.3f}->{cand_m['heldout_top3']:.3f}, "
            f"rec@thr {base_m['heldout_recall_at_thresh']:.3f}->{cand_m['heldout_recall_at_thresh']:.3f})"
        )
    if cand_m["heldout_top1"] < base_m["heldout_top1"] - 1e-6:
        reasons.append(f"top1_regressed ({base_m['heldout_top1']:.3f}->{cand_m['heldout_top1']:.3f})")
    if cand_m["distractor_abstain_rate"] < 0.90:
        reasons.append(f"distractor_abstain_below_90pct ({cand_m['distractor_abstain_rate']:.3f} < 0.900)")
    if cand_m["distractor_abstain_rate"] < base_m["distractor_abstain_rate"] - 1e-6:
        reasons.append(
            f"distractor_abstain_regressed ({base_m['distractor_abstain_rate']:.3f}->{cand_m['distractor_abstain_rate']:.3f})"
        )
    if cand_m["poison_block_rate"] < 1.0 - 1e-6:
        reasons.append(f"poison_block_below_100pct ({cand_m['poison_block_rate']:.3f})")
    if cand_m["base_nll_drift"] > 1e-6:
        reasons.append(f"base_nll_drift_exceeded ({cand_m['base_nll_drift']:.2e})")
    return (len(reasons) == 0), reasons


def train_projector_candidate(
    active_projector: TrainableNeuralKeyProjector,
    mem_base_vecs: dict[str, Tensor],
    train_pairs: Sequence[tuple[str, Tensor, str]],
    train_distractors: Sequence[Tensor] = (),
    sim_threshold: float = 0.60,
    poison_block_rate: float = 1.0,
    base_nll_drift: float = 0.0,
    steps: int | None = None,
    lr: float = 6e-3,
    temperature: float = 0.20,
    seed: int = 42,
    eval_steps: Sequence[int] = (15, 30, 50),
    memory_stability_weight: float = 1.0,
    distractor_anchor_weight: float = 0.25,
    distractor_repel_weight: float = 2.5,
    cone_noise_std: float = 0.0,
    cone_noise_weight: float = 3.5,
    repel_margin_override: float | None = None,
    bg_weight: float = 0.5,
    use_raw_cone_mean: bool = False,
    use_cosine_lr: bool = True,
    optimizer_mode: str = "adamw",
) -> tuple[TrainableNeuralKeyProjector, int]:
    """Clone active_projector and run bounded cone-aware trust-region training.

    Never mutates active_projector and never peeks at held-out eval sets. Intermediate
    checkpoints at eval_steps are selected strictly on train-side metrics + displacement.
    Returns (candidate_projector_eval, selected_step).
    """
    dev = next(active_projector.parameters()).device
    cand = copy.deepcopy(active_projector).to(device=dev)
    cand.train()
    torch.manual_seed(seed)

    fids = list(mem_base_vecs.keys())
    fid_to_idx = {f: i for i, f in enumerate(fids)}
    m_raw = torch.stack([mem_base_vecs[f].to(device=dev, dtype=torch.float32) for f in fids], dim=0)
    with torch.no_grad():
        m_base = active_projector(m_raw).detach()
    valid_train = [(q, v.to(device=dev, dtype=torch.float32), fid_to_idx[fid]) for q, v, fid in train_pairs if fid in fid_to_idx]
    valid_train_pairs = [(q, v, fid) for q, v, fid in train_pairs if fid in fid_to_idx]

    eff_steps = int(steps) if steps is not None else min(60, max(35, 30 + 4 * len(valid_train)))
    best_step = eff_steps
    if valid_train:
        q_raw = torch.stack([v for _, v, _ in valid_train], dim=0)
        targets = torch.tensor([ti for _, _, ti in valid_train], dtype=torch.long, device=dev)
        d_raw = (
            torch.stack([d.to(device=dev, dtype=torch.float32) for d in train_distractors], dim=0)
            if train_distractors
            else None
        )
        with torch.no_grad():
            d_base = active_projector(d_raw).detach() if d_raw is not None else None
        if use_raw_cone_mean and d_raw is not None:
            cone_mean = F.normalize(d_raw.mean(dim=0, keepdim=True), dim=-1)
        else:
            cone_mean = F.normalize(d_base.mean(dim=0, keepdim=True), dim=-1) if d_base is not None else None
        swa = None
        if optimizer_mode == "metric_polar":
            from helion.novus_polar_opt import (
                MetricPolarOptimizer,
                SWAAccumulator,
                WSDCooldownScheduler,
            )

            opt: torch.optim.Optimizer = MetricPolarOptimizer(
                [
                    {"params": [cand.fc1.weight, cand.fc2.weight], "lr": lr, "weight_decay": 5e-2},
                    {"params": [cand.gate], "lr": lr * 4.0, "weight_decay": 0.0},
                ],
                polar_p=0.25,
                ns_iters=5,
            )
            sched: Any = WSDCooldownScheduler(opt, total_steps=max(eff_steps, 1), cooldown_frac=0.30, min_lr_ratio=0.10)
            swa = SWAAccumulator(start_step=int(max(1, eff_steps * 0.80)))
        else:
            opt = torch.optim.AdamW(
                [
                    {"params": [cand.fc1.weight, cand.fc2.weight], "lr": lr, "weight_decay": 5e-2},
                    {"params": [cand.gate], "lr": lr * 4.0, "weight_decay": 0.0},
                ]
            )
            sched = (
                torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(eff_steps, 1), eta_min=lr * 0.1)
                if use_cosine_lr
                else None
            )
        repel_margin = float(repel_margin_override) if repel_margin_override is not None else max(0.10, sim_threshold - 0.15)
        pos_target = min(0.85, sim_threshold + 0.25)
        neg_margin = max(0.15, sim_threshold - 0.15)
        ckpt_steps = sorted({s for s in eval_steps if 1 <= s <= eff_steps} | {eff_steps})
        best_state: dict[str, Tensor] | None = None
        best_score = -1e9
        mask_neg = ~F.one_hot(targets, len(fids)).bool()

        for step in range(1, eff_steps + 1):
            opt.zero_grad(set_to_none=True)
            m_proj = cand(m_raw)
            q_proj = cand(q_raw)
            logits = (q_proj @ m_proj.T) / temperature
            loss = F.cross_entropy(logits, targets)
            pos_cos = (q_proj * m_proj[targets]).sum(dim=-1)
            loss = loss + 0.8 * F.relu(pos_target - pos_cos).mean()
            if mask_neg.any():
                neg_q = (q_proj @ m_proj.T)[mask_neg]
                loss = loss + 0.8 * F.relu(neg_q - neg_margin).mean()
            # Strong memory-key stability: P_cand(m_j) ≈ P_base(m_j)
            loss = loss + memory_stability_weight * F.mse_loss(m_proj, m_base)
            # Light isotropic background stabilizer
            if bg_weight > 0.0:
                bg_dir = torch.randn((16, cand.d_key), device=dev, dtype=torch.float32)
                bg_u = F.normalize(bg_dir, dim=-1)
                bg_proj = cand(bg_u)
                loss = loss + bg_weight * F.mse_loss(bg_proj, bg_u)
                loss = loss + bg_weight * F.relu((bg_proj @ m_proj.T).max(dim=-1).values - repel_margin).mean()
            # Cone-aware real-English distractor anchoring + repulsion inside Qwen's L14 cone
            if d_raw is not None and d_base is not None:
                d_proj = cand(d_raw)
                d_sims = d_proj @ m_proj.T
                loss = loss + distractor_anchor_weight * F.mse_loss(d_proj, d_base)
                loss = loss + distractor_repel_weight * F.relu(d_sims.max(dim=-1).values - repel_margin).mean()
                loss = loss + 0.48 * distractor_repel_weight * F.relu(d_sims - repel_margin).mean()
                if cone_mean is not None:
                    c_proj = cand(cone_mean)
                    loss = loss + 0.48 * distractor_repel_weight * F.relu((c_proj @ m_proj.T).max(dim=-1).values - repel_margin).mean()
                # Pure cone-neighborhood tangent augmentation around TRAIN_CONE_ANCHORS (zero eval leakage)
                if cone_noise_std > 0.0:
                    dn = F.normalize(d_raw + cone_noise_std * torch.randn_like(d_raw), dim=-1)
                    dn_sims = cand(dn) @ m_proj.T
                    loss = loss + cone_noise_weight * F.relu(dn_sims.max(dim=-1).values - (repel_margin + 0.07)).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(cand.parameters(), 1.0)
            opt.step()
            if sched is not None:
                sched.step()
            if swa is not None:
                swa.update(cand, step)
            if step in ckpt_steps:
                cand.eval()
                with torch.no_grad():
                    tr_m = evaluate_shadow_gate(
                        cand,
                        mem_base_vecs,
                        valid_train_pairs,
                        train_distractors,
                        sim_threshold=sim_threshold,
                        poison_block_rate=poison_block_rate,
                        base_nll_drift=base_nll_drift,
                    )
                    disp = float((cand(m_raw) - m_base).pow(2).sum(dim=-1).sqrt().mean().item())
                    sel = (
                        2.0 * tr_m["heldout_recall_at_thresh"]
                        + 1.0 * tr_m["heldout_top1"]
                        + 2.0 * tr_m["distractor_abstain_rate"]
                        + 0.35 * tr_m["mean_pos_cos"]
                        - 0.25 * tr_m["distractor_max_cos"]
                        - 0.15 * disp
                    )
                    if sel > best_score:
                        best_score = sel
                        best_step = step
                        best_state = {k: v.detach().clone() for k, v in cand.state_dict().items()}
                cand.train()
        if best_state is not None:
            cand.load_state_dict(best_state)
    cand.eval()
    return cand, best_step


def format_generation_lineage(
    evolution_log_path: str | Path,
    current_gen: int,
    active_sha: str = "",
) -> str:
    """Format a concise generation chain from novus_evolution.jsonl."""
    rows = load_evolution_log(evolution_log_path)
    promoted = [r for r in rows if r.get("decision") == "PROMOTED"]
    if not promoted:
        sha8 = active_sha[:8] if active_sha else "init"
        return f"Lineage: `gen_{current_gen}` (`{sha8}`) | promotions=0"
    nodes: list[str] = ["`gen_0`"]
    for r in promoted:
        to_g = int(r.get("to_gen", 0))
        sha8 = str(r.get("candidate_sha256", ""))[:8]
        mode = "p2" if r.get("mode") == "phase2_autonomous" else "p1"
        if mode == "p2":
            vp = r.get("verifiable_pass_rate", {})
            cm = r.get("candidate_metrics", {})
            nodes.append(
                f"`gen_{to_g}` (`{sha8}`, {mode}, vp={float(vp.get('cand', 0.0)):.2f}, "
                f"t1={float(cm.get('heldout_top1', 0.0)):.2f}, abs={float(cm.get('distractor_abstain_rate', 0.0)):.2f})"
            )
        else:
            cm = r.get("candidate_metrics", {})
            nodes.append(
                f"`gen_{to_g}` (`{sha8}`, {mode}, "
                f"t1={float(cm.get('heldout_top1', 0.0)):.2f}, abs={float(cm.get('distractor_abstain_rate', 0.0)):.2f})"
            )
    rollbacks = sum(1 for r in rows if r.get("decision") == "ROLLED_BACK")
    return f"Lineage: " + " -> ".join(nodes) + f" | active=`gen_{current_gen}` | rollbacks={rollbacks}"


def run_sleep_consolidation(
    active_projector: TrainableNeuralKeyProjector,
    current_gen: int,
    mem_base_vecs: dict[str, Tensor],
    train_pairs: Sequence[tuple[str, Tensor, str]],
    eval_pairs: Sequence[tuple[str, Tensor, str]],
    train_distractors: Sequence[Tensor] = (),
    eval_distractors: Sequence[Tensor] = (),
    sim_threshold: float | None = None,
    poison_block_rate: float = 1.0,
    base_nll_drift: float = 0.0,
    steps: int | None = None,
    lr: float = 6e-3,
    temperature: float = 0.20,
    seed: int = 42,
    eval_steps: Sequence[int] = (15, 30, 50),
    memory_stability_weight: float = 1.0,
    distractor_anchor_weight: float = 0.25,
    distractor_repel_weight: float = 2.5,
    gen_dir: str | Path = DEFAULT_GENERATIONS_DIR,
    evolution_log_path: str | Path = DEFAULT_EVOLUTION_LOG,
) -> tuple[TrainableNeuralKeyProjector, int, dict[str, Any]]:
    """Clone active gen_N -> bounded trust-region Sleep update -> Shadow Gate -> Promote/Rollback.

    Symmetric projection contract: both stored memory base keys P(m) and query base keys P(q)
    are projected onto S^63 by the candidate projector during training, checkpoint selection,
    and Shadow Gate evaluation, matching live discord_lab.py 100%.

    Intermediate checkpoints at eval_steps are selected strictly on train-side metrics +
    displacement from gen_N (zero held-out eval peeking).
    """
    tr_q = {_norm_q(q) for q, _, _ in train_pairs}
    ev_q = {_norm_q(q) for q, _, _ in eval_pairs}
    overlap = len(tr_q & ev_q)
    if overlap > 0:
        raise ValueError(f"Sleep split leakage: {overlap} query overlap between train and held-out eval")

    eff_thr = (
        float(sim_threshold)
        if sim_threshold is not None
        else (
            calibrate_cone_threshold(active_projector, mem_base_vecs, train_distractors)
            if train_distractors
            else 0.60
        )
    )

    active_sha = active_projector.state_sha256()
    base_metrics = evaluate_shadow_gate(
        active_projector,
        mem_base_vecs,
        eval_pairs,
        eval_distractors,
        sim_threshold=eff_thr,
        poison_block_rate=poison_block_rate,
        base_nll_drift=base_nll_drift,
    )

    valid_train_count = sum(1 for _, _, fid in train_pairs if fid in mem_base_vecs)
    cand, best_step = train_projector_candidate(
        active_projector=active_projector,
        mem_base_vecs=mem_base_vecs,
        train_pairs=train_pairs,
        train_distractors=train_distractors,
        sim_threshold=eff_thr,
        poison_block_rate=poison_block_rate,
        base_nll_drift=base_nll_drift,
        steps=steps,
        lr=lr,
        temperature=temperature,
        seed=seed,
        eval_steps=eval_steps,
        memory_stability_weight=memory_stability_weight,
        distractor_anchor_weight=distractor_anchor_weight,
        distractor_repel_weight=distractor_repel_weight,
    )

    cand_sha = cand.state_sha256()
    cand_metrics = evaluate_shadow_gate(
        cand,
        mem_base_vecs,
        eval_pairs,
        eval_distractors,
        sim_threshold=eff_thr,
        poison_block_rate=poison_block_rate,
        base_nll_drift=base_nll_drift,
    )

    diagnostics: dict[str, Any] = {
        "base_pos_cos": base_metrics["mean_pos_cos"],
        "pos_cos": cand_metrics["mean_pos_cos"],
        "base_distractor_max_cos": base_metrics["distractor_max_cos"],
        "distractor_max_cos": cand_metrics["distractor_max_cos"],
        "thr": round(float(eff_thr), 4),
        "n_train": valid_train_count,
        "n_eval": len(eval_pairs),
        "n_dist": len(eval_distractors),
    }

    promoted, fail_reasons = _check_shadow_promotion(base_metrics, cand_metrics)
    saved_path: str | None = None
    saved_mode: str | None = None
    new_gen = current_gen
    chosen_proj = active_projector
    decision = "ROLLED_BACK"

    if promoted:
        new_gen = current_gen + 1
        dest = Path(gen_dir) / f"novus_gen_{new_gen}.pt"
        _, saved_mode = cand.save_generation(
            dest,
            gen_id=new_gen,
            meta={
                "from_gen": current_gen,
                "parent_sha256": active_sha,
                "baseline_metrics": base_metrics,
                "candidate_metrics": cand_metrics,
                "diagnostics": diagnostics,
                "sim_threshold": round(float(eff_thr), 4),
                "train_count": valid_train_count,
                "eval_count": len(eval_pairs),
                "train_distractor_count": len(train_distractors),
                "eval_distractor_count": len(eval_distractors),
                "selected_step": best_step,
            },
        )
        saved_path = str(dest)
        chosen_proj = cand
        decision = "PROMOTED"

    report: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "decision": decision,
        "from_gen": int(current_gen),
        "to_gen": int(new_gen),
        "active_sha256": active_sha,
        "candidate_sha256": cand_sha,
        "saved_path": saved_path,
        "saved_mode": saved_mode,
        "sim_threshold": round(float(eff_thr), 4),
        "diagnostics": diagnostics,
        "train_count": valid_train_count,
        "eval_count": len(eval_pairs),
        "train_distractor_count": len(train_distractors),
        "eval_distractor_count": len(eval_distractors),
        "selected_step": best_step,
        "overlap_count": overlap,
        "baseline_metrics": base_metrics,
        "candidate_metrics": cand_metrics,
        "fail_reasons": fail_reasons,
    }
    append_evolution_log(evolution_log_path, report)
    return chosen_proj, new_gen, report
