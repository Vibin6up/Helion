# Helion — Fused SMEM-Resident Looped Spinor Core & Solis Mitotic Growth Spec

**Date:** December 25, 2026  
**Repository:** [https://github.com/Vibin6up/Helion](https://github.com/Vibin6up/Helion)  
**Companion Memory Engine:** `Vibin6up/Solis` (`v1.0.1`, read-only dependency for `AutoMitosis` / delta-rule / oblique nullspace math)  
**Target Hardware:** NVIDIA RTX 3090 (`SM_86`, Ampere GA102: `82` SMs, `128 KiB` L1/SMEM per SM, `256 KiB` register file per SM, `6 MiB` L2, `936 GB/s` GDDR6X)  
**Target Session:** Fable / Claude Code (CUDA/Triton kernel + benchmarks) & Astra (math/falsification audit)  
**Core Thesis:** **Helion** is a tiny (`32–64 KiB`) **Zero-RMSNorm complex `(ω, γ)` looped spinor core** pinned inside L1/Shared Memory that achieves dramatic wall-clock and joule speedups by running `K` reasoning iterations purely in registers without touching L2 or HBM. To **grow through experience over time** without breaking L1 residency, experience accumulates horizontally in an **L2-resident Solis `AutoMitosis` bank** (`<= 4–6 MiB`), paging only the active `8–16 KiB` specialist channel into SMEM once per episode/query.  
**Safety Boundaries:** Do **not** disturb live `Seppia`/`Strata`/`Hermes` services, GPU power caps (`275 W`), system drivers, or immutable `Vibin6up/Solis` anchors.

---

## 1. Hardware Memory Hierarchy & Exact SMEM Budget (`SM_86`)

Standard eager-PyTorch models—even tiny ones—are bottlenecked by kernel launch overhead and HBM round-trips between layers. **Helion** is designed directly around Ampere `SM_86` cache boundaries:

| Hardware Tier | Capacity (`SM_86`) | Resident Component | Traffic Policy |
| :--- | :--- | :--- | :--- |
| **Registers** | `256 KiB` / SM (`65,536` 32-bit regs) | Active complex `(ω, γ)` spinor state `s^{(k)}`, velocity `v_k`, fast context spinor `\|m_t>` (`Rank2CayleyContextSpinor`) | Updated every inner step `k = 1..K`; `0` external memory traffic |
| **L1 / SMEM** | `128 KiB` / SM (target `<= 64 KiB` SMEM) | **Helion Invariant Looped Core** (`32–48 KiB`, `fp16`/`int8`) + **1 Active Mitotic Channel** (`8–16 KiB`) | Loaded **once** at kernel/episode entry via `cp.async`; **zero L2/DRAM reads during `k = 1..K`** |
| **L2 Cache** | `6 MiB` total | **Solis `AutoMitosis` Experience Bank** (`1 → 256+` orthogonal `16 KiB` delta-rule channels = up to `4 MiB`) | Swapped only on coarse context shifts (outside the `K`-step inner loop) |
| **GDDR6X / Disk** | `24 GiB` / NVMe | Cold episodic ledger, atomic `0o600` checkpoints, rollback snapshots, sleep replay prototypes | Touched only on persistence, sleep consolidation, or cold recall |

### Anti-"Shanty Town ML" Kernel Rules
1. **Zero eager layer-by-layer launches:** The entire `K`-step spinor loop (`K = 8..16`) must run inside **one persistent fused CUDA C++/inline-PTX (or Triton) kernel**.
2. **Zero `RMSNorm` / `LayerNorm` inside the inner loop:** Eliminate cross-lane reductions and `rsqrt` stalls by using exact manifold-preserving updates (`S²` Cayley/Möbius or `H³` Poincaré).
3. **Hardware-verified residency:** Profile with Nsight Compute (`ncu --metrics lts__t_bytes.sum,dram__bytes.sum`) and verify that **DRAM bytes per inner-loop step `k` are ~0** and L2 traffic stays flat across `K = 4, 8, 12, 16`.

---

## 2. Exact Complex `(ω, γ)` Looped Spinor Dynamics (`Zero-RMSNorm`)

Implement and compare two manifold-exact inner loops inside the same `32–48 KiB` SMEM budget:

### Variant A — `S²` Cayley-LLG / Möbius Spinor Core (`mobius_ptx` + Solis `SU(2)/S²`)
* **State:** `N_s` unit spinors `s_i ∈ S²` (`‖s_i‖₂ = 1`), or equivalently projective `SU(2)` spinors `ψ_i ∈ ℂ²`.
* **Effective Field (Step `k`):** Combine shared looped coupling `W_core` (in SMEM), active Mitotic channel bias `b_mitosis` (in SMEM), input drive `u_i`, and learned complex precession/damping parameters `(ω_i, γ, α_i)`:
  `h_i^{(k)} = W_core(s^{(k)}) + b_mitosis(s^{(k)}, |m_t>) + u_i + ω_i`
* **Exact Norm-Preserving Cayley Step (Zero `sqrt`, Zero `RMSNorm`):**
  Let `δ_i = (Δt / 2) * (γ * h_i^{(k)} + α_i * (s_i^{(k)} × h_i^{(k)}))`. Update:
  `s_i^{(k+1)} = ((1 - ‖δ_i‖²) s_i^{(k)} + 2 (δ_i · s_i^{(k)}) δ_i + 2 (δ_i × s_i^{(k)})) / (1 + ‖δ_i‖²)`
  Because `‖s_i^{(k+1)}‖₂ == ‖s_i^{(k)}‖₂ == 1` algebraically (already Lean-proved in `Vibin6up/Solis`), the state never explodes or collapses across arbitrary loop depth `K`, with no normalization barrier.
* **Alternative Projective Möbius Form (`ℂ`):** Represent pairs as complex numbers `z_i ∈ ℂ` updated by `SU(2)` fractional linear transforms `z ↦ (a z + b) / (-b̄ z + ā)` (`|a|² + |b|² = 1`), using `fma.rn.f16x2` / `fp32` accumulators.

### Variant B — `H³` Poincaré Ball Spinor Core (`poincare_h3`)
* **State:** `x_i ∈ B³` (`‖x_i‖₂ < 1`, curvature `-c < 0`), suited for hierarchical/compositional relational structure.
* **Update:** Gyrovector Möbius addition `x_i^{(k+1)} = R(ω_i) (x_i^{(k)} ⊕_c Δ_i^{(k)})`, where `⊕_c` strictly maps `B³ × B³ → B³` (intrinsic norm bound `< 1`, zero `RMSNorm`).

### Register-Level Adaptive Halting
* At the end of step `k`, compute squared spinor velocity `v_k = Σ_i ‖s_i^{(k)} - s_i^{(k-1)}‖²` in registers using a single warp-shuffle reduction (`__shfl_xor_sync`).
* Halt early when `v_k < ε` (easy inputs exit at `k = 3–4`; hard inputs run to `K_max = 12–16` with zero extra HBM cost).
* **Novelty Signal for Free:** A high terminal residual `v_K` (failure to contract onto a known attractor) serves directly as the **intrinsic surprise/novelty gate `g_t`** for online learning.

---

## 3. Growing Through Experience Without Blowing Out L1 (`Solis AutoMitosis` Bank)

Rather than widening Helion's `48 KiB` core (which destroys L1 residency), **experience grows horizontally into orthogonal `16 KiB` Solis `AutoMitosis` channels** sitting in L2 (`<= 6 MiB`):

1. **Coarse Routing (Once per Query/Episode, Outside the Loop):**
   * Update fast context spinor `|m_t>` via Solis's `Rank2CayleyContextSpinor` (`18 µs/turn`, `O(D)`).
   * Score `|m_t>` against channel centroids `{μ_j}` (`j = 1..C`). Select top-1 (or top-2) channel `j*` and stage its `16 KiB` delta-rule block `M_{j*}` into SMEM once.
2. **Online `O(1)` Experience Write (Zero Backprop):**
   * When novelty gate `g_t` fires (high `v_K` or teacher correction), apply **delta-rule error-correcting write** (never naive additive decay, which collapsed to `14.6%` recall in Solis Phase 7):
     `M_{j*} ← M_{j*} + g_t (v_t - M_{j*} k_t) k_t^T`
   * **Mitosis Trigger:** When channel `j*`'s interference residual or effective rank exceeds its capacity threshold, spawn a fresh `16 KiB` orthogonal channel `C + 1` in L2 (Solis `AutoMitosis`, proven `100.0%` top-1 / `100.00%` anchor retention at `N = 256`).
   * **Exact Forgetting / Correction:** Use Solis's oblique nullspace projection (`dF k_keep == 0`) so retroactive corrections erase target errors without leaking into sibling memories.
3. **Millisecond Sleep Consolidation:**
   * Periodically distill stabilized prototypes from the `AutoMitosis` bank back into Helion's **`48 KiB` `(ω, γ)` core** (via short-horizon BPTT, equilibrium propagation, or forward-mode/evolutionary steps) with atomic rollback checkpoints (`0.0` rollback diff). Updating `24K` parameters takes milliseconds on an RTX 3090.

---

## 4. The `F1`–`F3` Falsification Suite

Every run must log **3+ seeds**, exact **wall-clock seconds**, **NVML GPU joules**, **Nsight Compute (`ncu`) L2/DRAM bytes**, and **peak VRAM** (`null` for unmeasured fields—never fabricate numbers).

| Test | What It Tests | Equal-Budget Controls | Pass / Kill Criterion |
| :--- | :--- | :--- | :--- |
| **F1 — Fused Kernel & Geometry Shootout** | Persistent-SMEM `32 KiB` & `64 KiB` **Zero-RMSNorm `(ω, γ)` Möbius (`S²`) & Poincaré (`H³`)** | Equally fused persistent-SMEM **Real-Vector Looped Residual + RMSNorm** at identical `32 KiB` / `64 KiB` byte budgets | Complex `(ω, γ)` must beat fused real-vector on **equal wall-clock** AND **equal bytes** (`evals/sec` & task score), with `~0` inner-loop DRAM bytes in `ncu`. If real-vector wins or ties, kill the spinor claim. |
| **F2 — Mitotic Growth Without Wall-Time Collapse** | Scale `AutoMitosis` bank `1 → 64 → 256` channels (`48 KiB` L1 → `4 MiB` L2) on sequential relational/causal tasks (`A → B → C → A`, restarts, false correction + rectification) | Flat key-value memory (`R3`) and standard replay (`R5`) at equal state bytes | Inner-loop `evals/sec` must stay within `<= 10%` of the 1-channel speed; anchor retention `>= 99%`; **perturbation anisotropy** ([`arXiv:2612.10343`](https://arxiv.org/abs/2612.10343)) must show `Δ_tangent / Δ_ortho >= 5×` (logging transverse relaxation `τ_⊥` separately; never rely on pre-training linear decodability). |
| **F3 — Tiny-Core vs. Large-Model Equal-Wall-Clock** | `64 KiB` fused **Helion** + L2 `AutoMitosis` bank | `10M–50M` dense Transformer / RNN baseline | Under the **exact same wall-clock budget and GPU joule budget** on RTX 3090, **Helion** must beat the dense baseline on closed-loop search/rollout quality or continual unseen-rule adaptation. |

---

## 5. Experiment Harness & External Grounding

* **Perturbation Anisotropy Metric ([arXiv:2612.10343](https://arxiv.org/abs/2612.10343)):** Darlan et al. (Dec 2026) showed linear cue decodability holds even *before training*, while robust memory tracks `5×–12×` tangential-vs-orthogonal perturbation anisotropy (`9.9°` vs `1.9°`) regardless of transverse relaxation speed (`10×` slower in gated nets). Wire `measure_perturbation_anisotropy()` into `F2` so harmless orthogonal spinor precession is never misclassified as forgetting.
* **Detachable-DAG Workflow ([RecurSearch](https://saito-karuha.github.io/blog/recursearch/)):** Record every kernel and architecture variant as an immutable node in `experiments/dag.jsonl` (`node_id`, `parent_ids`, `git_commit`, `ncu_profile_path`, `nvml_ledger_path`, `5-line failure/insight note`). Spawn fresh worker sessions with only the ancestor closure of `1–3` parent nodes so debugging logs never rot context.
* **Outer-Loop Tuning ([GEPA](https://github.com/gepa-ai/gepa)):** Use GEPA (`optimize_anything`) strictly in the **outer loop** (`100–500` evals) to tune novelty-gate thresholds (`g_t`), mitosis split thresholds, and sleep-consolidation schedules—never as a substitute for inner-loop plasticity.

---

## 6. Day-1 Execution Order (`Vibin6up/Helion` on RTX 3090)

1. **Repo & Profiler Check:** Clone/initialize [https://github.com/Vibin6up/Helion](https://github.com/Vibin6up/Helion); verify `nvidia-smi`, `nvcc`/Triton version, `ncu` availability, and idle `SM_86` power baseline; save `hardware.json`.
2. **Build `F1` Minimal Kernel Pair First:** Implement the `32 KiB` and `64 KiB` persistent-SMEM fused kernels for **(a) Complex `(ω, γ)` Cayley-Möbius (`Zero-RMSNorm`)** and **(b) Real-Vector Looped Residual + RMSNorm** on one fast benchmark (e.g., procedural relational-causality world or `6×6`/`8×8` Othello/Hex board evaluation).
3. **Verify L1 Residency Before Tuning Accuracy:** Run `ncu` to confirm `~0` DRAM bytes per inner step `k` and measure raw `evals/sec` and `joules/eval`. Fix any register spilling or bank conflicts first.
4. **Attach Solis `AutoMitosis` Bank (`F2`):** Wire `1 → 64 → 256` L2-resident `16 KiB` channels + `|m_t>` coarse routing, run `A → B → C → A` + restart + `arXiv:2612.10343` anisotropy probe.
5. **Run `F3` Equal-Wall-Clock Showdown & Publish to DAG:** Pit the surviving **Helion** configuration against a `10M–50M` dense baseline at matched wall time and joules; publish all wins and negative results to `experiments/dag.jsonl`.
