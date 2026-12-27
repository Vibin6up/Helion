# Helion

**Fused SMEM-Resident Looped Spinor Core & Solis Mitotic Growth** (targeting NVIDIA RTX 3090 / `SM_86`).

Helion pins a tiny (`32 KiB` or `64 KiB`) Zero-RMSNorm looped spinor core in L1/Shared Memory so `K` reasoning iterations execute purely in registers without L2 or GDDR6X round-trips during the inner loop. Companion horizontal growth uses an L2-resident **Solis `AutoMitosis` bank** (`1 → 256 × 16 KiB = 4.0 MiB`), paging only the active `16 KiB` channel into SMEM once per episode/query (`48 KiB` total SMEM).

## Kernels (Zero-Spill on `SM_86` Across Revisions)

| Revision / Milestone | Compiled Kernels | Breakdown | Compiler & Flags |
| :--- | :--- | :--- | :--- |
| **`m3-ncu-verified` (`2afac12`)** | **`9/9` zero-spill** | `6` `helion_f1_persistent_kernel` (`s2`/`h3`/`real` × `32k`/`64k`) + `3` `helion_f2_mitotic_kernel` | `nvcc` (`SM_86`), `-O3 -arch=sm_86 --use_fast_math` |
| **`n014` (`036208b`)** | **`11/11` zero-spill** | `+2` `dyt` `helion_f1_persistent_kernel` (`32k`/`64k`) | `nvcc` (`SM_86`), `-O3 -arch=sm_86 --use_fast_math` |
| **`n030` (`534f5be`) – `HEAD`** | **`12/12` zero-spill** | `+1` `helion_f1_w8a16_s2_kernel` (`N_S=64`, `80` regs, `0 B` local/spill) | `nvcc V13.5.79` (`CUDA 13.5`), `-O3 -arch=sm_86 --use_fast_math -Xptxas=-v --allow-unsupported-compiler -std=c++17 -Xcompiler -fPIC` (`helion/cuda_ext.py`) |

- **`helion_f1_persistent_kernel` (`32k`: 4 warps × 2 CTAs/SM; `64k`: 8 warps × 1 CTA/SM):**
  - `s2` (Cayley-LLG, Zero-RMSNorm), `h3` (Poincaré Ball, Zero-RMSNorm), `real` (Looped Residual + SiLU + `RMSNorm` control), `dyt` (Radial DyT, Gate 1 trial).
  - Exact byte budgets (`32,768 B` and `65,536 B`), `cp.async.cg.shared.global` load, register-level `__shfl_xor_sync` adaptive halting.
  - `ptxas`: **12/12 kernels** at `HEAD` (`8` `f1` + `3` `f2_mitotic` + `1` `f1_w8a16`), `0` spill stores, `0` spill loads, `0` stack bytes (`32k`: `47–48` regs, `64k`: `64` regs, `64k_w8a16`: `80` regs). Regression anchor tag: `m3-ncu-verified` (`2afac12`).
- **`helion_f2_mitotic_kernel` (`48k_mitotic`: `32 KiB` core + `16 KiB` active L2 channel, 4 warps × 2 CTAs/SM):**
  - Single-pass `cp.async` staging of core + active channel into `49,152 B` SMEM; `48` regs, `0` spills.

*Residency scope note (E1):* These kernels stage packed weights in shared memory and keep inner-loop state on chip. Aggregate DRAM bytes near the modelled floor (`1.0028×–1.0048×` in `n013_m3_ncu_verified`) are strong macro-level evidence, but do not by themselves prove the absence of every internal L2 access or that all instructions are strictly register-only.

See [RESULTS.md](RESULTS.md) for the full `F1`–`F3`, Milestone 3, and Gate 1 tables, and [TRAINING_LOG.md](TRAINING_LOG.md) for chronological lab notes and negative results.

## Falsification Results (`F1`–`F3`, 3 Seeds Each on RTX 3090)

| Suite | Metric / Comparison | Result | Status |
| :--- | :--- | :--- | :--- |
| **`F1-v2` Speed & Energy** (`64k`, `K=16`) | `s2` / `h3` vs fused `real` control (equal `65,536 B`) | `s2`: `4.23M/s` (**`1.31×`**, `-22.3%` µJ/ev); `h3`: `3.87M/s` (**`1.20×`**, `-18.4%` µJ/ev); `real`: `3.22M/s` | **PASS** |
| **`F1-v2` Task Quality** (`64k`, `K=8`, `2k` steps) | Graph reachability (acc) / `6×6` Othello (MSE) / `S_5` (acc) | Graph: **`h3` `94.54%`** > `real` `94.20%`; Othello: **`h3` `0.0358`** (`-8.0%` vs `real` `0.0389`, `32k h3` `0.0321`); `S_5`: `real` `66.79%` > `s2` `65.86%` > `h3` `64.76%` | **MIXED** (`h3` wins 2/3 + speed/joules) |
| **`F2-2A` L2 Scaling** (`1 → 64 → 256 × 16 KiB`) | Inner-loop throughput vs `C=1` (`<= 10%` target) | `C=1`: `19.06M/s`; `C=64`: `19.05M/s` (`+0.03%`); `C=256` (`4 MiB`): **`18.97M/s` (`+0.44%`)** | **PASS** |
| **`F2-2B` Continual Worlds** (`256` domains) | Routing / Recall / Cold `0o600` restart / Rectification vs `R3` & `R5` | **`100.00%`** top-1 / **`100.00%`** recall / **`100.00%`** post-restart; oblique rectify `fp64` drift **`5.55e-16`**; `R3` additive `19.51%`; `R5` replay `dom0` `6.25%`; sleep rollback diff **`0.0`** (`683 ms`) | **PASS** |
| **`F2-2C` Perturbation Anisotropy** ([`arXiv:2612.10343`](https://arxiv.org/abs/2612.10343)) | `Δ_tangent / Δ_ortho` post-training (`>= 5×` target) | `h3`: **`1.23× → 2.50×`**; `s2`: `1.21× → 1.16×`; `real`: `1.26× → 0.98×` (`τ_⊥` non-decaying) | **PARTIAL** (`h3` strongest, below `5×`) |
| **`F3-A` Equal-Wall-Clock & Joule** (`64 KiB h3` vs `18.97M` `fp16` Transformer) | Throughput / Energy / `6×6` Othello H2H (`60` games) / vs Negamax-2 (`30` games) | **`157.9×` faster** (`B=2048`), **`215.0×` energy efficiency** (`33.0` vs `7,952.7` µJ/ev seed 42); H2H **`47W / 1D / 12L` (`79.2%`)**; vs NM-2: Helion **`14/30`**, Dense `8/30` | **PASS** |
| **`F3-B` Unseen-Rule Adaptation** (`50 ms` wall-clock) | New-rule acc / Original anchor retention *(erratum: noisy associative adaptation microbenchmark, 16 orthogonal directions, known channel)* | Helion `AutoMitosis` (**`0.70 ms`**): **`97.9%`** / **`100.0%`**; Dense-19M (`10` steps): `38.5%` / `52.1% → 27.1%` | **PASS** *(microbenchmark)* |

*Static MSE note (`F3-A`):* `Dense-19M` (`36.2 MiB`) achieved `0.0302` MSE vs `Helion-64k(h3)` (`64 KiB`, `579×` smaller) `0.0335` MSE (with Helion edging sign accuracy `88.6–89.4%` vs `87.7–88.7%`).

## Reproducing

```bash
export CUDA_HOME=/usr/local/cuda
export PATH=/usr/local/cuda/bin:$PATH

# Unit, parity, manifold, nullspace, atomic 0o600, anisotropy, and P0/P1 audit tests (38/38 at 24c941f + P0/P1 tests)
PYTHONPATH=. python3 -m unittest discover -s tests -v

# F1-v2 residency & NVML joule benchmark (writes to fresh repro path)
PYTHONPATH=. python3 benchmarks/f1_residency_bench.py \
  --out results/repro/residency_bench_v2.json \
  --dag-node n_repro_f1_v2_residency --parent n001_f1_residency

# F1-v2 converged 3-seed shootout (writes to fresh repro path)
PYTHONPATH=. python3 benchmarks/f1_tasks.py \
  --steps 2000 --lr 4e-3 \
  --out results/repro/f1_shootout_v2.json \
  --dag-node n_repro_f1_v2_shootout --parent n002_f1_shootout

# F2 Solis AutoMitosis scaling, continual worlds, and perturbation anisotropy
PYTHONPATH=. python3 benchmarks/f2_mitosis_bench.py

# F3 equal-wall-clock & equal-joule showdown vs ~19M Dense Transformer
PYTHONPATH=. python3 benchmarks/f3_showdown.py

# Milestone 3 & Gate 1 research trials
PYTHONPATH=. python3 benchmarks/m3_ncu_audit.py
PYTHONPATH=. python3 benchmarks/m3_anisotropy_gepa.py
PYTHONPATH=. python3 benchmarks/m3_s5_and_othello8.py
PYTHONPATH=. python3 benchmarks/g1_core_trials.py
PYTHONPATH=. python3 benchmarks/g1_solis_trials.py
PYTHONPATH=. python3 benchmarks/g1_safety_trials.py
PYTHONPATH=. python3 benchmarks/g1_single_stream_bench.py
PYTHONPATH=. python3 benchmarks/g2_slow_english.py \
  --corpus-file data/tinystories_10m_train.txt \
  --val-file data/tinystories_valid.txt \
  --epochs 3 --seeds 42,43,44 --models s2,rg_lru
PYTHONPATH=. python3 benchmarks/g3_discord_lab_sim.py
PYTHONPATH=. python3 benchmarks/s3_lorentz_check.py
```

### Hardware Profiler Lock-In (`ncu` — Verified)

`M3.3` hardware counters for `helion_f1_persistent_kernel` (`s2`, `64k`, `K=16`, `B=16,384`) are captured and archived in [results/m3/ncu_m3_s2_64k_K16.csv](results/m3/ncu_m3_s2_64k_K16.csv) and [results/m3/ncu_m3_verified.json](results/m3/ncu_m3_verified.json) (DAG node `n013_m3_ncu_verified`):

- **SMEM Bank Conflicts:** `0` load / `0` store
- **MIO Throttle Stall:** `6.73%–6.74%` (`<< 25%`)
- **L2 Sector Hit Rate:** `82.26%–82.75%`
- **DRAM Bytes:** `5,454,848–5,465,472 B` vs `5,439,488 B` theoretical I/O floor (**`1.0028×–1.0048×`**, `0.06–0.10` excess B/inner-step)

To reproduce on systems with `RmProfilingAdminOnly: 1`:

```bash
sudo env PYTHONPATH=".:$HOME/.local/lib/python3.14/site-packages" \
  /usr/local/cuda/bin/ncu \
  --metrics lts__t_bytes.sum,dram__bytes.sum,l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum,l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum,smsp__warp_issue_stalled_mio_throttle_per_warp_active.pct,lts__t_sector_hit_rate.pct \
  --csv python3 benchmarks/f1_ncu_target.py --variant s2 --tier 64k --K 16 --batch 16384 > ncu_m3.csv
PYTHONPATH=. python3 -m helion.ncu_ingest ncu_m3.csv --node-id n_ncu_verified
```

Optional Gate 1 follow-up traces (`RadialDyT` SFU/XU stall check & single-stream `B=1`):

```bash
sudo env PYTHONPATH=".:$HOME/.local/lib/python3.14/site-packages" \
  /usr/local/cuda/bin/ncu \
  --metrics lts__t_bytes.sum,dram__bytes.sum,l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum,l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum,smsp__warp_issue_stalled_mio_throttle_per_warp_active.pct,smsp__warp_issue_stalled_math_pipe_throttle_per_warp_active.pct,lts__t_sector_hit_rate.pct \
  --csv python3 benchmarks/f1_ncu_target.py --variant dyt --tier 64k --K 16 --batch 16384 > ncu_dyt.csv
sudo env PYTHONPATH=".:$HOME/.local/lib/python3.14/site-packages" \
  /usr/local/cuda/bin/ncu \
  --metrics lts__t_bytes.sum,dram__bytes.sum,l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum,l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum,smsp__warp_issue_stalled_mio_throttle_per_warp_active.pct,lts__t_sector_hit_rate.pct \
  --csv python3 benchmarks/f1_ncu_target.py --variant s2 --tier 64k --K 16 --batch 1 > ncu_b1.csv
PYTHONPATH=. python3 scripts/ingest_g1_ncu_traces.py --dyt-csv ncu_dyt.csv --b1-csv ncu_b1.csv
```

## Dated Scope Errata (2026-12-25 — Astra Independent Review of `24c941f`)

Archived review: [2026-12-25_astra_review_24c941f.md](docs/reviews/2026-12-25_astra_review_24c941f.md) · [2026-12-25_astra_remediation_24c941f.md](docs/reviews/2026-12-25_astra_remediation_24c941f.md) · [helion_check_24c941f.py](docs/reviews/helion_check_24c941f.py) · [helion_check_24c941f.out](docs/reviews/helion_check_24c941f.out). Full per-row table in [RESULTS.md#dated-scope-errata-2026-12-25--independent-review-of-24c941f](RESULTS.md#dated-scope-errata-2026-12-25--independent-review-of-24c941f).

- **`P4` (`n034`, `p4_rsi_closed_loop.json`):** The original generator (`_build_transfer_grammar_sets`) repeats `10` distinct sentence pairs across `100` train and `50` test rows (`50/50` exact overlap). The reported `20% → 90%` measures **repeat-item improvement**, not unseen transfer; `P4.3` final retention fits a separate linear-head capacity probe. Retained intact with this scope; unseen transfer is evaluated separately in `n037_b`.
- **`n036` Tier 3 (`path_b_tier3_collapse_control.json`):** On frozen `Qwen3-1.7B`, the counterfactually trained adapter (`540,673` params, `bias=False`) followed the supplied memory vector on an index-supplied 16-association set (`48/48` matched, `48/48` swapped-target first-token matches across 3 seeds; `46/48` matched & `44/48` cyclic pairings estimated seen in training). Real text-to-key retrieval and unseen bindings are evaluated separately in `n037_a1`. Legacy `n035` (`542,977` params, `bias=True`) lacks the anti-collapse gate field.
- **`P3.1b` (`p3_multich_1000ep.json`):** Tests **known-address multi-channel storage** (stored channel supplied at read time; `b_v` operator-norm check is a separate 32-key probe). Blind-router recall is evaluated separately in `n037_c`.
- **`P1.3` MQAR & `F3-B`:** Orthogonal-subspace / noisy associative microbenchmarks (not general natural-language long-context or latent rule transfer).
- **`discord_lab.py`:** Verified as a **label-level** dual-backend dry-run harness (routing, trust tiers, abstention, `0o600` snapshot, and oblique-nullspace deletion). It constructs `LatentHippocampusAdapter` at init but does not yet put the adapter on the live generation path.
- **Historical receipts preserved:** All prior JSON/CSV receipts under `results/` (`n035`, `n036`, `p4_rsi_closed_loop.json`, etc.) remain untouched; replacement evaluations use new run IDs (`n037+`) and fresh paths under `results/n037/`.

## Conceptual Acknowledgments & Clean-Room References

Phases 6, 7, and 8 introduce **100% clean-room original Python/NumPy/PyTorch implementations** (zero external source code, CUDA kernels, or weights copied). We gratefully acknowledge the following public works for conceptual/mathematical inspiration:

- **Adaptive Conformal Inference** (Gibbs & Candès, 2021, *Adaptive Conformal Inference Under Distribution Shift*, NeurIPS 2021): Conceptual foundation for Phase 8's sparse spot-audited online threshold calibrator (`helion/novus_aci_calibration.py`).
- **[jet-complexity/ai-complexity-notes](https://github.com/jet-complexity/ai-complexity-notes)** (`CC-BY-4.0`, JetBrains Research `HOW_WE_WORK.md`): Conceptual inspiration for Phase 7's fresh-context independent adversarial auditor (`helion/novus_adversarial_audit.py`), SHA-256 content-hash integrity locking (`AuditCertificate`), and rolling loop-breaker workflow patterns (`EvolutionLoopBreaker`).
- **[evaccorp/MarsMV4](https://github.com/evaccorp/MarsMV4):** Conceptual inspiration for metric-polar ($p=1/4$) preconditioning with RMS norm grafting, WSD ($1 - \sqrt{q}$) cooldown scheduling, 12-FLOP zero-SFU dyadic $S^2$ unitarity, symmetric `INT8`/`Q1.15` spinor quantization, Kadanoff Micro → Macro domain spinor V-Cycle routing, and unified single-tree search coherence.
- **[mbzuai-oryx/LoopedWSP](https://github.com/mbzuai-oryx/LoopedWSP)** ([arXiv:2612.41432](https://arxiv.org/abs/2612.41432), MIT): Looped weight-space discrete skill compilation and per-loop state snapping.
- **[SachekDenis/SpinorMind](https://github.com/SachekDenis/SpinorMind)** (MIT): Critically Damped GENERIC Lyapunov stopping energy for test-time relaxation halting.

### Phase 7 Summary (Autonomous Gap Discovery, Adversarial Audit & Wake/Sleep RSI)

- **7A (`helion/novus_gap_discovery.py`):** Bounded `0o600` `AbstainGapTracker` (`max_entries=256`, sanitized SHA-256 task signatures), pure spinor `GeometricGapClusterer` (`min_cluster_size=2`, coherence `>= 0.70`, zero regex/keyword crutches), `FrontierSkillCatalog` (incl. `skill_rc_time_constant`, `skill_heat_capacity`), and `AutonomousCurriculumEngine` (hard cap `<= 1` proposal/cycle).
- **7B (`helion/novus_adversarial_audit.py`):** Isolated subprocess `IndependentSkillAuditor` (`python3 -I`, `RLIMIT_AS=512 MiB`, `RLIMIT_CPU=3s`) with boundary/singular-value fuzzing, prime-seeded `5×–10×` OOD anti-memorization checks, SHA-256 `AuditCertificate` lock, Solis cone-collision gate, and `EvolutionLoopBreaker`.
- **7C (`helion/novus_sleep_cycle.py` & `discord_lab.py`):** Single lock-guarded `NovusSleepCycle` pipeline (`!sleep`, `!sleep dry`, `!gaps`, and `python3 -m helion.novus_sleep_cycle --dry-run`) with `0o600` receipts (`logs/novus_sleep_receipts.jsonl`) and opt-in reference-only templates under `scripts/novus-sleep.{service,timer}.example`.

### Phase 8 Summary (Spec-Free Induction, Online ACI & Dynamic Composition)

- **8A (`helion/novus_skill_induction.py`):** `SIUnit` / `DimensionalVerifier` (`(M, L, T, I, Θ)` base exponents), `MetamorphicOracle` (multi-scale homogeneity/sensitivity/anchor checks), `InducedSkillSpec` (`origin="induced"`, `[INDUCED]` tag), and `SkillInductionEngine` backed by Phase 7B `IndependentSkillAuditor` + `0o600` SHA-256 persistence (`logs/novus_induced_skills.json`).
- **8B (`helion/novus_aci_calibration.py`):** Sparse `Bern(p_aud)` spot-audited `AdaptiveConformalCalibrator` with hard safety clamp (`min_safety_tau`), finite-sample Hoeffding envelope, `0o600` state (`logs/novus_aci_state.json`), and `0.0` weight drift (`!cal`).
- **8C (`helion/novus_dynamic_compose.py` & `discord_lab.py`):** Runtime unit-typed `DynamicSkillGraph` over `[BUILTIN]`, `[SYNTH]`, and `[INDUCED]` skills integrated into `UnifiedSearchTree` (`Fact -> [SYNTH] -> [BUILTIN]` with `Rank2CayleyContextSpinor` `context_norm == 1.0` and fail-closed `abstain_ood`), plus OWNER-only `!induce` and `PENDING_INDUCTION` in `!gaps`.

### Phase 9 Summary (OpenStriker Adversarial Hardening)

- **9A (`helion/novus_oracle_mutation.py`):** `OracleMutationTester` synthesizing `10` deterministic AST/code mutants (negation, `2×`/`0.5×` scaling, `+1` bias, exponent perturbation up/down, operator swap, dropped operand, zero stub, anchor-memorizing lookup stub) and enforcing `mutation_kill_rate == 1.0` (`10/10` rejected; weak oracles blocked with `VACUOUS_ORACLE`).
- **9B (`helion/novus_hardened_sandbox.py` & `helion/novus_skill_induction.py`):** Dual-mode `run_dual_mode_replay()` under both `python3 -I -B` and `python3 -I -B -O` (`RLIMIT_AS=512 MiB`, `RLIMIT_CPU=3s`, `timeout=5s`, `start_new_session=True`, `os.killpg(..., SIGKILL)` on timeout, byte-identical stdout SHA-256, bare `ast.Assert` guard rejection), plus natural-language physics prose templates and SI prose operand extraction in `InducedVerifiableDomain`.
- **9C (`helion/novus_supervisor.py` & `discord_lab.py`):** `NovusSupervisor` with immutable `SupervisorPolicy`, non-blocking `fcntl.flock`, mandatory restart SHA-256 re-verification (`TAMPER_DETECTED`), `<= 600`-char retry feedback cap, exponential backoff (capped at `3600s`), `3`-failure hard halt (`HALTED_MAX_FAILURES`), `0o600` receipt (`logs/novus_supervisor_receipt.json`), `python3 -m helion.novus_supervisor --dry-run`, and read-only `!audit_status`.

### Phase 10 Summary (Autonomous Gap-to-Induction & Epistemic Anchor Gating)

- **10A (`helion/novus_auto_induction.py`):** `UnitSignatureExtractor` (sanitized canonical SI signatures from coherent `PENDING_INDUCTION` clusters, `size >= 3`, `coh >= 0.80`), `DimensionalHypothesisSynthesizer` (exact `(M, L, T, I, Θ)` integer exponent solver in `[-2..2]` + bounded `<= 600`-char untrusted proposal hook), `AnchorEvidenceGate` (`>= 2` independent `TEACHER_ANCHORED` or `COMPOSITIONALLY_ANCHORED` anchors, `rtol <= 1e-9`; quarantines `UNANCHORED` proposals as `AWAITING_ANCHOR` in `0o600` `logs/novus_induction_queue.json` with `0.0` drift), and 6-gate `AutoInductionEngine`.
- **10B (`helion/novus_cross_anchor.py`):** `CompositionalAnchorProver` deriving independent `float64` anchors over certified 2-hop `DynamicSkillGraph` chains (`rtol <= 1e-9`, e.g. `skill_ohmic_energy` from `skill_ohm_power -> skill_power_energy`) and zero-drift `recertify_legacy_skills()` upgrading `legacy` `[INDUCED]`/`[SYNTH]` certificates to live `10/10` mutation + 64-hex `dual_O_hash` parity.
- **10C (`helion/novus_sleep_cycle.py`, `helion/novus_supervisor.py`, & `discord_lab.py`):** Wired autonomous gap-to-induction and idempotent re-certification into `NovusSleepCycle`, added `logs/novus_induction_queue.json` to `NovusSupervisor`'s mandatory SHA-256 tamper manifest, and added `!anchor` (`OWNER`/`TRUSTED_TEACHER`), `!recertify` (`OWNER`-only), and `AWAITING_ANCHOR` queue visibility in `!gaps`.

---

### Special Shoutout & Attribution (Phase 9)

Huge shoutout to **`@tomdcore` (Tomás Correia)** and **[Toolbloxindex/OpenStriker](https://github.com/Toolbloxindex/OpenStriker)** (`MIT` License) for pioneering the **negative mutation self-testing**, **dual-mode `-O` replay & process-group isolation**, and **bounded trust-boundary supervisor** patterns that conceptually inspired Helion's 100% clean-room Phase 9 hardening modules (`helion/novus_oracle_mutation.py`, `helion/novus_hardened_sandbox.py`, and `helion/novus_supervisor.py`). No external source code or assets were copied.

Special thanks to [@cirnosad](https://x.com/cirnosad) on X for dropping a few breadcrumbs along the way.

## License

Licensed under the Apache License, Version 2.0 — see [LICENSE](LICENSE).
