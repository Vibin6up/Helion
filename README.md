# Helion

**Fused SMEM-Resident Looped Spinor Core & Solis Mitotic Growth** (targeting NVIDIA RTX 3090 / `SM_86`).

Helion pins a tiny (`32 KiB` or `64 KiB`) Zero-RMSNorm looped spinor core in L1/Shared Memory so `K` reasoning iterations execute purely in registers without L2 or GDDR6X round-trips during the inner loop. Companion horizontal growth uses an L2-resident **Solis `AutoMitosis` bank** (`1 → 256 × 16 KiB = 4.0 MiB`), paging only the active `16 KiB` channel into SMEM once per episode/query (`48 KiB` total SMEM).

## Kernels (All 9/9 Zero-Spill on `SM_86`)

- **`helion_f1_persistent_kernel` (`32k`: 4 warps × 2 CTAs/SM; `64k`: 8 warps × 1 CTA/SM):**
  - `s2` (Cayley-LLG, Zero-RMSNorm), `h3` (Poincaré Ball, Zero-RMSNorm), `real` (Looped Residual + SiLU + `RMSNorm` control), `dyt` (Radial DyT, Gate 1 trial).
  - Exact byte budgets (`32,768 B` and `65,536 B`), `cp.async.cg.shared.global` load, register-level `__shfl_xor_sync` adaptive halting.
  - `ptxas`: **11/11 kernels** (8 `f1` + 3 `f2_mitotic`), `0` spill stores, `0` spill loads, `0` stack bytes (`32k`: `47–48` regs, `64k`: `64` regs). Regression anchor tag: `m3-ncu-verified` (`2afac12`).
- **`helion_f2_mitotic_kernel` (`48k_mitotic`: `32 KiB` core + `16 KiB` active L2 channel, 4 warps × 2 CTAs/SM):**
  - Single-pass `cp.async` staging of core + active channel into `49,152 B` SMEM; `48` regs, `0` spills.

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
| **`F3-B` Unseen-Rule Adaptation** (`50 ms` wall-clock) | New-rule acc / Original anchor retention | Helion `AutoMitosis` (**`0.70 ms`**): **`97.9%`** / **`100.0%`**; Dense-19M (`10` steps): `38.5%` / `52.1% → 27.1%` | **PASS** |

*Static MSE note (`F3-A`):* `Dense-19M` (`36.2 MiB`) achieved `0.0302` MSE vs `Helion-64k(h3)` (`64 KiB`, `579×` smaller) `0.0335` MSE (with Helion edging sign accuracy `88.6–89.4%` vs `87.7–88.7%`).

## Reproducing

```bash
export CUDA_HOME=/usr/local/cuda
export PATH=/usr/local/cuda/bin:$PATH

# Unit, parity, manifold, nullspace, atomic 0o600, and anisotropy tests (11/11)
PYTHONPATH=. python3 -m unittest discover -s tests -v

# F1-v2 residency & NVML joule benchmark
PYTHONPATH=. python3 benchmarks/f1_residency_bench.py \
  --out results/f1/residency_bench_v2.json \
  --dag-node n003_f1_v2_residency --parent n001_f1_residency

# F1-v2 converged 3-seed shootout (with calibrated eps_halt & >=0.40s NVML windows)
PYTHONPATH=. python3 benchmarks/f1_tasks.py \
  --steps 2000 --lr 4e-3 \
  --out results/f1/f1_shootout_v2.json \
  --dag-node n004_f1_v2_shootout --parent n002_f1_shootout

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
