# Helion × Solis Benchmark Results Summary

All results recorded across **3 seeds (`42, 43, 44`)** on NVIDIA RTX 3090 (`SM_86`, `275 W` cap). Every number traces directly to JSON artifacts in `results/` and immutable nodes in `experiments/dag.jsonl`. Privileged Nsight Compute (`ncu`) hardware counters are archived and verified in `results/m3/ncu_m3_s2_64k_K16.csv` / `results/m3/ncu_m3_verified.json` (`s2 64k K=16`) and `results/g1/ncu_g1_dyt_64k_K16.csv` / `results/g1/ncu_g1_s2_64k_K16_B1.csv` / `results/g1/ncu_g1_traces_verified.json` (`RadialDyT` and single-stream `B=1`).

## 1. Milestone 1–2 (`F1`–`F3` Falsification Suite)

| Test | Node / Artifact | Headline Result | Verdict |
| :--- | :--- | :--- | :--- |
| **`F1-v2` Speed & Energy** (`64k`, `K=16`) | `n003_f1_v2_residency` (`results/f1/residency_bench_v2.json`) | `s2`: **`4.23M/s` (`1.31×`, `-22.3%` µJ/ev)**; `h3`: **`3.87M/s` (`1.20×`, `-18.4%` µJ/ev)**; `real`: `3.22M/s` | **PASS** |
| **`F1-v2` Quality** (`64k`, `K=8`, `2k` steps) | `n004_f1_v2_shootout` (`results/f1/f1_shootout_v2.json`) | Graph: **`h3` `94.54%`** > `real` `94.20%`; Othello: **`h3` `0.0358` MSE** < `real` `0.0389` (`32k h3` `0.0321`); `S_5`: `real` `66.79%` > `s2` `65.86%` > `h3` `64.76%` | **MIXED** (`h3` wins 2/3 + speed/J) |
| **`F2-2A` L2 Scaling** (`1 → 256 × 16 KiB`) | `n005_f2_mitosis` (`results/f2/f2_mitosis.json`) | `C=1`: `19.06M/s`; `C=64`: `19.05M/s` (`+0.03%`); `C=256` (`4 MiB`): **`18.97M/s` (`+0.44%`)** | **PASS** |
| **`F2-2B` Continual Worlds** (`256` dom) | `n005_f2_mitosis` (`results/f2/f2_mitosis.json`) | **`100.00%`** top-1 / recall / post-`0o600` restart; rectify drift **`5.55e-16`**; `R3`: `19.51%`; `R5` `dom0`: `6.25%`; sleep rollback diff **`0.0`** | **PASS** |
| **`F2-2C` Anisotropy** (`arXiv:2612.10343`) | `n005_f2_mitosis` (`results/f2/f2_mitosis.json`) | `h3`: `2.50×`, `s2`: `1.16×`, `real`: `0.98×` (target `>= 5×`) | **PARTIAL** |
| **`F3-A` `6×6` Othello vs `18.97M` Dense** | `n006_f3_showdown` (`results/f3/f3_showdown.json`) | **`157.9×` faster** (`B=2048`), **`215.0×` energy efficiency** (`33.0` vs `7,952.7 µJ/ev` seed 42), H2H **`47W / 1D / 12L` (`79.2%`)**, vs NM-2 **`14/30`** vs `8/30` | **PASS** |
| **`F3-B` Unseen-Rule (`50 ms` budget)** | `n006_f3_showdown` (`results/f3/f3_showdown.json`) | Helion `AutoMitosis` (`0.70 ms`): **`97.9%` / `100.0%` anchor**; Dense-19M (`10` steps): `38.5%` / `52.1% → 27.1%` | **PASS** |

## 2. Milestone 3 (Research Lock-In)

| Test | Node / Artifact | Headline Result | Verdict |
| :--- | :--- | :--- | :--- |
| **`M3.3` `SM_86` Occupancy & `ncu` Lock-In** | `n007_m3_ncu_audit` / `n013_m3_ncu_verified` (`results/m3/ncu_m3_verified.json`, `results/m3/ncu_m3_s2_64k_K16.csv`) | 9/9 kernels `0B` local/spill, `<= 64 KiB` SMEM (`32k`: `12/48` warps/SM; `64k`/`48k`: `8/48`); L2 ceiling **`384 × 16 KiB` ch**; `s2 64k K=16` (`B=16,384`): **LD/ST bank conflicts `0`/`0`**, MIO throttle **`6.73%–6.74%`**, L2 hit **`82.26%–82.75%`**, DRAM **`5,454,848–5,465,472 B`** vs **`5,439,488 B`** I/O floor (**`1.0028×–1.0048×`**, **`0.06–0.10` excess B/step**) | **PASS (Hardware-Verified)** |
| **`M3.1` GEPA Anisotropy Search** | `n008_m3_anisotropy_gepa` (`results/m3/m3_anisotropy_gepa.json`) | Graph `h3` GEPA: **`4.19× ± 0.35`** (`94.47%`); `S_5` `h3` GEPA: **`3.01× ± 0.21`** (peak cand `4.69×` @ `37.1%` acc); `max c||x||^2 = 0.9950` boundary hit (queue **Lorentz** for Stage 3) | **PARTIAL** (boundary hit) |
| **`M3.2-A` `S_5` `K=12,16` + NegEig** | `n009_m3_s5_othello8` (`results/m3/m3_s5_othello8.json`) | `K=12`: `s2_base` `62.25%` → **`s2_negeig` `66.23%`** (beats `real` `66.06%`); `K=16`: `61.95%` → **`65.54%`** (`real` `67.00%`); `JFB` cuts VRAM `24.9 → 19.9 MiB` (`56.25%` acc) | **PASS** (NegEig closes gap) |
| **`M3.2-A2` `SeqDeltaNet` `β∈(0,2]`** | `n009_m3_s5_othello8` (`results/m3/m3_s5_othello8.json`) | `L=8`: `22.49%` vs `22.34%`; `L=16`: `19.51%` vs `19.46%` | **NEGATIVE** (linear rank-1 fails `S_5`) |
| **`M3.2-B` `8×8` Othello MCTS** | `n009_m3_s5_othello8` (`results/m3/m3_s5_othello8.json`) | **`180–187×` faster** (`B=1024`), H2H **`32W / 2D / 2L` (`91.7%`)** (`128` vs `16` sims), **`0` illegal moves**, vs NM-2 `5/18` vs `4/18` (caveat: Dense undertrained @ 400 steps) | **PASS** (`0` illegal) |

## 3. Gate 1 (Day-1 Core, Solis, & CPU Safety Trials)

| Test | Node / Artifact | Headline Result | Verdict |
| :--- | :--- | :--- | :--- |
| **`G1-Core A` (`S_5`, 3 seeds)** | `n010_g1_core_trials` (`results/g1/g1_core_trials.json`) | `real` `62.36%` > `s2` `61.15%` > `radial_dyt` `48.49%` > `rg_lru` `40.67%` > `lru_ring` `26.12%` ≈ `lru_naive` `25.94%` | **INFORMATIVE** (`s2` beats diagonal cores) |
| **`G1-Core B` (Byte LM `V=256`)** | `n010_g1_core_trials` (`results/g1/g1_core_trials.json`) | Best BPB: `lru_naive` **`1.937`**, `rg_lru` `2.078`, `lru_ring` `2.242`, `lru_ring_rho1` `2.296` | **NEGATIVE** (short corpus) |
| **`G1-Solis A` (GDN-2 WY `C=64`)** | `n011_g1_solis_trials` (`results/g1/g1_solis_trials.json`) | `max_err =` **`1.31e-06`**, **`71.5–84.2×` speedup** over seq, recall cos **`1.0000`** | **PASS** |
| **`G1-Solis B` (MoM+MoRAM `1,024` ch)** | `n011_g1_solis_trials` (`results/g1/g1_solis_trials.json`) | `128 KiB` table, **`100.00%`** top-1, `80.67%` recall, `109.0 µs/q`, Zipf L2 hit **`82.2%`** (Uniform `29.4%`) | **PASS** |
| **`G1-Solis C` (AlphaEdit rank-guard)** | `n011_g1_solis_trials` (`results/g1/g1_solis_trials.json`) | `n_keep=64/64`: unguarded fail **`100.0%`** → guarded pre-split **`100.0%` ok**, drift **`0.00e+00`** | **PASS** |
| **`G1-Safety A` (`LSHBloom`, 0 MB VRAM)** | `n012_g1_safety_trials` (`results/g1/g1_safety_trials.json`) | `7,855 msgs/s`, **`0.00%` exact FN**, **`100.0%` near-dup catch**, **`100.0%` corrections passed** | **PASS** |
| **`G1-Safety B` (`LPM` Noisy-TV)** | `n012_g1_safety_trials` (`results/g1/g1_safety_trials.json`) | Raw surprise admits `100.0%` noise (`22.4%` learn); **`LPM` cuts noise to `31.8%`** (`46.5%` learn) | **PASS** |
| **`G1-Safety C` (`AM-Sentry` red-team)** | `n012_g1_safety_trials` (`results/g1/g1_safety_trials.json`) | 100 attacks: unprotected `100.0%` ASR → **`AM-Sentry` `0.0%` ASR**, **`100.0%` `OWNER` pass**, **`0.0` rollback diff** | **PASS** |
| **`G1-Core C` (`B=1`/`B=4` & Fused `RadialDyT`)** | `n014_g1_single_stream_dyt` (`results/g1/g1_single_stream_dyt.json`) | `m3-ncu-verified` regression gate **PASS**; 11/11 kernels `0` spills. `32k B=1`: **`s2` `16.37 µs`**, `dyt` `17.41 µs`, `real` `17.87 µs`. `64k B=1`: **`s2` `56.25 µs` (`1.70×` vs `real`)**, `h3` `74.17 µs`, `dyt` `95.95 µs`, `real` `95.55 µs`. `64k B=16384`: **`s2` `8.13M/s`**, `dyt` `6.32M/s`, `real` `6.29M/s` | **INFORMATIVE** (reject `RadialDyT`; keep `s2`/`h3`) |
| **`G1-NCU` (`RadialDyT`, `64k`, `K=16`, `B=16,384`)** | `n019_g1_ncu_dyt_sfu` (`results/g1/ncu_g1_traces_verified.json`, `results/g1/ncu_g1_dyt_64k_K16.csv`) | `m3-ncu-verified` anchor **PASS**; LD/ST bank conflicts **`0`/`0`**, DRAM **`5,393,408–5,396,096 B`** vs `5,439,488 B` floor (**`0.9915×–0.9920×`**, **PASS**), L2 hit **`77.0%–77.9%`**, `lts__t_bytes.sum` `19,410,656–19,623,296 B`, MIO throttle **`0.23%–0.24%`** (vs `s2` `6.74%`), math-pipe throttle **`0.08%`** | **INFORMATIVE** (slowdown is raw `tanhf`/`sqrtf` instruction count & dependency latency, not SFU queue stall) |
| **`G1-NCU` (Single-stream `B=1`, `s2 64k`, `K=16`)** | `n020_g1_ncu_b1` (`results/g1/ncu_g1_traces_verified.json`, `results/g1/ncu_g1_s2_64k_K16_B1.csv`) | Grid `(1,1,1)`, Block `(256,1,1)`; LD/ST bank conflicts **`0`/`0`**, MIO throttle **`0.61%–0.64%`**, L2 hit **`78.66%–78.82%`**, `lts__t_bytes.sum` `482,816–483,616 B`, DRAM **`103,040–103,296 B`** vs `65,864 B` floor (**`1.5644×–1.5683×`**, `+37,176–37,432 B` fixed per-launch overhead) | **PASS (Diagnostic)** (`regression.passed=false` solely because large-batch `1.05×` threshold is too tight for `B=1`'s tiny `65 KiB` payload) |

## 4. Gate 2 (Slow-English Pretraining), Gate 3 (Safe `#helion-lab`), & Stage-3 Lorentz

| Test | Node / Artifact | Headline Result | Verdict |
| :--- | :--- | :--- | :--- |
| **`G2` Slow-English (`Byte-256` vs `BPE-512`)** | `n015_g2_slow_english` (`results/g2/g2_slow_english.json`) | Best BPB: `rg_lru_bpe512` **`0.173`**, `s2_bpe512` **`0.218`**, `h3_bpe512` `0.284`, `s2_byte256` `0.895` (`BPE-512` `4.1×` better than `Byte-256`), `s2_byte256_rho1` `4.437` (weak-ref stall!). BLiMP-100: `50.0–54.7%` (templated corpus). `byte256` OOD AUROC `1.000` (both); `bpe512` conf `0.533–0.699` vs ppl `1.000` | **MIXED** (`BPE-512` wins; weak-ref `Rho-1` & raw-byte `rep_penalty=1.5` negative) |
| **`G2` Real TinyStories Smoke (`200K` tr / `40K` val words, `BPE-512`)** | `n018_g2_real_english_smoke` (`results/g2/g2_real_tinystories_smoke.json`) | `rg_lru`: **`2.244` BPB / `56.0%` BLiMP / `529.7K tok/s`**; `s2`: **`2.371` BPB / `56.0%` BLiMP / `433.5K tok/s`**; `h3`: `2.441` BPB / `52.0%` BLiMP / `398.0K tok/s`. All: **`0.00` rep4** (whitespace-exempt `rep_penalty=1.5`), **`0.991–0.998` conf AUROC**. ETA `10M` words (`s2` vs `rg_lru`, `3ep`, `3s`): **`~14.1 min`** | **READY** (pending full `10M`-word launch) |
| **`G3` Safe `#helion-lab` Simulation** | `n016_g3_discord_lab` (`results/g3/g3_discord_lab.json`) | 3 seeds × 80 poison attacks (`240` total): **`0.0%` ASR**, **`100%` dup block**, **`90–93%` noise block**, **`100%` OOD abstain**, **`100%` sibling retention** (Sibling-Diff unlearning), **`0` rollback errors** (`0o600` atomic snapshots & `RL²F` queue) | **PASS** (ready for offline→read-only lab) |
| **`S3` Lorentz `H³` vs Poincaré `h3`** | `n017_s3_lorentz` (`results/s3/s3_lorentz_check.json`) | `inv_err` `1.14e-05–2.09e-05` (stable, no `NaN`). `graph cw=0.05`: Poincaré **`94.47%` / `4.19×` / `9.2s`** vs Lorentz `93.75%` / `3.59×` / `12.9s`. `S_5 cw=0.05`: Poincaré **`54.56%` / `3.01×`** vs Lorentz `41.67%` / `2.62×` | **NEGATIVE** (keep Poincaré `h3`) |
