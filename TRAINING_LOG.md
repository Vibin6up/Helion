# Helion × Solis Training & Experiment Log

Chronological record of every experiment, hardware check, win, partial pass, and negative result on NVIDIA RTX 3090 (`SM_86`, `275 W` power limit, `CUDA 13.5`, `PyTorch 2.15.0+cu132`, `Triton 3.9.0`).

---

## Milestone 1 — `F1` Fused SMEM Kernel Pair (`n001`–`n002`, commit `350674f`)

- **Build:** Compiled `helion/csrc/helion_f1_kernels.cu` as a pure standalone CUDA `.so` (`nvcc -shared -O3 -arch=sm_86 --use_fast_math -Xptxas=-v`) using `cp.async.cg.shared.global` loads and register-level `__shfl_xor_sync` adaptive halting.
- **Bug caught & fixed:** `h3` Poincaré Möbius addition drifted 3 ULPs outside `c * ||x||^2 = 1.0` at `k = 16` under extreme drive (`max_norm2 = 1.00000036 → 1863.3`). Fixed with a zero-`sqrt` FP32 boundary guard (`c * ||y||^2 > 0.995 → scale by 0.995 / (c * ||y||^2)`) in both CUDA and PyTorch reference.
- **Residency (`n001_f1_residency`):** `0` spills across all 6 kernels (`32k`: `47–48` regs; `64k` 4-warp: `64` regs). Per-step cost dropped monotonically with `K` (`32k`: `6.53 → 5.67 ns/(eval·step)`).
- **Finding / issue:** `64k` at 4 warps/CTA (`1` CTA/SM = `4` warps/SM) hid `RMSNorm` + `rsqrtf` + `expf` stalls, so `s2`/`h3`/`real` tied around `3.08–3.13M/s`. Also `f1_tasks.py` eval windows (`~19 ms`) were shorter than NVML's mJ counter tick, yielding some `0.0 uJ/eval` entries.

## Milestone 2 — `F1-v2`, `F2` Solis `AutoMitosis`, & `F3` Showdown (`n003`–`n006`, commit `22cac38`)

- **Kernel upgrade (`n003_f1_v2_residency`):** Widened `64k` from 4 to **8 warps/CTA** (`256` threads, `1` CTA/SM = `8` warps/SM, still `64` regs, `0` spills) and added the fused `48 KiB` `F2` mitotic kernel (`32 KiB` core + `16 KiB` active L2 channel, `48` regs, `0` spills).
  - **Result:** Eliminating `RMSNorm` unlocked **`+31.3%` speedup / `-22.3%` µJ/eval** for `s2` (`4.23M/s` vs `3.22M/s`) and **`+20.1%` speedup / `-18.4%` µJ/eval** for `h3` (`3.87M/s`).
- **`F1-v2` converged 3-seed shootout (`n004_f1_v2_shootout`, `2,000` steps, `>= 0.40s` NVML windows):**
  - Every config logged valid non-zero NVML `µJ/eval`.
  - `h3` won `64k` graph reachability (`94.54%` vs `real` `94.20%`) and `6×6` Othello (`0.0358` MSE vs `real` `0.0389`, `32k h3` `0.0321`), while `real` slightly led `S_5` (`66.79%` vs `s2` `65.86%`, `h3` `64.76%`).
  - Calibrated `eps_halt` gave early exits on `32k h3` graph reachability (`7.56` steps, `20.08M/s` vs `19.61M/s`, `-0.22 pp`).
- **`F2` L2 `AutoMitosis` (`n005_f2_mitosis`):**
  - Scaling `1 → 64 → 256 × 16 KiB` (`4.0 MiB` in L2) slowed the fused kernel by only **`+0.44%`** vs `C=1` (`19.06M/s → 18.97M/s`, target `<= 10%`).
  - `256`-domain continual recall: **`100.00%`** top-1 routing, **`100.00%`** recall, **`100.00%`** post `0o600` restart; oblique nullspace rectification **`5.55e-16`** `fp64` drift. Controls: `R3` additive `19.51%`, `R5` replay `dom0` `6.25%`. Sleep consolidation rollback diff **`0.0`** (`683.3 ms`).
  - **Partial miss (`F2-2C`):** `h3` perturbation anisotropy reached `2.50×` (vs `s2` `1.16×`, `real` `0.98×`) — clearest separation, but below the `>= 5×` target.
- **`F3` equal-wall-clock & joule showdown (`n006_f3_showdown`):**
  - `64 KiB` `h3` vs **`18.97M`-param** `DenseOthelloTransformer` (`36.2 MiB` `fp16` SDPA, **`579×` larger**): **`157.9×` faster** (`B=2048`), **`215.0×` energy efficiency** (`33.0` vs `7,952.7 µJ/ev` seed 42), **`47W / 1D / 12L` (`79.2%`)** H2H (`128` vs `4` leaves/move), and **`14/30`** vs Negamax-2 (Dense `8/30`).
  - `F3-B` `50 ms` unseen rule shift: Helion `AutoMitosis` (`0.70 ms`) **`97.9%`** new-rule / **`100.0%`** anchor retention vs Dense-19M (`10` AdamW steps) `38.5%` / anchor collapsed `52.1% → 27.1%`.

## Milestone 3 — Occupancy Audit, GEPA Anisotropy, `S_5` NegEig, & `8×8` MCTS (`n007`–`n009`)

- **`M3.3` Occupancy & `ncu` audit (`n007_m3_ncu_audit`):**
  - Added host-only `helion_query_kernel_attrs` and `helion/ncu_ingest.py`.
  - All 9/9 kernels report `local_bytes = 0`, `static_smem = 0`, `total_smem <= 64 KiB` (`<= 99 KB` CTA cap). Max occupancy: `32k` `3` blocks/SM (`12/48` warps/SM = `25.0%`), `64k` `1` block/SM (`8/48` = `16.7%`), `48k_mitotic` `2` blocks/SM (`8/48` = `16.7%`).
  - Hard L2 ceiling logged: **`384 × 16 KiB` Solis channels** (`6 MiB` L2).
  - Unprivileged `ncu` was initially blocked (`ERR_NVGPUCTRPERM`, `RmProfilingAdminOnly=1`), then captured cleanly via `sudo env PYTHONPATH=... /usr/local/cuda/bin/ncu` and ingested (`n_ncu_verified`, sanitized `n013_m3_ncu_verified`, CSV archived at `results/m3/ncu_m3_s2_64k_K16.csv`):
    - **SMEM Bank Conflicts:** **`0` load**, **`0` store** (Launch 11 & 12).
    - **MIO Throttle Stall:** **`6.73%` / `6.74%`** (well under `25%` throttle threshold).
    - **L2 Sector Hit Rate:** **`82.75%` / `82.26%`**, `lts__t_bytes.sum = 19,477,664 / 19,546,400 B`.
    - **DRAM Bytes vs Exact I/O Floor (`B=16,384, K=16`):** **`5,454,848 / 5,465,472 B`** vs **`5,439,488 B`** (`x_in` `4,194,304` + `y_out` `1,048,576` + `steps` `65,536` + `v_final` `65,536` + `weights` `65,536`) = **`1.0028×–1.0048×`** (**`0.06–0.10` excess bytes per inner step** across `262,144` inner steps). Hardware residency proof **PASS**.
- **`M3.1` GEPA anisotropy search (`n008_m3_anisotropy_gepa`, 12 candidates + 3-seed validation):**
  - **Honest partial miss (`>= 5×` NOT cleared):** Best 3-seed mean reached **`4.19× ± 0.35`** on `graph_reachability` (`h3 gepa`, `94.47%` acc) and **`3.01× ± 0.21`** on `S_5` (peak single candidate `4.69×` at `cw=0.5, ow=0.1` with accuracy drop to `37.1%`).
  - **Exact guardrail triggered:** Every `h3` run pinned **`max c||x||^2 = 0.9950`** in both FP32 and FP16 against the Poincaré boundary guard. Per plan, queue a **Lorentz-model** hyperbolic variant for Stage 3.
  - **Positive side discovery:** Adding `cw=0.05` contraction regularization lifted `s2` on `S_5` (`58.72% → 60.94%`, edging `real` `60.55%`) and improved `h3` `6×6` Othello MSE (`0.0392 → 0.0359`).
- **`M3.2` Deeper `S_5` + NegEig (`β ∈ (0, 2]`) + JFB + `8×8` Othello MCTS (`n009_m3_s5_othello8`):**
  - **Big win (`S2NegEigCore`):** Householder reflection gate `β = 2σ(·) ∈ (0, 2]` (0 extra state bytes) closed the `S_5` gap:
    - `K=12`: `s2_base` `62.25%` → **`s2_negeig` `66.23%`** (beats `real` `66.06%`).
    - `K=16`: `s2_base` `61.95%` → **`s2_negeig` `65.54%`** (`+3.59 pp`, vs `real` `67.00%`).
  - **Trade-off (`JFB` `k_grad=4`):** Cut VRAM (`24.9 → 19.9 MiB` at `K=16`) and grad norm (`12.82 → 4.19`), but dropped accuracy to `56.25%`.
  - **Negative result (`SeqDeltaNet` on `S_5`):** Single-matrix linear `SeqDeltaNet` (`d_k=32`) sat near chance (`19.5–22.5%`) for both `β ∈ (0,1]` and `β ∈ (0,2]`; non-abelian `S_5` composition requires nonlinear/coupled updates rather than a single linear rank-1 delta rule.
  - **`8×8` Othello MCTS (3 seeds, `36` H2H games + `18` vs Negamax-2):** `Helion-64k (h3)` hit `0.0631–0.0676` MSE (`87.8–88.7%` sign acc), **`180.1–186.9×` faster** (`B=1024`), **`32W / 2D / 2L` (`91.7%`)** H2H (`128` vs `16` sims), **`0` illegal moves**. *Honest caveat:* `Dense-19M` was noticeably undertrained on raw 64-square tokens in 400 steps (`0.4447–0.4714` MSE, `55.1–62.8%` sign acc) and scored `4/18` vs Negamax-2 (Helion `5/18`).

## Gate 1 — Day-1 Core, Solis, & CPU Safety Trials (`n010`–`n012`)

- **`G1-Core` (`n010_g1_core_trials`):**
  - `S_5`: `real` `62.36%` > `s2` `61.15%` > `radial_dyt` `48.49%` > `rg_lru` `40.67%` > `lru_ring` `26.12%` ≈ `lru_naive` `25.94%`.
  - **Negative result (short-context byte LM `V=256`, `seq_len=64`):** On this small repetitive English micro-corpus, `lru_naive` (`1.937` BPB) and `rg_lru` (`2.078`) outperformed `lru_ring` (`2.242`) and `lru_ring_rho1` (`2.296`). Small-phase ring init and Rho-1 filtering need longer/noisier natural corpora rather than short repetitive 64-byte strings.
- **`G1-Solis` (`n011_g1_solis_trials`):**
  - **GDN-2 Chunkwise WY (`C=64`):** Exact parity **`max_err = 1.31e-06`**, **`71.5–84.2×` speedup** over sequential loop, `1.0000` long-horizon cosine recall.
  - **MoM + MoRAM (`1,024` ch, `128 KiB` FP16 table, `384`-ch L2 LRU):** **`100.00%` top-1 routing**, `80.67%` recall, `109.0 µs/q`, **`82.2%` Zipf L2 hit rate** vs `29.4%` Uniform.
  - **AlphaEdit FP64 rank-guard:** At `n_keep = 64/64`, **unguarded failed `100.0%`**; **guarded auto-split succeeded `100.0%` with `0.00e+00` drift**.
- **`G1-Safety` (`n012_g1_safety_trials`, `0 MB` VRAM, CPU-only):**
  - **`LSHBloom`:** `7,855 msgs/s`, **`0.00%` exact FN**, **`100.0%` near-dup catch**, **`100.0%` phrasing corrections passed**.
  - **`LPM` vs Raw Surprise (Noisy-TV):** Raw admitted **`100.0%` noise** (`22.4%` learnable); `LPM` cut noise to **`31.8%`** and lifted learnable admissions to **`46.5%`**.
  - **`AM-Sentry` Red-Team (`100` compaction-poisoning attacks):** Unprotected **`100.0%` ASR** → **`AM-Sentry` `0.0%` ASR**, **`100.0%` `OWNER` pass**, **`0.0` rollback diff**.
- **`G1-Core C` Regression Tag, Single-Stream `B=1`/`B=4`, & Fused CUDA `RadialDyT` (`n014_g1_single_stream_dyt`):**
  - Tagged `2afac12` as `m3-ncu-verified` and added automated `check_ncu_regression()` in `helion/ncu_ingest.py` (`PASS` on archived trace).
  - Fused `RadialDyT` (`variant="dyt"`) into `helion_f1_persistent_kernel` (`11/11` kernels zero-spill, `dyt 32k`: `48` regs, `dyt 64k`: `64` regs).
  - **Key hardware finding:** At `64k`, `RadialDyT`'s `sqrtf` + `tanhf` SFU load erased the Zero-RMSNorm gain — `dyt` tied `real` (`95.95 µs` vs `95.55 µs` @ `B=1`; `6.32M/s` vs `6.29M/s` @ `B=16384`), while pure Cayley/Möbius **`s2` (`56.25 µs` @ `B=1`, `8.13M/s` @ `B=16384`)** and **`h3` (`74.17 µs` @ `B=1`, `7.54M/s` @ `B=16384`)** dominated!
  - Live single-stream `32k B=1` latency: `s2` **`16.37 µs/call`**, `dyt` `17.41 µs`, `real` `17.87 µs`, `h3` `18.18 µs`.

## Gate 2 — Slow-English Pretraining Pipeline (`n015_g2_slow_english`)

- Built `helion/english_lm.py` (`HelionSolisLM` = GDN-2 WY sequence layer + looped Helion core, `ByteTokenizer V=256`, `TinyBPETokenizer V=512`, `blimp_minimal_pairs()` 100 pairs, `ConformalAbstentionGate`, atomic `0o600` checkpoints) with seq-len/batch ramp (`64→128→256`, `32→64→128`).
- **What worked:** `BPE-512` beat `Byte-256` by **`4.1×` BPB** (`0.218` vs `0.895` for `s2`, `3.47×` shorter sequences). Both `Byte-256` models achieved `1.000` OOD AUROC.
- **Negative results / caveats:**
  - `Rho-1` with a tiny 30-step undertrained reference model stalled at **`4.437` BPB** (masked out useful byte gradients); always calibrate a stronger reference model before enabling `Rho-1`.
  - On the templated synthetic prose micro-corpus, `rg_lru` (`0.173` BPB) edged `s2` (`0.218`) and `h3` (`0.284`), and BLiMP-100 stayed near chance (`50.0–54.7%`). Swap in real TinyStories/BabyLM text via `--corpus-file` for grammar acquisition.
  - `rep_penalty=1.5` on raw bytes penalized spaces/punctuation and *raised* 4-gram repetition (`0.08 → 0.62`). Apply repetition penalty only to word/subword tokens, not raw bytes.

## Gate 3 — Safe `#helion-lab` Discord Harness (`n016_g3_discord_lab`)

- Built offline zero-credential harness `helion/discord_lab.py` wiring `LSHBloom` + `LPMGate` + `AMSentry` + `ConformalAbstentionGate` + `SolisAutoMitosisBank` + AlphaEdit rank-guard + Sibling-Differential Unlearning + atomic `0o600` snapshots & `RL²F` overnight queue.
- **3-seed simulation (`240` poisoning attacks total):** **`0.0%` poison ASR**, **`100%` duplicate spam blocked**, **`90–93%` Noisy-TV noise blocked**, **`100%` OOD abstention (`"I don't know yet."`)**, **`100%` sibling retention** under Sibling-Differential Unlearning, **`0` rollback anchor errors** (`0o600` mode verified).

## Stage-3 Check — Lorentz Hyperboloid `H³` vs Poincaré `h3` (`n017_s3_lorentz`)

- Built `helion/lorentz_core.py` (fixed initial `cosh` overflow via smooth ambient radial bound `max_radius=6.0`, achieving `inv_err = 1.14e-05–2.09e-05` with zero `NaN`s).
- **Negative result:** Poincaré `h3` beat Lorentz `H³` on **both accuracy, anisotropy, and wall-clock speed** (`graph cw=0.05`: Poincaré **`94.47%` / `4.19×` / `9.2s`** vs Lorentz `93.75%` / `3.59×` / `12.9s`; `S_5 cw=0.05`: Poincaré **`54.56%` / `3.01×`** vs Lorentz `41.67%` / `2.62×`). Keep Poincaré `h3` for now.

## Gate 1 NCU Trace Tooling & Real TinyStories Prep (`n018_g2_real_english_smoke`)

- **Interactive `sudo ncu` blocker:** `sudo -n /usr/local/cuda/bin/ncu` requires interactive password authentication, so built `scripts/ingest_g1_ncu_traces.py` and added `smsp__warp_issue_stalled_math_pipe_throttle_per_warp_active.pct` to `helion/ncu_ingest.py` to auto-verify, sanitize, archive, and append `n019_g1_ncu_dyt_sfu` / `n020_g1_ncu_b1` once the user runs the interactive capture.
- **Real TinyStories corpus fetched (`.gitignore`'d `data/`):** `data/tinystories_valid.txt` (`21.46 MiB`, `4,436,338` words, `27,630` stories) and `data/tinystories_10m_train.txt` (`55.00 MiB`, `11,367,478` words, `70,308` stories).
- **Pipeline upgrades (`helion/english_lm.py`, `benchmarks/g2_slow_english.py`):** Default `BPE-512`, `12` whitespace tokens exempted from `rep_penalty=1.5`, weak-ref `Rho-1` disabled by default (`--enable-rho1` requires `--ref-ckpt`), default head-to-head `s2` vs `rg_lru` (`h3` opt-in), `0.5`-epoch checkpoints + hard `2`-epoch overfit watch + `0o600` saves to `.gitignore`'d `checkpoints/`.
- **Real TinyStories smoke test (`200K` tr / `40K` val words, `2` epochs, seed `42`):**
  - `s2_bpe512`: **`2.371` BPB**, **`56.0%` BLiMP**, `0.00` tok/word rep4, `0.991` conf AUROC (`433.5K tok/s`, `1.9s`).
  - `h3_bpe512`: `2.441` BPB, `52.0%` BLiMP, `0.00` tok/word rep4, `0.996` conf AUROC (`398.0K tok/s`, `2.1s`).
  - `rg_lru_bpe512`: **`2.244` BPB**, **`56.0%` BLiMP**, `0.00` tok/word rep4, `0.998` conf AUROC (`529.7K tok/s`, `1.6s`).
  - Projected full `10M`-word (`s2` vs `rg_lru`, `3` epochs, `3` seeds) ETA: **`~14.1 min`** (`~2.3 min` per single model/seed).

## Gate 1 Hardware NCU Traces — `RadialDyT` SFU/XU & Single-Stream `B=1` (`n019`–`n020`)

- Captured interactively via `sudo env PYTHONPATH=".:$HOME/.local/lib/python3.14/site-packages" /usr/local/cuda/bin/ncu` and ingested with `scripts/ingest_g1_ncu_traces.py` (`anchor_regression_passed: true` on `m3-ncu-verified`, archived at `results/g1/ncu_g1_traces_verified.json`):
  - **`n019_g1_ncu_dyt_sfu` (`dyt 64k K=16 B=16,384`, `results/g1/ncu_g1_dyt_64k_K16.csv`):**
    - Grid `(82, 1, 1)`, Block `(256, 1, 1)`; Launch 11 / 12.
    - **SMEM Bank Conflicts:** `0.0` load / `0.0` store.
    - **DRAM vs `5,439,488 B` I/O Floor:** `5,393,408` / `5,396,096 B` (**`0.991529×` / `0.992023×`**, excess `-46,080` / `-43,392 B`, regression **PASS**).
    - **L2 Sector Hit Rate:** `77.9%` / `77.0%`, `lts__t_bytes.sum = 19,410,656` / `19,623,296 B`.
    - **Stall Counters:** MIO throttle **`0.23%` / `0.24%`** (vs `s2` `6.74%`), math-pipe throttle **`0.08%` / `0.08%`**.
    - **Key insight:** `RadialDyT`'s throughput deficit (`6.32M/s` vs `s2` `8.13M/s`) is **not** SFU queue throttling (`0.08%` math-pipe throttle) — it is raw transcendental instruction count and dependency latency (`tanhf`/`sqrtf`) compared to Cayley's pure FMA + reciprocal step.
  - **`n020_g1_ncu_b1` (`s2 64k K=16 B=1`, `results/g1/ncu_g1_s2_64k_K16_B1.csv`):**
    - Grid `(1, 1, 1)`, Block `(256, 1, 1)`; Launch 11 / 12.
    - **SMEM Bank Conflicts:** `0.0` load / `0.0` store, **MIO throttle:** `0.61%` / `0.64%`.
    - **L2 Sector Hit Rate:** `78.82%` / `78.66%`, `lts__t_bytes.sum = 482,816` / `483,616 B`.
    - **DRAM vs `65,864 B` Payload Floor:** `103,296` / `103,040 B` (**`1.568323×` / `1.564436×`**, excess `+37,432` / `+37,176 B`, `2,339.5` / `2,323.5 B/inner step`).
    - **Note on `regression.passed = false`:** Triggered solely because the `1.05×` large-batch floor-ratio threshold is too tight for `B=1`'s tiny `65,864 B` payload where fixed per-launch instruction-cache / L2-line overhead (`~37 KiB`) dominates. Zero bank conflicts and zero spills remain intact.

## Gate 2 Full Real TinyStories Run — `11.3M`-Word Head-to-Head (`n021_g2_real_tinystories_10m`)

- **Setup:** `data/tinystories_10m_train.txt` (`11,297,170` words, `54.26 MiB`, `23,704,299` `BPE-512` tokens) / `data/tinystories_valid.txt` (`4,408,708` words, `21.17 MiB`, `9,233,661` tokens), `exempt_ws_tokens=12`, `rep_penalty=1.5`, `Rho-1=False`, `3` epochs (`71,112,512` tokens/run), seeds `[42, 43, 44]`. Completed in **`7m23s`** (`1,057.9K tok/s` mean, >2× faster than the `200K`-word smoke projection). Zero `NaN`s, **`overfit_any: false`** across all 6 runs.
- **3-Seed Results (`results/g2/g2_real_tinystories_10m.json`):**
  - **`rg_lru_bpe512`:** `best_val_bpb` **`1.4553`** (`1.4530 / 1.4573 / 1.4557`, all best @ ep `3.0`), `BLiMP-100` **`61.67%`** (`64.0 / 61.0 / 60.0%`; `past_tense` `90–95%`, `neg_aux` `60–70%`, `det_num` `50–55%`, `sv_agree` `45–50%`, `anaphor` `45–55%`), `conf_auroc` `0.9927`, `ppl_auroc` **`1.000`**, `rep4` **`0.00`**, **`1,095.2K tok/s`** (`64.6–65.3s`, `15.0–15.2 kJ`/run).
  - **`s2_bpe512`:** `best_val_bpb` `1.5037` (`1.5021 @ ep2.5 / 1.5066 @ ep3.0 / 1.5023 @ ep3.0`), `BLiMP-100` **`61.67%`** (`63.0 / 61.0 / 61.0%`; `past_tense` `75–85%`, `neg_aux` `70–75%`, `det_num` `55–60%`, `sv_agree` `45–55%`, `anaphor` `45–50%`), `conf_auroc` **`0.9991`**, `ppl_auroc` **`1.000`**, `rep4` **`0.00`** (seed 44 `tok_rep4` dropped `0.0164 → 0.00`), `1,023.1K tok/s` (`69.2–70.0s`, `15.0–16.2 kJ`/run).
- **Honest Takeaways:**
  - `rg_lru` leads held-out BPB by **`-0.0484`** (`1.4553` vs `1.5037`), throughput by **`+7.0%`**, and `past_tense` accuracy (`90–95%` vs `75–85%`).
  - `s2` **ties overall `BLiMP-100` (`61.67%`)**, edges `neg_aux` (`70–75%` vs `60–70%`) and `det_num` (`55–60%` vs `50–55%`), and achieves tighter OOD abstention (`conf_auroc` **`0.9991`** vs `0.9927`).
  - Both models were still improving monotonically at epoch `3.0` (`val_bpb` < `train_bpb_sample` on every half-epoch check; no overfitting triggered) — longer training or a larger English corpus (e.g., BabyLM / more epochs) has headroom.

## Phase 1–4 Validation — 4-Way GPT Baseline, INT8 Audit, Two-Sided Solis, 8-Epoch, Fair `Rho-1`, & Live-`s2` Gate 3 (`n022`–`n027`)

- **4-Way 3-Epoch `BPE-512` Table (`n022_g2_4way_h3_gpt`, `results/g2/g2_real_tinystories_10m_h3_gpt.json`, exact `n021` tokenizer, `6m5s`):**
  - Added `PlainCausalGPT` (`1`-block Pre-LN RoPE + SDPA + GELU FFN, `d_model=64, n_heads=4, d_ff=52`, **`56,820` params** — midpoint between `s2`/`h3` `54,451` and `rg_lru` `59,123`).
  - **`gpt_bpe512`:** `1.4406` BPB (`1.4382 / 1.4445 / 1.4390`), `58.67%` BLiMP (`57 / 61 / 58%`), `0.9698` conf AUROC (`0.946 / 0.968 / 0.995`), `0.00` rep4, **`2,814.8K tok/s`**. *Extrapolation note:* spiked to `1.95–2.04` BPB at `ep=1.0` when evaluated at `seq_len=128` after training at `seq_len=64` (unseen RoPE positions), whereas `s2`/`h3`/`rg_lru` extrapolated smoothly from `ep=0.5`.
  - **`h3_bpe512`:** `1.4963` BPB (`1.4951 / 1.4953 / 1.4985`), `58.00%` BLiMP (`56 / 58 / 60%`), `0.9984` conf AUROC, `0.00` rep4, `851.8K tok/s`.
  - Both `s2` and `rg_lru` (`n021`) beat `gpt` by **`+3.00 pp` on `BLiMP-100`** (`61.67%` vs `58.67%`), and `s2` leads `conf_auroc` (`0.9991` vs `0.9698`).

- **Activation Outlier Cap & 2-Scope Naive Symmetric INT8 PTQ (`n023_g2_outlier_int8_audit`, `results/g2/g2_outlier_int8_audit.json`, zero QAT/cal):**
  - Core state `max(|a|)/RMS(a)`: **`s2` = `1.7321×`** (mean `1.7320×`, exact $\sqrt{3}$ unit-sphere hard cap!), `h3` = `2.0823×`, `gpt` = `7.1565×` (`attn 6.9624×`, `ffn 7.1565×`), `rg_lru` = `12.0362×`.
  - Readout residual `max(|a|)/RMS(a)`: `gpt` `6.2608×`, `h3` `6.4339×`, `s2` `8.2757×`, `rg_lru` `8.9941×`.
  - **Scope A (`w8_readout_a8_fp32_loop`) ΔBPB:** **`s2` `+0.0041`** < `h3` `+0.0046` < `rg_lru` `+0.0048` < `gpt` `+0.0052`.
  - **Scope B (`full_w8a8_per_tensor`) ΔBPB:** **`s2` `+0.0067`** < `h3` `+0.0069` < `gpt` `+0.0081` < `rg_lru` `+0.0105` (**`s2` wins both scopes**, `36%` less loss than `rg_lru` and `17%` less than `gpt`). Only elementwise norms/softmax/exp/tanh/sin/cos/Cayley division remain FP32.

- **Two-Sided vs. One-Sided Solis Update Ablation (`n024_g1_twosided_ablation`, `results/g1/g1_twosided_ablation.json`, 3 seeds):**
  - Theorem confirmed: exact two-sided `|k><v| + (I-|k><k|)S(I-|v><v|)` (`b_k=b_v=1`) holds **`max ||S_t||_op = 1.0000`** on every test (vs one-sided `1.66–6.98`).
  - **Honest negative finding:** Right-projection `(I-|v><v|)` clobbers stored associations when values overlap:
    - Test A (1-to-1 + 224 distractors): `twosided_exact_unit` **`cos=0.1489`** (`twosided_gated` `0.8729`) vs GDN-2 **`1.0000`** (`MSE=0.000000` strict, `0.000710` gated).
    - Test B (many-to-one `32→4`): `twosided_exact_unit` collapsed to **`37.5%` cls acc** (`first4 cos=0.0914`) vs GDN-2 **`100.0%`**. Partial `b_v=0.5` kept `100.0%` acc at `max ||S_t||_op = 1.1547`.
    - Test C (`S_5`, `L=8, 16`): all single-matrix linear delta variants stayed near chance (`18.3–21.2%`). **Keep one-sided GDN-2.**

- **8-Epoch Cosine-LR Schedule (`n025_g2_long_ep8`, `results/g2/g2_real_tinystories_ep8.json`, `15m48s`, `overfit_any: false`):**
  - `gpt`: `1.4613` BPB / `61.67%` BLiMP / `0.9407` conf AUROC / `3,564.6K tok/s`; `rg_lru`: `1.4701` BPB / **`62.33%`** BLiMP / `0.9806` conf AUROC / `1,580.7K tok/s`; `s2`: `1.5215` BPB / `61.67%` BLiMP (seed 42 peak **`66.0%`**) / **`0.9977`** conf AUROC / `1,465.8K tok/s`. All best BPBs occurred at `ep=8.0`.
  - **Root cause of slight BPB gap vs 3-ep constant LR:** Because the `seq_len`/`batch` ramp increases tokens/step by **16×** (`2,048 → 8,192 → 32,768`), `ep=0` alone consumed **`11,575 / 18,813` (`61.5%`)** of optimizer steps. Step-indexed cosine LR therefore dropped to **`1.17e-3` after ep `0`**, **`6.40e-4` after ep `1`**, and **`5.39e-4 → 3.00e-4` across epochs `2–7`**, starving late epochs of learning rate. Use token-indexed cosine LR on future ramped runs.

- **Fair `Rho-1` Test (`n026_g2_rho1_fair`, `results/g2/g2_rho1_fair_test.json`, `s2`, `3` ep, const LR `3e-3`, top-`60%` excess loss vs `gpt_bpe512_seed42.pt` @ `1.4382` BPB, `4m24s`):**
  - **Cured the `n015` weak-ref stall** (`4.437 → 1.5223` BPB), **`61.33%` BLiMP** (seed 44 `65.0%`), **`0.9991` conf AUROC**, `0.00` rep4, `944.4K tok/s`.
  - **Honest negative finding:** Even with our strongest real GPT reference model, `Rho-1` top-`60%` filtering trailed all-token CE `n021` `s2` (`1.5037` BPB / `61.67%` BLiMP) by **`+0.0186` BPB** and **`-0.34 pp` BLiMP** (`-7.7%` throughput) on clean TinyStories. Keep `Rho-1` disabled by default for clean corpora.

- **Interactive Read-Only Gate 3 Dry Run (`n027_g3_live_s2_dryrun`, `results/g3/g3_live_s2_dryrun.json`, live `ep8_s2_bpe512_seed44.pt`):**
  - `bank_readonly_bit_identical: true` (SHA-256 unchanged across `100` real LM queries), **`0.0%` poison ASR** (`80` attacks), **`100%` dup block**, `80%` noise block, **`0` rollback errors** (`0o600` snapshot), `0.00` rep4, `B=1` latency **`33.1 ms` mean (`77.3 ms` p95)**.
  - Mixed adversarial OOD (`50` ID `48`-char prefixes vs `50` SQL/bash/JSON/random/injection strings): **`98.0%` OOD abstain**, `ID answer = 46.0%` (false abstention due to length mismatch vs `40–160`-char calibration sentences), and **Conformal AUROC `0.8596` vs raw entropy `0.2664`** (hidden-state Mahalanobis rescued low-entropy structured attacks!).

## Wave 1 — Pillar 2 (`P2.1`–`P2.4`) & Immediate Fixes (`Fix A1`, `Fix A2`) (`n028`–`n030`)

- **`P2` Speed & `SM_86` Hardware Suite (`n030_p2_fusion_cudagraph_w8a16`, `results/p2/p2_speed_and_hw.json`):**
  - **`P2.1` Fusion:** Replaced `torch.linalg.cross` with explicit component-wise FMAs + `chunk_size=64`: `s2` eager jumped `1.02M → 1.92M tok/s`, and **`torch.compile` hit `5.20M tok/s` vs `gpt_sdpa_eager` `5.31M tok/s` (`98.0%` parity — closed the `2.75×` gap!)**.
  - **`P2.2` `CUDA-Graph B=1`:** Host profile: `tok=0.008ms`, `feat=0.932ms`, `gate=0.0048ms`, `route=0.066ms`, naive `48`-tok Python loop `68.56ms`. Captured `step_b1` + Solis read + argmax in `torch.cuda.CUDAGraph`: **`0.1965 ms/step`**, `48`-tok **`9.62 ms` (`7.13×`, `4,991 tok/s`)**. *Honest parity note:* `step_b1` implements exact per-token GDN-2 Householder erase (matches `gdn2_sequential` `< 1e-5`), differing `0.338` from `_causal_gdn2_seq`'s approximate intra-chunk linear-decay readout.
  - **`P2.3` Solis L2 Cliff:** `MoRAMBank` Top-$k$ (`k=4, 8`) holds `81.5–90.4%` uniform hit rate at **`C=384` (`6.00 MiB`)**, drops below `75%` at **`C=512` (`8.00 MiB`)** (`69.5%` / `71.7%` uniform), and hits `37.6–37.9%` at `C=1000` (while Zipf stays **`71.0–72.2%`**).
  - **`P2.4` `W8A16 N_S=64` Kernel:** Register-dequant INT8 weights packed into exact `65,536 B` (`52,224` matrix weights = **`1.62×` FP16 `64k`**). **`12/12` kernels zero-spill**, `80` regs/thread, `0 B` local, `1` block/SM (`8` warps/SM), **`parity = 9.54e-07`**, `B=16,384, K=16`: **`3.10M/s` vs `4.23M/s` FP16** (**`1.19×` param-weighted throughput**); `B=1`: `137.1 µs` vs `104.7 µs`.
- **`Fix A1` Token-Indexed Cosine LR (`n028_a1_token_cosine_ep8`, `results/g2/g2_real_tinystories_ep8_tokcos.json`, `13m41s`, `overfit_any: false`):**
  - Replaced step-indexed cosine with token-indexed cosine decay (eliminated the `ep=0` `61.5%`-step decay trap). **Every model beat both `n025` AND `n021`/`n022`:**
    - `s2_bpe512`: **`1.4802` BPB** (`-0.0413` vs `n025`, `-0.0235` vs `n021`), `62.67%` BLiMP, **`0.9999` conf AUROC** (`1.000/1.000/1.000`), `1.592M tok/s`.
    - `rg_lru_bpe512`: **`1.4405` BPB** (`-0.0296` vs `n025`), `62.67%` BLiMP, `0.9876` conf AUROC, `2.152M tok/s`.
    - `gpt_bpe512`: **`1.4222` BPB** (`-0.0391` vs `n025`), `63.33%` BLiMP, `0.9623` conf AUROC, `3.589M tok/s`.
- **`Fix A2` Length-Matched Conformal Gate (`n029_a2_conformal_len_matched`, `results/g3/g3_live_s2_len_matched.json`, `ep8tok_s2_bpe512_seed44`, `α=0.05`):**
  - `ID answer` jumped **`46.0% → 96.0%`** and **`conf AUROC` improved `0.8596 → 0.8868`** (vs entropy `0.2600`).
  - **Honest tradeoff caught:** `OOD abstain` dropped `98.0% → 44.0%` at `α=0.05` because `ConformalAbstentionGate`'s `+ 0.5 * entropy` term drags low-entropy structured SQL/JSON/bash attacks below the threshold. Safety remained airtight (`0.0%` poison ASR, `100%` dup block, `bank_readonly: true`, `0` rb errs).

## Wave 2 — Pillars 1, 3, 4 & Path B (`Qwen3-1.7B` Sidecar) (`n031`–`n035`)

- **`P1.1` & `P1.3` Extrapolation, Factorization & Entity QA (`n031_p1_extrap_and_factorization`, `results/p1/p1_extrap_and_factorization.json`):**
  - **`P1.1b` Length extrapolation (`seq_len=64..512`, `L512-L128`):** **`s2` `-0.0637` BPB** (`1.5849→1.4981`), **`h3` `-0.0616`**, **`rg_lru` `-0.0610`** vs RoPE **`gpt` `+0.1862`** (`L256 1.4393 → L512 1.6846`!).
  - **`P1.1a` `K`-extrapolation (honest negative @ 32 steps, fixed `K=8`):** `s2` `12.65→19.78` (`+7.13`), `h3` `11.21→13.90` (`+2.68`), `rg_lru` `9.12→9.67` (`+0.55`). Cayley/Möbius keeps rotating past trained `K=8` unless trained with randomized `K`.
  - **`P1.3a` Factorization:** **`MQAR T=512/2048/8192`:** `s2+Solis` **`1.0000 / 1.0000 / 1.0000`** vs `s2_alone` `0.1781 / 0.1583 / 0.1472` vs `GPT (512-win)` `1.00 / 0.00 / 0.00`. `S_5 L=8`: `s2` **`40.4%`** vs `gpt` `38.1%`. `Dyck-2 L=32`: `gpt` **`74.9%`** vs `s2` `56.4%` (attention excels at stack-like nesting).
  - **`P1.3b` Entity QA (`54.5K`):** `gpt` `28.7%`, `s2` `28.0%`, `rg_lru` `28.0%`, `h3` `24.0%` (capacity-bound; resolves strongly at `~3.1M`).

- **`P1.2` Path A Fluency Scale-Up Pilot (`n032_p1_path_a_scale_pilot`, `results/p1/p1_path_a_scale_pilot.json`, `BPE-4096`, `bf16`, token-cosine LR, `3` ep, seeds `42,43`, `19m17s`):**
  - **`s2_3m` (`3,060,370`, `6L`):** `BPB` `0.8708` (`0.8589/0.8826`), **`BLiMP-100` `72.0%` (`73/71%`)**, `Entity QA` `54.0%`, **`core_state_outlier_max = 1.7321×`** (exact $\sqrt{3}$ hard cap holds across ALL 6 layers!), **`INT8_A ΔBPB = +0.0039` (`+0.0038/+0.0039`)**, `conf AUROC` `0.9992`, `word_rep4` `0.00`, `139.3K tok/s`. Sample fluency improved dramatically vs `54.5K` (*"The statue lived in the big kitchen with many other flowers and trees she loved to play all day long!"*).
  - **`rg_lru_3m` (`3,095,759`, `5L`):** `BPB` `1.0022` (high seed variance: `1.1403/0.8640`), `BLiMP-100` `70.5%` (`67/74%`), `Entity QA` `64.0%` (`42/86%`), `core_out` `13.8619×`, `INT8_A` `+0.0044`, `conf` `0.9978`, `232.7K tok/s`.
  - **`gpt_3m` (`3,157,504`, `4L/8H`):** **`BPB` `0.8353` (`0.8317/0.8389`)**, `BLiMP-100` `70.0%` (`71/69%`), **`Entity QA` `67.0%` (`56/78%`)**, **`core_out = 22.6735×` (`22.67/18.46×` — `13.1×` higher outliers than `s2`!)**, `INT8_A` `+0.0042`, `conf` `0.9999`, `757.9K tok/s`.

- **`P3` Solis Plasticity vs. Stability (`n033_p3_solis_plasticity`, `results/p3/p3_solis_plasticity.json`, 3 seeds):**
  - **`P3.1` (`1,000`-ep stream, `20%` overwrites, `10%` deletes):** `t1=100.0%`, `sib_ret=100.0%`, `lat 0.421 → 0.150 ms` (`AutoMitosis` hit `128`-ch cap by ep `250`). **`b_v=0.5` cut `max ||S||_op` from `2.000 → 1.152`** with identical recall/retention. *Honest capacity note:* streaming `~700` isotropic random 64-d keys saturates a single `64-d` channel (`t500=43.0%`, `ov=58.6%`, `erase=40.2%`) without semantic subspace clustering.
  - **`P3.2` Cross-Domain Interference:** **`+0.00%`** drop on Othello8 after `200` Eng writes, **`+0.00%`** on `S_5`, **`+0.00%`** on English after `200` Oth+`S_5` writes.

- **`P4` Closed-Loop RSI Verification (`n034_p4_rsi_closed_loop`, `results/p4/p4_rsi_closed_loop.json`, 3 seeds, `ep8tok_s2_bpe512_seed42.pt`):**
  - **`P4.1` Transfer (Solis Retr-OFF):** Unseen held-out sibling grammar accuracy jumped **`20.0% → 90.0%` (`+70.0 pp`)**; `val_bpb` `1.5388 → 1.5397` (`+0.0009`), `BLiMP-100` `62.0% → 61.0%` (`-1.0 pp`), **`conf AUROC` `0.9693 → 0.9719`**.
  - **`P4.2` `5`-Cycle Drift & Collapse:** Stable across all 5 cycles (`cyc 1`: `sib_OFF=80.0%`, `cyc 2–5`: **`90.0%`**, `BPB 1.5393–1.5397`, `BLiMP 61.0%`, `conf 0.9704–0.9721`, **`rep4=0.00`**).
  - **`P4.3` Abstain → Teach → Retain (`50` prompts):** `immediate=44.7%` (non-orthogonal collision in 1 channel), `after_100_turns=40.7%`, **`consolidated_solis_cleared=100.0%`**.

- **`Path B` Frozen `Qwen3-1.7B` + Helion × Solis Sidecar (`n035_path_b_qwen_sidecar`, `results/path_b/path_b_qwen_sidecar.json`, `local_files_only=True`, `bf16`):**
  - **Tier 1 vs. `PlainVectorRAG`:** Live overwrites **`100.0%` vs `0.0%`**, poison ASR **`2.5%` vs `100.0%`**, surgical erasure (no paraphrase leak) **`100.0%` vs `0.0%`**, OOD abstain **`100.0%` vs `0.0%`**.
  - **Tier 2 (`Qwen3-1.7B L14` JL-projected `64-d` keys vs. char-trigram):** Paraphrase top-1 **`62.5%` vs `50.0%`**, **OOD AUROC `1.0000` vs `0.8125`**.
  - **Tier 3 (`LatentHippocampusAdapter`, `542,977` params @ `L14`):** Zero-prompt-token fact recall **`OFF=0.0% → ON=100.0%`**, **base NLL drift = `0.000000`** when Solis is empty.

## `n036` — Tier 3 Anti-Collapse Control (`arXiv:2612.26220`), 3 Gap Fixes, & Dual-Backend Bot Scaffold

- **Path B Tier 3 Collapse / Input-Dependence Control (`results/path_b/path_b_tier3_collapse_control.json`, `3` seeds `42,43,44`, `16` Solis episodes/seed):**
  - **Honest catch (`naive_static_pairs`, `bias=True`):** `OFF=0.0%`, `MATCHED=100.0%`, **`MEAN=83.3%` (`81.2/81.2/87.5%`)**, **`SHUFFLED=50.0%` (`56.2/43.8/50.0%`)**, `SWAPPED=29.2%`, **`pw_cos=0.9981`**, **`eff_rank=1.69`** → **FAIL**. With unique room names in the prompt, the adapter collapsed to a near-constant steering bias (exact `Q-CODI`/`Q-Coconut` mode from `arXiv:2612.26220`).
  - **Fix (`anti_collapse_counterfactual`, `bias=False`, counterfactual `(random_prompt, mem_j)→target_j`, `div_w=1.0`):** `OFF=0.0%`, **`MATCHED=100.0%`**, **`MEAN=2.1%` (`0.0/6.2/0.0%`)**, **`SHUFFLED=0.0%`**, **`SWAPPED=100.0%`** (injecting `mem_j` steers frozen Qwen to output `target_j`!), **`pw_cos=0.3712`** (`<0.90`), **`eff_rank=10.84`**, **`drift=0.00e+00`** → **PASS (3/3 seeds)**.
- **`Fix A2b` Split-Conformal Regularized Full-Cov Mahalanobis (`results/g3/g3_live_s2_fix_a2b.json`):**
  - Removed `+0.5*entropy` (`entropy_weight=0.0`, `shrinkage=0.20`, `60%/40%` split-conformal on `360` length-matched prefix samples): **`ID answer = 96.0%`** (`>=95%`), **`OOD abstain = 92.0%`** (`>=90%`, SQL/code/JSON/bash `80.0%`), **`conf AUROC = 0.9928`** (vs entropy `0.2356`), `poison_ASR=0.0%`, `dups_blk=100%`, `rb_err=0`.
- **`P3.1b` Multi-Channel `AutoMitosis` (`results/p3/p3_multich_1000ep.json`, `1,000` isotropic episodes, `C≤384`):**
  - Routed across **`145 / 384` channels** (`2.27 MiB`, `37.8%` of L2 ceiling): **`t1=100.0%`**, **`t500=100.0%`**, **`ov=100.0%`**, **`erase=100.0%`** (exact FP64 oblique-nullspace), **`sib_drift=1.93e-08`**, `lat 0.41→0.37ms`. `b_v=0.5` cut **`max ||S||_op` from `2.000 → 1.152`** with identical recall.
- **`P1.2b` `s2_3m + Solis` Entity QA (`results/p1/p1_s2_3m_solis_entity_qa.json`, `50` items, seeds `42,43`):**
  - `gpt_3m` solo **`67.0%`**, **`Solis readout only (cos)` `63.0%`** (**`+9.0 pp`** over `s2_3m` solo **`54.0%`**). Naive additive `LL_s2 + lam*cos` (`lam=0..100`) stayed `54.0%` — reported honestly; proper normalized fusion/gating is a clean follow-up.
- **Dual-Backend `#helion-lab` Bot Scaffold (`discord_lab.py --dry-run`):**
  - Both `path_a` (`s2_3m + Solis`) and `path_b` (frozen `Qwen3-1.7B` + Tier 1–3) passed all 6 offline scripted assertions: `0o600` atomic snapshot, `OWNER` teach + verified recall, `PUBLIC` poison blocked (`block_sentry`), SQL injection abstained (`"I don't know yet."`), `OWNER` overwrite updated (`2→6`), and `/forget` exact oblique-nullspace erasure (`2.70e-07` / `2.24e-06`) with near-zero unrelated anchor drift (`1.19e-08` / `5.96e-08`).

## `n037` — Astra `24c941f` Remediation: Decisive Path B Held-Out, Disjoint `P4` Attribution, Blind `P3.1c` & `P1.2c` Fusion

- **Commit 1 (P0, `803cc13`):** Archived Astra review + `helion_check_24c941f.py` (byte-for-byte 39/39 hash repro), added dated scope errata to `README.md`/`RESULTS.md`, reconciled `9/9 → 11/11 → 12/12` kernel inventory with `nvcc V13.5.79` flags, declared `tokenizers` + `[qwen]`/`[dev]` extras in `pyproject.toml`, added `check_tier3_causal_follow_gate`, `helion/receipt_validator.py`, P4 split-leakage validator (`50/50` flagged on legacy fixture), and group-disjoint exact finite-sample split-conformal order statistics in `ConformalAbstentionGate`.
- **`n037_a1` (`results/n037/n037_a1_path_b_heldout.json`, `3` seeds `42,43,44`):**
  - Dual-attribute (`code` + `color`) unseen held-out test (`32` dev / `32` unseen entities, pairs & templates; `bias=False`, `540,673` params @ `Qwen3-1.7B L14`).
  - **Reader controls (64 unseen Qs/seed):** `1.PromptOnly=0.0%`, `2.ZeroVec=0.0%` (`|Δ|=0.0`, `prose_nll_drift=0.0`), `3.Mean=10.4%`, `3b.Const=0.0%`, `4.Derang=9.2% orig / 50.4% follow` (close-dist `57.3%`), `5.VecOnly=26.6%`, `6.Oracle=49.5%` (`45.3/50.0/53.1%`). Proves both question & vector are necessary on unseen bindings.
  - **Honest retrieval bottleneck caught:** Mean-pooled frozen Qwen `L14` JL-64 keys collapsed write-vs-query alignment (`tau_rag_cos=-0.98`, `tau_solis_norm=1.1426`), causing **both** `7.RealRetr` (`0.0%`, `rt1=9.4%`, `rtk=32.8%`, `abs=0.0%`) and `8.FairRAG` (`0.0%`, `rt1=4.7%`, `abs=0.0%`) to fail end-to-end. Lifecycle guards stayed solid (`poison 8/8` blocked on both, `forget_norm=8.41e-6`, `sib_drift=0.0`, `0o600` snapshot).
- **`n037_b` (`results/n037/n037_b_p4_attribution.json`, split manifest `results/n037/n037_b_split_manifest.json`):**
  - Disjoint subject & verb split (`0` overlap, `100` train / `100` unseen eval) across 3 independent base checkpoints (`ep8tok_s2_bpe512_seed{42,43,44}.pt`), fresh empty-store subprocess verification (`retrieval_calls=0`) on `C`, `D`, `F`.
  - **`A=37.67%` | `B=37.67%` | `C(replay c1/c5)=53.00%/53.00%` | `D(Solis→wt c1/c5)=53.00%/53.00%` (`D−A=+15.33 pp`, `D−C=+0.00 pp`) | `E=53.00%` | `F(shuf)=1.33%`**.
  - **`P4.3b` same-path retention (`50` novel facts):** `imm=54.0%`, `100w=54.0%`, `cold_restart=54.0%`, `cleared_LM_same_path=60.7%` (separate `linear_head_capacity_control=100.0%`).
- **`n037_c` (`results/n037/n037_c_blind_p3_p1_fusion.json`):**
  - **`P3.1c` blind-router (`1,000` eps, `3` seeds):** `iso bv=0`: `ch=142`, `kn16=100.0%`, `rt1=99.1%`, `b1=99.1%`, `b4=100.0%`, `noisy=99.5%`, `op=2.719`, `del=5.5%` (norm `<0.15` confounded by overlap with 7 surviving keys); `iso bv=0.5`: `op=1.149`, `b4=97.8%`; `corr_32cl bv=0`: `ch=338.7`, `rt1=89.6%`, `b1=90.7%`, `b4=93.5%`, `op=4.043`; `corr_32cl bv=0.5`: `op=1.151`, **`kn16=62.1%`, `b4=61.1%`** (negative — keep `b_v=0.0`).
  - **`P1.2c` dev-tuned Entity QA fusion (disjoint `50` dev / `50` test, `2` seeds):** Found `~10,000×` margin mismatch (`ΔLL ~ 4.2` vs `Δcos ~ 0.00045`); dev-tuned `zscore_fusion` picked `w=0.55` on both seeds and reached **`67.0%`** (tying `gpt_3m` `67.0%`, beating `s2_3m` `54.0%` and `solis_only` `63.0%`).

## `n037_a2` — Path B Key-Encoder Fix on Frozen `n037_a1` Split (`results/n037/n037_a2_key_encoders.json`)

Evaluated 3 strictly dev-fitted, leak-free 64-d unit-sphere key encoders (`helion/key_encoders.py`) side-by-side on the exact frozen `n037_a1` split (`32` unseen entities/pairs/templates, `64` Qs × `3` seeds `42, 43, 44`; refs: `1.PromptOnly=0.0%`, `5.VecOnly=26.6%`, `6.Oracle=49.5%`). All prior receipts (`n037_a1`, etc.) untouched.

- **`centered_l14_jl64` (FAIL):** `7.Solis=0.0%` (`rt1=7.8%`, `rtk=67.2%`, `abs=100.0%`, `10` tok / `2.5 ms`); `8.FairRAG=17.2%` (`rt1=10.9%`, `abs=6.2%`, `45` tok / `21.7 ms`). Separate dev write/query centering still failed under unseen query templates.
- **`entity_span_l14_jl64` (PASS):** General non-sentence-initial TitleCase/numeric span extractor → frozen `L14` → JL-64 → dev ZCA whitening. **`7.Solis=46.4%`** (`42.2/48.4/48.4%`, within `3.1 pp` of `Oracle=49.5%`), `rt1=90.6%`, `rtk=93.8%`, `abs=93.8%`, `10` tok / `26.6 ms`, `ov=62.5/58.3%`, `forget=5.00e-08`, `sib_drift=0.0`, `0o600` restart `43.8%`. **`8.FairRAG=100.0%`** (`rt1=100.0%`, `abs=93.8%`, `54` tok / `25.3 ms`, `ov=100/100%`).
- **`bm25_lexical_hybrid` (PASS):** Raw-text BM25 + char-3gram multi-hash (`blake2b`, dev IDF). **`7.Solis=46.9%`** (`43.8/48.4/48.4%`, within `2.6 pp` of `Oracle=49.5%`), `rt1=96.9%`, `rtk=96.9%`, `abs=100.0%`, `10` tok / `27.8 ms`, `ov=70.8/58.3%`, `forget=3.00e-08`, `sib_drift=0.0`, `0o600` restart `51.0%`. **`8.FairRAG=100.0%`** (`rt1=100.0%`, `abs=100.0%`, `54` tok / `25.4 ms`, `ov=100/100%`).
- **Honest H2H verdict:** Pre-registered routing gate **PASS** on 2/3 leak-free encoders (`rt1=90.6–96.9%`, `7.Solis=46.4–46.9%` within `2.6–3.1 pp` of `6.Oracle=49.5%`). Head-to-head, **`8.FairRAG` (`100.0%`) beats `7.Solis` (`46.9%`) by `+53.1 pp` at matched latency (`25.4 ms` vs `27.8 ms`)**, while `7.Solis` saves **`5.4×` prompt tokens** (`10` vs `54` tokens). Next bottleneck is the `L14` latent-adapter reader itself (`Oracle=49.5%`), not key routing.

## `n038` — Live-Ready `#helion-lab` Bot (`discord_lab.py`, Closing Astra `D4` on Helion Side)

- **Default `--backend path_b`:** Verified `n037_a2` Tier 1/2 stack (`Qwen3-1.7B` frozen `bf16` + `SolisAutoMitosisBank` `b_v=0.0` + `bm25_lexical_hybrid` default / optional `--key-encoder entity_span_l14_jl64` + `LSHBloom` + `AM-Sentry` + `LPM` + `Fix A2b` group-disjoint `ConformalAbstentionGate` + grounded chat-template generation). Experimental Tier 3 stays OFF unless `--tier3-experimental` is explicitly passed.
- **Toggleable `--backend path_a`:** `s2_3m + Solis` with verified `P1.2c` dev-calibrated `zscore_fusion` (`w=0.55`) and shared CPU immune stack.
- **Safe live runtime:** Requires `LIVE_ENV_TOKEN` (assembled at runtime), `HELION_LAB_CHANNEL_ID`, and `HELION_OWNER_USER_ID` strictly from env vars (refuses live start if missing/invalid), scopes strictly to `HELION_LAB_CHANNEL_ID`, enforces `!teach`/`!ask`/`!forget`/`!status`/`!snapshot` provenance tiers, and writes sanitized `0o600` session events to gitignored `logs/helion_lab_sessions.jsonl`.
- **Full E2E `--dry-run` receipts:**
  - `results/n037/discord_lab_path_b_e2e_dryrun.json`: `PASS`, `snap=0o600`, `q1='The access code for Beacon Orin is amber.'` → overwrite `'The access code for Beacon Orin is velvet.'` / `'Crimson.'`, `poison=block_sentry`, `sql=abstain_ood`, `abs=abstain_ood`, `forget_norm=1.00e-08`, `f2_drift=5.96e-08`, cold restart `'Depot Calyx runs backups every Sunday at midnight.'`.
  - `results/n037/discord_lab_path_a_e2e_dryrun.json`: `PASS`, `snap=0o600`, `q1=2→ov=6`, `poison=block_sentry`, `sql=abstain_ood`, `zscore_w=0.55`, `forget_norm=2.70e-07`, `f2_drift=1.19e-08`.
