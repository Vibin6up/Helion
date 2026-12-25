# Helion

**Fused SMEM-Resident Looped Spinor Core & Solis Mitotic Growth** (targeting NVIDIA RTX 3090 / `SM_86`).

Helion pins a tiny (`32 KiB` or `64 KiB`) Zero-RMSNorm looped spinor core in L1/Shared Memory so `K` reasoning iterations execute purely in registers without L2 or GDDR6X round-trips during the inner loop. Companion horizontal growth (`Solis AutoMitosis` L2 bank) attaches in Milestone 2 (`F2`).

## Architecture (`F1` Kernel Pair)

All three variants share identical packed byte budgets (`32,768 B` or `65,536 B`, `fp16` weights, `fp32` inner-loop accumulation):

- **`s2` (Cayley-LLG, Zero-RMSNorm):** Exact unit-sphere `S²` Cayley step (`zero sqrt`, `zero rsqrt`).
- **`h3` (Poincaré Ball, Zero-RMSNorm):** Bounded tangent update + gyrovector Möbius addition + `SO(3)` Cayley rotation (`zero sqrt`, `zero rsqrt`).
- **`real` (Control):** Equally fused persistent-SMEM Real-Vector Looped Residual + SiLU + `RMSNorm`.

Every kernel includes register-level adaptive halting (`__shfl_xor_sync` squared velocity `v_k < eps_halt`).

## Reproducing Milestone 1 (`F1`)

```bash
export CUDA_HOME=/usr/local/cuda
export PATH=/usr/local/cuda/bin:$PATH

# 1. Hardware baseline
python3 -m helion.telemetry

# 2. Verify parity, manifold invariants, adaptive halting, and 0-spill ptxas
python3 -m unittest tests/test_f1_kernels.py -v

# 3. Residency, throughput, and NVML joule microbenchmark
python3 benchmarks/f1_residency_bench.py

# 4. Three-seed F1 starter shootout (S_5 composition, graph reachability, 6x6 Othello)
python3 benchmarks/f1_tasks.py
```

### Hardware Profiler Note (`ncu`)

If `/proc/driver/nvidia/params` has `RmProfilingAdminOnly: 1`, run the Nsight Compute check with elevated privileges:

```bash
sudo /usr/local/cuda/bin/ncu --metrics lts__t_bytes.sum,dram__bytes.sum --csv \
  python3 /home/superman66c/Helion/benchmarks/f1_ncu_target.py --variant s2 --tier 32k --K 16
```

Unmeasured counter fields are recorded explicitly as `null` in JSON ledgers and `experiments/dag.jsonl`.
