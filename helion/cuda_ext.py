"""Build & load standalone CUDA shared library for Helion F1/F2 kernels via ctypes.

Compiling as a pure CUDA C++ shared library (no Python.h / pybind11 dependency)
gives sub-second builds, exact ptxas -v spill logging, and minimal dispatch overhead.
"""

from __future__ import annotations

import ctypes
import re
import subprocess
from pathlib import Path
from typing import Any

import torch

from helion.packing import MITOTIC_CHANNEL_BYTES, TIER_SPECS, Tier, Variant

_VARIANT_IDS: dict[Variant, int] = {"s2": 0, "h3": 1, "real": 2, "dyt": 3}
_REPO_ROOT = Path(__file__).resolve().parent.parent
_CSRC_DIR = Path(__file__).resolve().parent / "csrc"
_BUILD_DIR = _CSRC_DIR / "_build"
_SO_PATH = _BUILD_DIR / "libhelion_f1.so"
_SRC_PATH = _CSRC_DIR / "helion_f1_kernels.cu"
_PTXAS_LOG_PATH = _BUILD_DIR / "ptxas_build.log"
_PTXAS_LOG_REL = "helion/csrc/_build/ptxas_build.log"

_LIB_CACHE: ctypes.CDLL | None = None
_PTXAS_CACHE: dict[str, Any] | None = None


def _parse_ptxas_log(output: str) -> dict[str, Any]:
    kernels: list[dict[str, Any]] = []
    cur_name: str | None = None
    for line in output.splitlines():
        m_fn = re.search(r"Compiling entry function '([^']+)'", line)
        if m_fn:
            cur_name = m_fn.group(1)
            continue
        m_reg = re.search(
            r"Used (\d+) registers(?:,\s*(\d+) bytes cumulative stack size)?.*?(\d+) bytes cmem\[0\]",
            line,
        )
        m_spill = re.search(r"(\d+) bytes spill stores,\s*(\d+) bytes spill loads", line)
        if cur_name and (m_reg or m_spill):
            entry = next((k for k in kernels if k["symbol"] == cur_name), None)
            if entry is None:
                entry = {
                    "symbol": cur_name,
                    "registers": None,
                    "spill_stores": 0,
                    "spill_loads": 0,
                    "stack_bytes": 0,
                }
                kernels.append(entry)
            if m_reg:
                entry["registers"] = int(m_reg.group(1))
                entry["stack_bytes"] = int(m_reg.group(2)) if m_reg.group(2) else 0
            if m_spill:
                entry["spill_stores"] = int(m_spill.group(1))
                entry["spill_loads"] = int(m_spill.group(2))

    v_map = {"0": "s2", "1": "h3", "2": "real", "3": "dyt"}
    for k in kernels:
        sym = k["symbol"]
        if "helion_f1_w8a16_s2_kernel" in sym:
            k["family"] = "f1_w8a16"
            k["tier"] = "64k_w8a16"
            k["smem_bytes"] = 65536
            k["n_spinors"] = 64
            k["block_warps"] = 8
            k["variant"] = "s2"
        elif "helion_f2_mitotic_kernel" in sym:
            k["family"] = "f2_mitotic"
            k["tier"] = "48k_mitotic"
            k["smem_bytes"] = 49152
            k["n_spinors"] = 32
            k["block_warps"] = 4
            m = re.search(r"ILi(\d+)EE", sym)
            if m:
                k["variant"] = v_map.get(m.group(1), m.group(1))
        else:
            k["family"] = "f1"
            m = re.search(r"ILi(\d+)ELi(\d+)ELi(\d+)ELb(\d+)ELi(\d+)ELi(\d+)ELi(\d+)E", sym)
            if m:
                k["n_spinors"] = int(m.group(1))
                k["smem_bytes"] = int(m.group(5))
                k["tier"] = "32k" if int(m.group(5)) == 32768 else "64k"
                k["variant"] = v_map.get(m.group(6), m.group(6))
                k["block_warps"] = int(m.group(7))

    return {
        "log_path": _PTXAS_LOG_REL,
        "kernels": kernels,
        "any_spill": any((k["spill_stores"] > 0 or k["spill_loads"] > 0) for k in kernels),
    }


def _build_so(force: bool = False) -> dict[str, Any]:
    global _PTXAS_CACHE, _LIB_CACHE
    _BUILD_DIR.mkdir(parents=True, exist_ok=True)
    need_build = (
        force
        or not _SO_PATH.exists()
        or not _PTXAS_LOG_PATH.exists()
        or _SRC_PATH.stat().st_mtime > _SO_PATH.stat().st_mtime
    )
    if not need_build and _PTXAS_CACHE is not None:
        return _PTXAS_CACHE
    if not need_build and _PTXAS_LOG_PATH.exists():
        parsed = _parse_ptxas_log(_PTXAS_LOG_PATH.read_text(encoding="utf-8"))
        parsed["returncode"] = 0
        _PTXAS_CACHE = parsed
        return parsed

    nvcc = "/usr/local/cuda/bin/nvcc"
    cmd = [
        nvcc,
        "-shared",
        str(_SRC_PATH),
        "-o",
        str(_SO_PATH),
        "-O3",
        "-arch=sm_86",
        "--use_fast_math",
        "-Xptxas=-v",
        "--allow-unsupported-compiler",
        "-std=c++17",
        "-Xcompiler",
        "-fPIC",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    combined = (proc.stdout + "\n" + proc.stderr).strip()
    _PTXAS_LOG_PATH.write_text(combined + "\n", encoding="utf-8")
    if proc.returncode != 0:
        raise RuntimeError(f"nvcc build failed (rc={proc.returncode}):\n{combined}")
    _LIB_CACHE = None
    parsed = _parse_ptxas_log(combined)
    parsed["returncode"] = 0
    _PTXAS_CACHE = parsed
    return parsed


def get_f1_extension() -> ctypes.CDLL:
    global _LIB_CACHE
    _build_so(force=False)
    if _LIB_CACHE is not None:
        return _LIB_CACHE
    lib = ctypes.CDLL(str(_SO_PATH))
    lib.helion_f1_launch.argtypes = [
        ctypes.c_void_p,  # packed_ptr
        ctypes.c_void_p,  # x_ptr
        ctypes.c_void_p,  # y_ptr
        ctypes.c_void_p,  # steps_ptr
        ctypes.c_void_p,  # v_ptr
        ctypes.c_int,     # variant
        ctypes.c_int,     # tier_bytes
        ctypes.c_int,     # B
        ctypes.c_int,     # K_max
        ctypes.c_float,   # dt
        ctypes.c_float,   # eps_halt
        ctypes.c_void_p,  # stream
    ]
    lib.helion_f1_launch.restype = ctypes.c_int

    lib.helion_f2_mitotic_launch.argtypes = [
        ctypes.c_void_p,  # core_ptr
        ctypes.c_void_p,  # bank_ptr
        ctypes.c_int,     # channel_id
        ctypes.c_void_p,  # x_ptr
        ctypes.c_void_p,  # k_ptr
        ctypes.c_float,   # mitosis_gain
        ctypes.c_void_p,  # y_ptr
        ctypes.c_void_p,  # steps_ptr
        ctypes.c_void_p,  # v_ptr
        ctypes.c_int,     # variant
        ctypes.c_int,     # B
        ctypes.c_int,     # K_max
        ctypes.c_float,   # dt
        ctypes.c_float,   # eps_halt
        ctypes.c_void_p,  # stream
    ]
    lib.helion_f2_mitotic_launch.restype = ctypes.c_int

    lib.helion_query_kernel_attrs.argtypes = [
        ctypes.c_int,                    # family (0=f1, 1=f2_mitotic)
        ctypes.c_int,                    # variant
        ctypes.c_int,                    # tier_bytes
        ctypes.POINTER(ctypes.c_int),    # out_regs
        ctypes.POINTER(ctypes.c_int),    # out_static_smem
        ctypes.POINTER(ctypes.c_int),    # out_local_bytes
        ctypes.POINTER(ctypes.c_int),    # out_max_blocks_per_sm
        ctypes.POINTER(ctypes.c_int),    # out_block_threads
    ]
    lib.helion_query_kernel_attrs.restype = ctypes.c_int

    lib.helion_f1_w8a16_launch.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_void_p,
    ]
    lib.helion_f1_w8a16_launch.restype = ctypes.c_int

    lib.helion_query_w8a16_attrs.argtypes = [
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.helion_query_w8a16_attrs.restype = ctypes.c_int

    lib.helion_cuda_error_string.argtypes = [ctypes.c_int]
    lib.helion_cuda_error_string.restype = ctypes.c_char_p
    _LIB_CACHE = lib
    return lib


def query_kernel_attrs(family: str, variant: Variant, tier_bytes: int) -> dict[str, Any]:
    """Query SM_86 runtime attributes and occupancy via cudaFuncGetAttributes."""
    fam_id = 0 if family == "f1" else 1
    lib = get_f1_extension()
    regs = ctypes.c_int()
    static_smem = ctypes.c_int()
    local_bytes = ctypes.c_int()
    max_blocks = ctypes.c_int()
    block_threads = ctypes.c_int()
    rc = lib.helion_query_kernel_attrs(
        fam_id,
        _VARIANT_IDS[variant],
        int(tier_bytes),
        ctypes.byref(regs),
        ctypes.byref(static_smem),
        ctypes.byref(local_bytes),
        ctypes.byref(max_blocks),
        ctypes.byref(block_threads),
    )
    if rc != 0:
        err = lib.helion_cuda_error_string(rc)
        msg = err.decode("utf-8", errors="replace") if err else f"code={rc}"
        raise RuntimeError(f"helion_query_kernel_attrs failed ({rc}): {msg}")
    active_warps = max_blocks.value * (block_threads.value // 32)
    return {
        "family": family,
        "variant": variant,
        "dynamic_smem_bytes": int(tier_bytes),
        "static_smem_bytes": static_smem.value,
        "total_smem_bytes": static_smem.value + int(tier_bytes),
        "registers_per_thread": regs.value,
        "local_bytes_per_thread": local_bytes.value,
        "block_threads": block_threads.value,
        "max_blocks_per_sm": max_blocks.value,
        "active_warps_per_sm": active_warps,
        "occupancy_pct_of_48_warps": round((active_warps / 48.0) * 100.0, 2),
    }


def capture_ptxas_report(force_rebuild: bool = False) -> dict[str, Any]:
    return _build_so(force=force_rebuild)


def f1_forward(
    packed_weights: torch.Tensor,
    x_in: torch.Tensor,
    variant: Variant,
    tier: Tier,
    k_max: int = 8,
    dt: float = 0.25,
    eps_halt: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Invoke the fused persistent-SMEM F1 kernel."""
    spec = TIER_SPECS[tier]
    if not packed_weights.is_cuda or packed_weights.dtype != torch.uint8 or not packed_weights.is_contiguous():
        raise ValueError("packed_weights must be contiguous CUDA uint8 tensor")
    if packed_weights.numel() != spec.smem_bytes:
        raise ValueError(f"Expected {spec.smem_bytes} bytes, got {packed_weights.numel()}")
    if not x_in.is_cuda or x_in.dtype != torch.float32 or x_in.ndim != 2 or x_in.shape[1] != spec.d_in:
        raise ValueError(f"x_in must be CUDA float32 [B, {spec.d_in}]")

    x_c = x_in.contiguous()
    b_sz = int(x_c.shape[0])
    y_out = torch.empty((b_sz, spec.d_out), dtype=torch.float32, device=x_c.device)
    steps_out = torch.empty((b_sz,), dtype=torch.int32, device=x_c.device)
    v_final = torch.empty((b_sz,), dtype=torch.float32, device=x_c.device)

    lib = get_f1_extension()
    stream_ptr = torch.cuda.current_stream(x_c.device).cuda_stream
    rc = lib.helion_f1_launch(
        ctypes.c_void_p(packed_weights.data_ptr()),
        ctypes.c_void_p(x_c.data_ptr()),
        ctypes.c_void_p(y_out.data_ptr()),
        ctypes.c_void_p(steps_out.data_ptr()),
        ctypes.c_void_p(v_final.data_ptr()),
        _VARIANT_IDS[variant],
        spec.smem_bytes,
        b_sz,
        int(k_max),
        float(dt),
        float(eps_halt),
        ctypes.c_void_p(stream_ptr),
    )
    if rc != 0:
        err = lib.helion_cuda_error_string(rc)
        msg = err.decode("utf-8", errors="replace") if err else f"code={rc}"
        raise RuntimeError(f"helion_f1_launch failed ({rc}): {msg}")
    return y_out, steps_out, v_final


def f2_mitotic_forward(
    packed_core: torch.Tensor,
    bank_u8: torch.Tensor,
    channel_id: int,
    x_in: torch.Tensor,
    k_key: torch.Tensor | None = None,
    variant: Variant = "s2",
    k_max: int = 8,
    dt: float = 0.25,
    eps_halt: float = 0.0,
    mitosis_gain: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Invoke the fused 48 KiB (32 KiB Core + 16 KiB Active Mitotic Channel) F2 kernel."""
    if not packed_core.is_cuda or packed_core.dtype != torch.uint8 or packed_core.numel() != 32768:
        raise ValueError("packed_core must be contiguous CUDA uint8[32768]")
    if not bank_u8.is_cuda or bank_u8.dtype != torch.uint8 or bank_u8.ndim != 2 or bank_u8.shape[1] != MITOTIC_CHANNEL_BYTES:
        raise ValueError(f"bank_u8 must be CUDA uint8[C, {MITOTIC_CHANNEL_BYTES}]")
    if not (0 <= channel_id < bank_u8.shape[0]):
        raise IndexError(f"channel_id {channel_id} out of range [0, {bank_u8.shape[0]})")
    if not x_in.is_cuda or x_in.dtype != torch.float32 or x_in.ndim != 2 or x_in.shape[1] != 64:
        raise ValueError("x_in must be CUDA float32[B, 64]")

    x_c = x_in.contiguous()
    k_c = x_c if k_key is None else k_key.contiguous()
    if k_c.shape != x_c.shape or k_c.dtype != torch.float32 or not k_c.is_cuda:
        raise ValueError("k_key must match x_in shape/dtype/device")

    b_sz = int(x_c.shape[0])
    y_out = torch.empty((b_sz, 8), dtype=torch.float32, device=x_c.device)
    steps_out = torch.empty((b_sz,), dtype=torch.int32, device=x_c.device)
    v_final = torch.empty((b_sz,), dtype=torch.float32, device=x_c.device)

    lib = get_f1_extension()
    stream_ptr = torch.cuda.current_stream(x_c.device).cuda_stream
    rc = lib.helion_f2_mitotic_launch(
        ctypes.c_void_p(packed_core.data_ptr()),
        ctypes.c_void_p(bank_u8.data_ptr()),
        int(channel_id),
        ctypes.c_void_p(x_c.data_ptr()),
        ctypes.c_void_p(k_c.data_ptr()),
        float(mitosis_gain),
        ctypes.c_void_p(y_out.data_ptr()),
        ctypes.c_void_p(steps_out.data_ptr()),
        ctypes.c_void_p(v_final.data_ptr()),
        _VARIANT_IDS[variant],
        b_sz,
        int(k_max),
        float(dt),
        float(eps_halt),
        ctypes.c_void_p(stream_ptr),
    )
    if rc != 0:
        err = lib.helion_cuda_error_string(rc)
        msg = err.decode("utf-8", errors="replace") if err else f"code={rc}"
        raise RuntimeError(f"helion_f2_mitotic_launch failed ({rc}): {msg}")
    return y_out, steps_out, v_final


def f1_w8a16_forward(
    packed_weights: torch.Tensor,
    x_in: torch.Tensor,
    k_max: int = 8,
    dt: float = 0.25,
    eps_halt: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Invoke the W8A16 N_S=64 register-dequant SMEM-doubling S^2 kernel."""
    if not packed_weights.is_cuda or packed_weights.dtype != torch.uint8 or packed_weights.numel() != 65536:
        raise ValueError("packed_weights must be contiguous CUDA uint8[65536]")
    if not x_in.is_cuda or x_in.dtype != torch.float32 or x_in.ndim != 2 or x_in.shape[1] != 64:
        raise ValueError("x_in must be CUDA float32[B, 64]")
    x_c = x_in.contiguous()
    b_sz = int(x_c.shape[0])
    y_out = torch.empty((b_sz, 16), dtype=torch.float32, device=x_c.device)
    steps_out = torch.empty((b_sz,), dtype=torch.int32, device=x_c.device)
    v_final = torch.empty((b_sz,), dtype=torch.float32, device=x_c.device)
    lib = get_f1_extension()
    stream_ptr = torch.cuda.current_stream(x_c.device).cuda_stream
    rc = lib.helion_f1_w8a16_launch(
        ctypes.c_void_p(packed_weights.data_ptr()),
        ctypes.c_void_p(x_c.data_ptr()),
        ctypes.c_void_p(y_out.data_ptr()),
        ctypes.c_void_p(steps_out.data_ptr()),
        ctypes.c_void_p(v_final.data_ptr()),
        b_sz,
        int(k_max),
        float(dt),
        float(eps_halt),
        ctypes.c_void_p(stream_ptr),
    )
    if rc != 0:
        err = lib.helion_cuda_error_string(rc)
        msg = err.decode("utf-8", errors="replace") if err else f"code={rc}"
        raise RuntimeError(f"helion_f1_w8a16_launch failed ({rc}): {msg}")
    return y_out, steps_out, v_final


def query_w8a16_attrs() -> dict[str, Any]:
    lib = get_f1_extension()
    regs, s_smem, loc_b, max_blk, b_thr = (ctypes.c_int() for _ in range(5))
    rc = lib.helion_query_w8a16_attrs(
        ctypes.byref(regs), ctypes.byref(s_smem), ctypes.byref(loc_b),
        ctypes.byref(max_blk), ctypes.byref(b_thr),
    )
    if rc != 0:
        raise RuntimeError(f"helion_query_w8a16_attrs failed ({rc})")
    active_warps = max_blk.value * (b_thr.value // 32)
    return {
        "family": "f1_w8a16",
        "variant": "s2",
        "n_spinors": 64,
        "matrix_weight_params": 52224,
        "dynamic_smem_bytes": 65536,
        "static_smem_bytes": s_smem.value,
        "registers_per_thread": regs.value,
        "local_bytes_per_thread": loc_b.value,
        "max_blocks_per_sm": max_blk.value,
        "active_warps_per_sm": active_warps,
        "occupancy_pct_of_48_warps": round((active_warps / 48.0) * 100.0, 2),
    }
