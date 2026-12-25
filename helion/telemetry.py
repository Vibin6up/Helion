"""NVML joule/power meter (ctypes over libnvidia-ml.so.1) and hardware baseline."""

from __future__ import annotations

import ctypes
import os
import platform
import subprocess
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import torch

from helion.io_utils import atomic_write_json


_NVML_SUCCESS = 0
_NVML_INIT_FLAG = False


class _NVMLHandle:
    """Thin ctypes wrapper around libnvidia-ml.so.1."""

    def __init__(self, device_index: int = 0) -> None:
        self.lib = ctypes.CDLL("libnvidia-ml.so.1")
        rc = self.lib.nvmlInit_v2()
        if rc != _NVML_SUCCESS:
            raise RuntimeError(f"nvmlInit_v2 failed with rc={rc}")
        self.handle = ctypes.c_void_p()
        rc = self.lib.nvmlDeviceGetHandleByIndex_v2(
            ctypes.c_uint(device_index), ctypes.byref(self.handle)
        )
        if rc != _NVML_SUCCESS:
            raise RuntimeError(f"nvmlDeviceGetHandleByIndex_v2 failed with rc={rc}")
        self._has_energy = hasattr(self.lib, "nvmlDeviceGetTotalEnergyConsumption")

    def power_watts(self) -> float | None:
        mw = ctypes.c_uint()
        rc = self.lib.nvmlDeviceGetPowerUsage(self.handle, ctypes.byref(mw))
        return float(mw.value) / 1000.0 if rc == _NVML_SUCCESS else None

    def power_limit_watts(self) -> float | None:
        mw = ctypes.c_uint()
        rc = self.lib.nvmlDeviceGetPowerManagementLimit(self.handle, ctypes.byref(mw))
        return float(mw.value) / 1000.0 if rc == _NVML_SUCCESS else None

    def total_energy_mj(self) -> int | None:
        if not self._has_energy:
            return None
        mj = ctypes.c_ulonglong()
        rc = self.lib.nvmlDeviceGetTotalEnergyConsumption(self.handle, ctypes.byref(mj))
        return int(mj.value) if rc == _NVML_SUCCESS else None

    def driver_version(self) -> str | None:
        buf = ctypes.create_string_buffer(80)
        rc = self.lib.nvmlSystemGetDriverVersion(buf, ctypes.c_uint(80))
        return buf.value.decode("utf-8", errors="replace") if rc == _NVML_SUCCESS else None

    def device_name(self) -> str | None:
        buf = ctypes.create_string_buffer(96)
        rc = self.lib.nvmlDeviceGetName(self.handle, buf, ctypes.c_uint(96))
        return buf.value.decode("utf-8", errors="replace") if rc == _NVML_SUCCESS else None

    def shutdown(self) -> None:
        try:
            self.lib.nvmlShutdown()
        except Exception:
            pass


@dataclass
class Measurement:
    wall_seconds: float
    gpu_joules: float | None
    energy_source: str | None
    mean_power_watts: float | None
    peak_vram_allocated_bytes: int | None
    peak_vram_reserved_bytes: int | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class NVMLMeter:
    """Measures synchronized wall-clock time, NVML hardware joules, and peak VRAM."""

    def __init__(self, device_index: int = 0, poll_interval_s: float = 0.01) -> None:
        self.device_index = device_index
        self.poll_interval_s = poll_interval_s
        self._nvml: _NVMLHandle | None = None
        try:
            self._nvml = _NVMLHandle(device_index=device_index)
        except Exception:
            self._nvml = None

    def power_watts(self) -> float | None:
        return self._nvml.power_watts() if self._nvml is not None else None

    def power_limit_watts(self) -> float | None:
        return self._nvml.power_limit_watts() if self._nvml is not None else None

    def total_energy_mj(self) -> int | None:
        return self._nvml.total_energy_mj() if self._nvml is not None else None

    def close(self) -> None:
        if self._nvml is not None:
            self._nvml.shutdown()
            self._nvml = None

    @contextmanager
    def measure(self, sync_cuda: bool = True, reset_peak_mem: bool = True) -> Iterator[Measurement]:
        if sync_cuda and torch.cuda.is_available():
            torch.cuda.synchronize(self.device_index)
            if reset_peak_mem:
                torch.cuda.reset_peak_memory_stats(self.device_index)

        e0 = self.total_energy_mj()
        use_counter = e0 is not None
        stop_evt = threading.Event()
        samples: list[tuple[float, float]] = []

        def _poll() -> None:
            while not stop_evt.is_set():
                p = self.power_watts()
                if p is not None:
                    samples.append((time.perf_counter(), p))
                stop_evt.wait(self.poll_interval_s)

        poller: threading.Thread | None = None
        if not use_counter and self._nvml is not None:
            p0 = self.power_watts()
            if p0 is not None:
                samples.append((time.perf_counter(), p0))
            poller = threading.Thread(target=_poll, daemon=True)
            poller.start()

        out = Measurement(
            wall_seconds=0.0,
            gpu_joules=None,
            energy_source=None,
            mean_power_watts=None,
            peak_vram_allocated_bytes=None,
            peak_vram_reserved_bytes=None,
        )
        t0 = time.perf_counter()
        try:
            yield out
        finally:
            if sync_cuda and torch.cuda.is_available():
                torch.cuda.synchronize(self.device_index)
            t1 = time.perf_counter()
            out.wall_seconds = t1 - t0

            if poller is not None:
                stop_evt.set()
                poller.join(timeout=1.0)
                p1 = self.power_watts()
                if p1 is not None:
                    samples.append((t1, p1))

            if use_counter:
                e1 = self.total_energy_mj()
                if e0 is not None and e1 is not None and e1 >= e0:
                    out.gpu_joules = (e1 - e0) / 1000.0
                    out.energy_source = "nvml_total_energy_counter"
                    if out.wall_seconds > 0:
                        out.mean_power_watts = out.gpu_joules / out.wall_seconds
            elif len(samples) >= 2:
                joules = 0.0
                for (ta, pa), (tb, pb) in zip(samples, samples[1:]):
                    joules += 0.5 * (pa + pb) * max(tb - ta, 0.0)
                out.gpu_joules = joules
                out.energy_source = "nvml_power_polling_trapezoid"
                if out.wall_seconds > 0:
                    out.mean_power_watts = joules / out.wall_seconds

            if torch.cuda.is_available():
                out.peak_vram_allocated_bytes = int(torch.cuda.max_memory_allocated(self.device_index))
                out.peak_vram_reserved_bytes = int(torch.cuda.max_memory_reserved(self.device_index))


def _run_cmd(cmd: list[str], timeout: int = 15) -> tuple[int, str, str]:
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return proc.returncode, proc.stdout.strip(), proc.stderr.strip()
    except Exception as exc:
        return -1, "", str(exc)


def _probe_ncu() -> dict[str, Any]:
    ncu_bin = "/usr/local/cuda/bin/ncu"
    if not os.path.exists(ncu_bin):
        return {
            "ncu_path": None,
            "ncu_version": None,
            "ncu_available": False,
            "ncu_admin_only": None,
            "ncu_unprivileged_ok": False,
            "ncu_error": "ncu binary not found at /usr/local/cuda/bin/ncu",
        }

    _, ver_out, _ = _run_cmd([ncu_bin, "--version"])
    ver_line = ver_out.splitlines()[-1] if ver_out else None

    admin_only = None
    params_path = Path("/proc/driver/nvidia/params")
    if params_path.exists():
        for line in params_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if "RmProfilingAdminOnly" in line:
                val = line.split(":")[-1].strip()
                admin_only = (val == "1") if val in {"0", "1"} else None

    # Test unprivileged counter access on a minimal python noop? Wait: ncu needs a CUDA launch.
    rc, out, err = _run_cmd(
        [
            ncu_bin,
            "--metrics",
            "dram__bytes.sum",
            "--csv",
            "python3",
            "-c",
            "import torch; x = torch.zeros(1024, device='cuda'); x.add_(1.0); torch.cuda.synchronize()",
        ],
        timeout=30,
    )
    combined = (out + "\n" + err).strip()
    ok = rc == 0 and "ERR_NVGPUCTRPERM" not in combined and "dram__bytes.sum" in out
    err_msg = None
    if not ok:
        if "ERR_NVGPUCTRPERM" in combined:
            err_msg = "ERR_NVGPUCTRPERM: performance counters restricted (RmProfilingAdminOnly=1)"
        else:
            err_msg = combined.splitlines()[-1][:240] if combined else f"rc={rc}"

    return {
        "ncu_path": ncu_bin,
        "ncu_version": ver_line,
        "ncu_available": True,
        "ncu_admin_only": admin_only,
        "ncu_unprivileged_ok": ok,
        "ncu_error": err_msg,
    }


def collect_hardware_baseline(
    idle_seconds: float = 2.0, output_path: str | Path | None = "hardware.json"
) -> dict[str, Any]:
    meter = NVMLMeter(device_index=0)
    try:
        props = torch.cuda.get_device_properties(0) if torch.cuda.is_available() else None
        nvcc_bin = "/usr/local/cuda/bin/nvcc"
        _, nvcc_out, _ = _run_cmd([nvcc_bin, "--version"])
        nvcc_ver = nvcc_out.splitlines()[-1] if nvcc_out else None
        _, gpp_out, _ = _run_cmd(["g++", "--version"])
        gpp_ver = gpp_out.splitlines()[0] if gpp_out else None

        try:
            import triton
            triton_ver = triton.__version__
        except Exception:
            triton_ver = None

        idle_samples: list[float] = []
        energy_before = meter.total_energy_mj()
        t0 = time.perf_counter()
        while (time.perf_counter() - t0) < idle_seconds:
            p = meter.power_watts()
            if p is not None:
                idle_samples.append(p)
            time.sleep(0.1)
        energy_after = meter.total_energy_mj()
        idle_elapsed = time.perf_counter() - t0
        idle_energy_j = (
            (energy_after - energy_before) / 1000.0
            if (energy_before is not None and energy_after is not None and energy_after >= energy_before)
            else None
        )
        idle_power_w = (
            idle_energy_j / idle_elapsed
            if (idle_energy_j is not None and idle_elapsed > 0)
            else (sum(idle_samples) / len(idle_samples) if idle_samples else None)
        )

        ncu_info = _probe_ncu()

        info: dict[str, Any] = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "hostname": platform.node(),
            "os": platform.platform(),
            "python_version": platform.python_version(),
            "cpu_count": os.cpu_count(),
            "gpp_version": gpp_ver,
            "gpu": {
                "name": props.name if props else None,
                "compute_capability": f"{props.major}.{props.minor}" if props else None,
                "sm_arch": f"sm_{props.major}{props.minor}" if props else None,
                "multi_processor_count": int(props.multi_processor_count) if props else None,
                "total_memory_bytes": int(props.total_memory) if props else None,
                "shared_mem_per_multiprocessor": int(props.shared_memory_per_multiprocessor)
                if props and hasattr(props, "shared_memory_per_multiprocessor")
                else None,
                "shared_mem_per_block_optin": int(props.shared_memory_per_block_optin)
                if props and hasattr(props, "shared_memory_per_block_optin")
                else None,
                "l2_cache_size_bytes": int(props.L2_cache_size) if props and hasattr(props, "L2_cache_size") else None,
                "driver_version": meter._nvml.driver_version() if meter._nvml else None,
                "power_limit_watts": meter.power_limit_watts(),
                "idle_sample_seconds": round(idle_elapsed, 4),
                "idle_power_watts": round(idle_power_w, 3) if idle_power_w is not None else None,
                "idle_energy_joules": round(idle_energy_j, 4) if idle_energy_j is not None else None,
                "nvml_total_energy_supported": energy_before is not None,
            },
            "toolchain": {
                "cuda_home": "/usr/local/cuda",
                "nvcc_version": nvcc_ver,
                "torch_version": torch.__version__,
                "torch_cuda_version": torch.version.cuda,
                "triton_version": triton_ver,
            },
            "profiler": ncu_info,
        }
        if output_path is not None:
            atomic_write_json(output_path, info, mode=0o644)
        return info
    finally:
        meter.close()


if __name__ == "__main__":
    import json

    result = collect_hardware_baseline(idle_seconds=2.0, output_path="hardware.json")
    print(json.dumps(result, indent=2))
