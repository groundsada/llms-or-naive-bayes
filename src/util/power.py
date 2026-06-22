"""
Power / energy instrumentation for throughput experiments (closes 5.1, 5.2).

Provides a context manager that samples real board power during a timed workload and
reports energy-per-sample, so the paper's energy ratios trace to MEASURED watts rather
than nameplate guesses:

    from src.util.power import EnergyMeter
    with EnergyMeter(device_index=0) as m:
        run_workload(n_samples)
    m.report(n_samples)   # -> dict with avg_power_w, energy_j, j_per_sample, ...

GPU power: NVIDIA NVML (pynvml) board power, sampled in a background thread.
CPU power: Intel RAPL energy counters under /sys/class/powercap/intel-rapl
           (package domains), differenced over the measured interval.
Either source degrades gracefully to None if unavailable (e.g. NB-on-CPU on a node
without RAPL, or a CPU-only box without NVML), so the same code runs everywhere.
"""
import glob
import os
import threading
import time

try:
    import pynvml
    _NVML = True
except Exception:
    _NVML = False


# ── Intel RAPL (CPU package energy) ────────────────────────────────────────────
_RAPL_ROOT = "/sys/class/powercap"


def _rapl_package_domains():
    """Return [(name, energy_uj_path, max_range_uj)] for each package domain."""
    domains = []
    for d in sorted(glob.glob(os.path.join(_RAPL_ROOT, "intel-rapl:*"))):
        name_path = os.path.join(d, "name")
        energy_path = os.path.join(d, "energy_uj")
        if not (os.path.exists(name_path) and os.path.exists(energy_path)):
            continue
        try:
            with open(name_path) as f:
                name = f.read().strip()
            if not name.startswith("package"):
                continue
            max_range = None
            mr = os.path.join(d, "max_energy_range_uj")
            if os.path.exists(mr):
                with open(mr) as f:
                    max_range = int(f.read().strip())
            domains.append((name, energy_path, max_range))
        except (OSError, ValueError):
            continue
    return domains


def _read_uj(path):
    try:
        with open(path) as f:
            return int(f.read().strip())
    except (OSError, ValueError, PermissionError):
        return None


class EnergyMeter:
    """Sample GPU (NVML) + CPU (RAPL) power across a `with` block."""

    def __init__(self, device_index=0, sample_hz=10):
        self.device_index = device_index
        self.interval = 1.0 / sample_hz
        self._samples_w = []          # GPU instantaneous power samples (W)
        self._stop = threading.Event()
        self._thread = None
        self._handle = None
        self._gpu_name = None
        self._rapl0 = None            # [(name, uj, max_range)] at start
        self._rapl_domains = _rapl_package_domains()
        self.t0 = None
        self.t1 = None

    # GPU sampler thread ---------------------------------------------------------
    def _sample_gpu(self):
        while not self._stop.is_set():
            try:
                mw = pynvml.nvmlDeviceGetPowerUsage(self._handle)  # milliwatts
                self._samples_w.append(mw / 1000.0)
            except Exception:
                pass
            time.sleep(self.interval)

    def __enter__(self):
        self.t0 = time.perf_counter()
        if _NVML:
            try:
                pynvml.nvmlInit()
                self._handle = pynvml.nvmlDeviceGetHandleByIndex(self.device_index)
                self._gpu_name = pynvml.nvmlDeviceGetName(self._handle)
                if isinstance(self._gpu_name, bytes):
                    self._gpu_name = self._gpu_name.decode()
                self._thread = threading.Thread(target=self._sample_gpu, daemon=True)
                self._thread.start()
            except Exception:
                self._handle = None
        self._rapl0 = [(n, _read_uj(p), mr) for (n, p, mr) in self._rapl_domains]
        return self

    def __exit__(self, *exc):
        self.t1 = time.perf_counter()
        if self._thread is not None:
            self._stop.set()
            self._thread.join(timeout=2.0)
        self._rapl1 = [(n, _read_uj(p), mr) for (n, p, mr) in self._rapl_domains]
        if _NVML and self._handle is not None:
            try:
                pynvml.nvmlShutdown()
            except Exception:
                pass
        return False

    def _cpu_energy_j(self):
        """Total CPU package energy (J) over the interval, handling counter wrap."""
        if not self._rapl0:
            return None
        total_uj = 0
        for (n0, e0, mr), (n1, e1, _) in zip(self._rapl0, self._rapl1):
            if e0 is None or e1 is None:
                return None
            d = e1 - e0
            if d < 0 and mr:        # wrapped
                d += mr
            total_uj += d
        return total_uj / 1e6

    def report(self, n_samples):
        elapsed = (self.t1 or time.perf_counter()) - self.t0
        gpu_avg_w = (sum(self._samples_w) / len(self._samples_w)) if self._samples_w else None
        gpu_energy_j = (gpu_avg_w * elapsed) if gpu_avg_w is not None else None
        cpu_energy_j = self._cpu_energy_j()
        cpu_avg_w = (cpu_energy_j / elapsed) if cpu_energy_j is not None else None

        def per_sample(j):
            return (j / n_samples) if (j is not None and n_samples) else None

        return {
            "elapsed_s": elapsed,
            "n_samples": n_samples,
            "gpu_name": self._gpu_name,
            "gpu_power_samples": len(self._samples_w),
            "gpu_avg_power_w": gpu_avg_w,
            "gpu_energy_j": gpu_energy_j,
            "gpu_j_per_sample": per_sample(gpu_energy_j),
            "cpu_avg_power_w": cpu_avg_w,
            "cpu_energy_j": cpu_energy_j,
            "cpu_j_per_sample": per_sample(cpu_energy_j),
            "nvml_available": _NVML and self._handle is not None,
            "rapl_available": cpu_energy_j is not None,
        }


if __name__ == "__main__":
    # Smoke test: measure idle power for ~2s.
    with EnergyMeter() as m:
        time.sleep(2.0)
    import json
    print(json.dumps(m.report(1), indent=2))
