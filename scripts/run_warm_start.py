# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Zuhal Karadavut

"""Gerchberg-Saxton from a focusing-lens phase, on the published mask and distance.

Three focal curvatures stand in for the ten random seeds of the published sweep. The final RMS error and
the signal-window energy are written to results/warm_start.json. The run forces the CPU backend: this
machine has no NVIDIA GPU, and GPU throughput is not measured.
"""

import json
import os
import platform
import time
from pathlib import Path
from typing import Any

os.environ["JAX_PLATFORMS"] = "cpu"

import jax
import jax.numpy as jnp
import numpy as np

from optics import design

# f = z / scale. scale 1 focuses on the target plane; 1/2 focuses at twice that distance; 3/2 focuses closer.
FOCAL_SCALES = (0.5, 1.0, 1.5)


def _median(values: list[float]) -> float:
    return float(np.median(np.asarray(values, dtype=np.float64)))


def _as_floats(values: jax.Array, what: str) -> list[float]:
    out = [float(v) for v in np.asarray(values, dtype=np.float64).reshape(-1)]
    if not out or not all(np.isfinite(v) for v in out):
        raise RuntimeError(f"{what} is empty or not finite; nothing was written")
    return out


def run_target(cfg: dict[str, Any], name: str) -> dict[str, Any]:
    prob = design.make_problem(cfg, name)
    focal = [float(cfg["z"]) / scale for scale in FOCAL_SCALES]
    phi0 = design.lens_phases(prob.grid, focal)
    iters = int(cfg["iterations"])
    print(f"{name}: {len(FOCAL_SCALES)} lens starts, {iters} iterations, CPU", flush=True)

    def _run_gs(p: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
        return design.run_gs(p, prob, iters)

    started = time.perf_counter()
    sync: Any = jax.block_until_ready
    phi, eta, err = sync(jax.jit(_run_gs)(phi0))
    cpu_seconds = time.perf_counter() - started
    fresh = design.intensity(phi, prob)
    eta_f, err_f = design.metrics(fresh, jnp.asarray(prob.target), jnp.asarray(prob.signal))
    energy = design.window_energy(fresh, jnp.asarray(prob.signal))
    if not np.allclose(np.asarray(eta[-1]), np.asarray(eta_f), rtol=0, atol=1e-12):
        raise RuntimeError(f"{name}: fresh efficiency does not match the scan; nothing was written")
    if not np.allclose(np.asarray(energy), np.asarray(eta_f), rtol=0, atol=1e-12):
        raise RuntimeError(f"{name}: window energy does not match efficiency; nothing was written")
    if not np.allclose(np.asarray(err[-1]), np.asarray(err_f), rtol=0, atol=1e-12):
        raise RuntimeError(f"{name}: fresh RMS does not match the scan; nothing was written")
    rms = _as_floats(err_f, f"{name} RMS")
    window = _as_floats(energy, f"{name} window energy")
    print(f"{name}: rms {rms}, window_energy {window}", flush=True)
    if any(v < -1e-8 or v > 1.0 + 1e-8 for v in window):
        raise RuntimeError(f"{name}: window energy outside [0, 1]; nothing was written")
    return {
        "focal_lengths_m": focal,
        "rms": rms,
        "window_energy": window,
        "rms_median": _median(rms),
        "window_energy_median": _median(window),
        "cpu_seconds": cpu_seconds,
        "cpu_seconds_includes_compilation": True,
    }


def main() -> None:
    if jax.default_backend() != "cpu":
        raise SystemExit(f"expected the CPU backend, got {jax.default_backend()}")
    devices = [str(device) for device in jax.devices()]
    if any("cuda" in device.lower() or "gpu" in device.lower() for device in devices):
        raise SystemExit(f"refusing to record a GPU run: {devices}")
    cfg = json.loads(Path("configs/full.json").read_text(encoding="utf-8"))["design"]
    targets = {name: run_target(cfg, name) for name in ("top-hat", "two-spots")}
    out = {
        "variant": "non-random focusing-lens starting phase",
        "method": "gerchberg-saxton",
        "backend": jax.default_backend(),
        "devices": devices,
        "nvidia_gpu": False,
        "gpu_throughput_measured": False,
        "hardware_note": "This machine has no NVIDIA GPU. GPU throughput was not measured.",
        "jax": jax.__version__,
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "config": "configs/full.json",
        "settings": {
            "wavelength": cfg["wavelength"],
            "n_mask": cfg["n_mask"],
            "dx": cfg["dx"],
            "w_in": cfg["w_in"],
            "z": cfg["z"],
            "iterations": cfg["iterations"],
            "pad": 2,
            "focal_scales": list(FOCAL_SCALES),
            "phase": "phi = -k r^2 / (2 f) with f = z / scale",
        },
        "targets": targets,
    }
    path = Path("results") / "warm_start.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {path}", flush=True)


if __name__ == "__main__":
    main()
