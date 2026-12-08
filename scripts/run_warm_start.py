# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""Gerchberg-Saxton from a focusing-lens phase, on the published mask and distance.

Three focal curvatures stand in for the ten random seeds of the published sweep. The final RMS error,
signal-window energy, and wider-grid wrap-around check are written to results/warm_start.json. The run
forces the CPU backend (cpu:0); GPU throughput is not measured.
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

from optics import design, enable_x64
from optics.grid import crop, embed
from optics.propagate import transfer_function

# f = z / scale. scale 1 focuses on the target plane; 1/2 focuses at twice that distance; 3/2 focuses closer.
FOCAL_SCALES = (0.5, 1.0, 1.5)


def recheck(phi: jax.Array, cfg: dict[str, Any], target_name: str, prob: design.Problem) -> tuple[jax.Array, jax.Array]:
    """The final masks on a grid padded by cfg['recheck_pad'] instead of 2: does wrap-around change anything?"""
    big = design.make_problem(cfg, target_name, pad=int(cfg["recheck_pad"]))
    mask_phase = crop(phi, prob.n_mask)
    phi_big = embed(mask_phase, big.grid.n)
    h = transfer_function(big.grid, big.z, "asm")
    i = design.intensity(phi_big, big, h)
    return design.metrics(i, jnp.asarray(big.target), jnp.asarray(big.signal))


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
    e_big, r_big = recheck(phi, cfg, name, prob)
    recheck_rms = _as_floats(r_big, f"{name} recheck RMS")
    recheck_window = _as_floats(e_big, f"{name} recheck window energy")
    max_abs_eta_change = float(np.max(np.abs(np.asarray(recheck_window) - np.asarray(window))))
    max_rel_rms_change = float(np.max(np.abs(np.asarray(recheck_rms) / np.asarray(rms) - 1.0)))
    print(
        f"{name}: rms {rms}, window_energy {window}, "
        f"recheck_max_abs_window_energy_change {max_abs_eta_change:.3e}, "
        f"recheck_max_rel_rms_change {max_rel_rms_change:.3e}",
        flush=True,
    )
    if any(v < -1e-8 or v > 1.0 + 1e-8 for v in window):
        raise RuntimeError(f"{name}: window energy outside [0, 1]; nothing was written")
    return {
        "focal_lengths_m": focal,
        "rms": rms,
        "window_energy": window,
        "rms_median": _median(rms),
        "window_energy_median": _median(window),
        "recheck_rms": recheck_rms,
        "recheck_window_energy": recheck_window,
        "recheck_max_abs_window_energy_change": max_abs_eta_change,
        "recheck_max_rel_rms_change": max_rel_rms_change,
        "cpu_seconds": cpu_seconds,
        "cpu_seconds_includes_compilation": True,
    }


def main() -> None:
    enable_x64()
    if jax.default_backend() != "cpu":
        raise SystemExit(f"expected the CPU backend, got {jax.default_backend()}")
    devices = [str(device) for device in jax.devices()]
    if not devices:
        raise SystemExit("no JAX CPU device found")
    if any("cuda" in device.lower() or "gpu" in device.lower() for device in devices):
        raise SystemExit(f"refusing to record a GPU run: {devices}")
    cfg = json.loads(Path("configs/full.json").read_text(encoding="utf-8"))["design"]
    targets = {name: run_target(cfg, name) for name in ("top-hat", "two-spots")}
    out = {
        "variant": "non-random focusing-lens starting phase",
        "method": "gerchberg-saxton",
        "backend": devices[0],
        "devices": devices,
        "gpu_throughput_measured": False,
        "hardware_note": (
            f"Run forced JAX_PLATFORMS=cpu and executed on the CPU backend ({devices[0]}). "
            "GPU throughput was not measured."
        ),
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
            "recheck_pad": int(cfg["recheck_pad"]),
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
