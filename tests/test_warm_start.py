# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Zuhal Karadavut

"""The focusing-lens start, and the saved CPU measurement that records it."""

import json
from pathlib import Path
from typing import Any

import jax.numpy as jnp
import numpy as np

from optics import design

ROOT = Path(__file__).resolve().parents[1]
SMALL: dict[str, Any] = {
    "wavelength": 6.33e-7,
    "n_mask": 32,
    "dx": 1e-5,
    "w_in": 8e-5,
    "z": 2e-3,
    "targets": {"disc": {"kind": "disc", "radius": 6e-5}},
}


def test_lens_phase_focuses_more_light_than_a_flat_phase() -> None:
    prob = design.make_problem(SMALL, "disc")
    flat = jnp.zeros((prob.grid.n, prob.grid.n))
    lens = design.lens_phases(prob.grid, [float(SMALL["z"])])[0]
    signal = jnp.asarray(prob.signal)
    flat_energy = float(design.window_energy(design.intensity(flat, prob), signal))
    lens_energy = float(design.window_energy(design.intensity(lens, prob), signal))
    assert lens_energy > flat_energy


def test_lens_phase_is_a_fixed_quadratic() -> None:
    cfg = json.loads((ROOT / "configs" / "full.json").read_text(encoding="utf-8"))["design"]
    # The formula does not need the published grid. A coarse grid is the same quadratic.
    small = {
        "wavelength": cfg["wavelength"],
        "n_mask": 32,
        "dx": cfg["dx"],
        "w_in": cfg["w_in"],
        "z": cfg["z"],
        "targets": cfg["targets"],
    }
    prob = design.make_problem(small, "top-hat")
    scales = (0.5, 1.0, 1.5)
    focal = [float(cfg["z"]) / scale for scale in scales]
    phi = np.asarray(design.lens_phases(prob.grid, focal))
    again = np.asarray(design.lens_phases(prob.grid, focal))
    assert phi.shape == (len(scales), prob.grid.n, prob.grid.n)
    assert np.allclose(phi, again)
    origin = prob.grid.n // 2
    assert np.allclose(phi[:, origin, origin], 0.0)
    # Scale 3/2 is the shortest focal length, so its phase falls off fastest.
    assert abs(float(phi[2, 0, origin])) > abs(float(phi[1, 0, origin])) > abs(float(phi[0, 0, origin])) > 0
    expected = -prob.grid.k * prob.grid.r2() / (2.0 * focal[1])
    assert np.allclose(phi[1], expected)


def test_warm_start_results_reload() -> None:
    """Reload the file the CPU run wrote. The test does not design a new mask."""
    saved: dict[str, Any] = json.loads((ROOT / "results" / "warm_start.json").read_text(encoding="utf-8"))
    cfg = json.loads((ROOT / "configs" / "full.json").read_text(encoding="utf-8"))["design"]
    assert saved["variant"] == "non-random focusing-lens starting phase"
    assert saved["method"] == "gerchberg-saxton"
    assert saved["backend"] == "cpu"
    assert saved["nvidia_gpu"] is False
    assert saved["gpu_throughput_measured"] is False
    assert "NVIDIA" in saved["hardware_note"]
    note = str(saved["hardware_note"]).lower()
    assert "gpu throughput" in note
    settings = saved["settings"]
    assert settings["n_mask"] == cfg["n_mask"]
    assert settings["z"] == cfg["z"]
    assert settings["dx"] == cfg["dx"]
    assert settings["wavelength"] == cfg["wavelength"]
    assert settings["iterations"] == cfg["iterations"]
    scales = settings["focal_scales"]
    assert len(scales) in (2, 3)
    assert set(saved["targets"]) == set(cfg["targets"])
    for name, block in saved["targets"].items():
        rms = block["rms"]
        energy = block["window_energy"]
        assert len(rms) == len(energy) == len(scales), name
        assert all(np.isfinite(v) and float(v) >= 0 for v in rms)
        assert all(np.isfinite(v) and -1e-8 <= float(v) <= 1.0 + 1e-8 for v in energy)
        assert block["rms_median"] == float(np.median(np.asarray(rms, dtype=np.float64)))
        assert block["window_energy_median"] == float(np.median(np.asarray(energy, dtype=np.float64)))
