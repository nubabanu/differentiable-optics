# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""The focusing-lens start, and the saved CPU measurement that records it."""

import json
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from optics import design
from optics.grid import crop, embed
from optics.propagate import transfer_function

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


def test_warm_start_results_match_recomputation() -> None:
    """Recompute both targets from the saved settings and check them against results/warm_start.json."""
    saved: dict[str, Any] = json.loads((ROOT / "results" / "warm_start.json").read_text(encoding="utf-8"))
    cfg = json.loads((ROOT / "configs" / "full.json").read_text(encoding="utf-8"))["design"]
    assert saved["variant"] == "non-random focusing-lens starting phase"
    assert saved["method"] == "gerchberg-saxton"
    assert saved["backend"] == "cpu:0"
    assert saved["devices"] == ["cpu:0"]
    assert "nvidia_gpu" not in saved
    assert saved["gpu_throughput_measured"] is False
    note = str(saved["hardware_note"]).lower()
    assert "cpu" in note
    assert "gpu throughput" in note
    assert "no nvidia gpu" not in note
    settings = saved["settings"]
    assert settings["n_mask"] == cfg["n_mask"]
    assert settings["z"] == cfg["z"]
    assert settings["dx"] == cfg["dx"]
    assert settings["wavelength"] == cfg["wavelength"]
    assert settings["iterations"] == cfg["iterations"]
    assert settings["recheck_pad"] == cfg["recheck_pad"]
    scales = settings["focal_scales"]
    assert len(scales) in (2, 3)
    assert set(saved["targets"]) == set(cfg["targets"])

    recompute_cfg: dict[str, Any] = {
        "wavelength": settings["wavelength"],
        "n_mask": settings["n_mask"],
        "dx": settings["dx"],
        "w_in": settings["w_in"],
        "z": settings["z"],
        "targets": cfg["targets"],
        "recheck_pad": settings["recheck_pad"],
    }
    iters = int(settings["iterations"])
    pad = int(settings["pad"])
    recheck_pad = int(settings["recheck_pad"])

    for name, block in saved["targets"].items():
        rms = np.asarray(block["rms"], dtype=np.float64)
        energy = np.asarray(block["window_energy"], dtype=np.float64)
        assert len(rms) == len(energy) == len(scales), name
        assert np.all(np.isfinite(rms)) and np.all(rms >= 0)
        assert np.all(np.isfinite(energy)) and np.all((energy >= -1e-8) & (energy <= 1.0 + 1e-8))
        assert block["rms_median"] == float(np.median(rms))
        assert block["window_energy_median"] == float(np.median(energy))

        prob = design.make_problem(recompute_cfg, name, pad=pad)
        focal = [float(settings["z"]) / float(scale) for scale in scales]
        assert np.allclose(block["focal_lengths_m"], focal, rtol=0, atol=1e-12)
        phi0 = design.lens_phases(prob.grid, focal)

        def _run_gs(p: jax.Array, problem: design.Problem = prob) -> tuple[jax.Array, jax.Array, jax.Array]:
            return design.run_gs(p, problem, iters)

        phi, _, _ = jax.jit(_run_gs)(phi0)
        fresh = design.intensity(phi, prob)
        fresh_eta, fresh_rms = design.metrics(fresh, jnp.asarray(prob.target), jnp.asarray(prob.signal))
        fresh_energy = design.window_energy(fresh, jnp.asarray(prob.signal))
        fresh_rms_np = np.asarray(fresh_rms, dtype=np.float64)
        fresh_energy_np = np.asarray(fresh_energy, dtype=np.float64)
        assert np.allclose(fresh_eta, fresh_energy, rtol=0, atol=1e-12)
        # 200 float32 GS FFT iterations differ by ~1e-6 across CPU FFT libraries.
        assert np.allclose(rms, fresh_rms_np, rtol=1e-4, atol=1e-6), name
        assert np.allclose(energy, fresh_energy_np, rtol=1e-4, atol=1e-6), name

        big = design.make_problem(recompute_cfg, name, pad=recheck_pad)
        phi_big = embed(crop(phi, prob.n_mask), big.grid.n)
        h_big = transfer_function(big.grid, big.z, "asm")
        big_eta, big_rms = design.metrics(
            design.intensity(phi_big, big, h_big), jnp.asarray(big.target), jnp.asarray(big.signal)
        )
        big_rms_np = np.asarray(big_rms, dtype=np.float64)
        big_energy_np = np.asarray(big_eta, dtype=np.float64)
        assert np.allclose(block["recheck_rms"], big_rms_np, rtol=1e-4, atol=1e-6), name
        assert np.allclose(block["recheck_window_energy"], big_energy_np, rtol=1e-4, atol=1e-6), name
        expected_eta_change = float(np.max(np.abs(big_energy_np - fresh_energy_np)))
        expected_rms_change = float(np.max(np.abs(big_rms_np / fresh_rms_np - 1.0)))
        assert block["recheck_max_abs_window_energy_change"] == pytest.approx(expected_eta_change, rel=1e-2, abs=1e-6)
        assert block["recheck_max_rel_rms_change"] == pytest.approx(expected_rms_change, rel=1e-2, abs=1e-6)
        assert block["recheck_max_abs_window_energy_change"] < 1e-3
        assert block["recheck_max_rel_rms_change"] < 0.01
