# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""Free space, the medium, and the sampling limits: one test per claim in the README."""

import itertools
from typing import Any

import jax.numpy as jnp
import numpy as np

from optics import beams, reference
from optics.grid import Grid, crop, embed
from optics.propagate import propagate, propagate_adjoint, split_step


def test_fresnel_matches_the_exact_gaussian_beam(live: dict[str, Any]) -> None:
    for r in live["gaussian"]["rows"]:
        assert r["f64"]["field_rel_l2"] < 2e-15
        assert r["f32"]["field_rel_l2"] < 5e-7
        assert r["f64"]["radius_rel_err"] < 1e-14
        assert r["f64"]["gouy_abs_err"] < 1e-14
        assert r["f64"]["on_axis_amp_rel_err"] < 1e-14


def test_exact_propagator_is_off_the_paraxial_formula_by_the_derived_amount(live: dict[str, Any]) -> None:
    d = live["gaussian"]["asm_vs_paraxial_formula_at_zr"]
    assert abs(d["on_axis_rel_dev"] / d["predicted"] - 1) < 1e-6


def test_the_two_quadratures_agree(live: dict[str, Any]) -> None:
    for r in live["nonparaxial"]["rows"]:
        assert r["quadratures_rel_diff"] < 1e-11


def test_exact_propagator_matches_quadrature(live: dict[str, Any]) -> None:
    for r in live["nonparaxial"]["rows"]:
        if r["theta"] <= 0.16:
            assert r["asm_vs_quadrature"] < 1e-14


def test_paraxial_deviation_grows_with_theta_squared(live: dict[str, Any]) -> None:
    for slope in live["nonparaxial"]["deviation_slope"].values():
        assert abs(slope - 2) < 0.01
    for r in live["nonparaxial"]["rows"]:
        if r["theta"] <= 0.04:
            assert abs(r["paraxial_deviation"] / r["predicted_deviation"] - 1) < 0.01


def test_widest_beam_error_comes_from_the_window_not_the_samples(live: dict[str, Any]) -> None:
    rows = live["nonparaxial"]["widest_angle"]["rows"]
    windows = [r for r in rows if r["dx_over_w0"] == rows[0]["dx_over_w0"]]
    errors = [r["asm_vs_quadrature"] for r in windows]
    assert all(b < a for a, b in itertools.pairwise(errors))
    assert errors[-1] < errors[0] / 100
    finer = rows[-1]
    same_window = next(r for r in windows if r["width_over_w0"] == finer["width_over_w0"])
    assert abs(finer["asm_vs_quadrature"] / same_window["asm_vs_quadrature"] - 1) < 1e-6


def test_refinement_converges_faster_than_any_power(live: dict[str, Any]) -> None:
    rows = live["refinement"]["rows"]
    errors = [r["rel_l2"] for r in rows]
    assert all(b < a for a, b in itertools.pairwise(errors))
    assert errors[-1] < 1e-14
    orders = [r["observed_order"] for r in rows[1:] if r["observed_order"] is not None]
    assert all(b > a for a, b in itertools.pairwise(orders))  # no fixed order: spectral convergence
    assert orders[-1] > 5
    for r in rows:
        if r["spectrum_at_nyquist"] > 1e-10:
            assert 0.3 < r["rel_l2"] / r["spectrum_at_nyquist"] < 1


def test_window_error_is_the_amplitude_at_the_edge(live: dict[str, Any]) -> None:
    for r in live["window"]["rows"]:
        assert r["max_err_periodic"] < 1e-14
        if r["edge_amplitude"] > 1e-12:
            assert abs(r["max_err_isolated"] / r["edge_amplitude"] - 1) < 0.02


def test_energy_is_conserved_where_every_frequency_propagates(live: dict[str, Any]) -> None:
    e = live["energy"]
    assert e["all_propagating"]
    for r in e["propagating"]:
        assert r["rel_change"] < (1e-14 if r["dtype"] == "f64" else 1e-6)


def test_evanescent_energy_loss_equals_prediction(live: dict[str, Any]) -> None:
    ev = live["energy"]["evanescent"]
    assert ev["evanescent_share_of_spectrum"] > 0.1
    for r in ev["rows"]:
        assert r["rel_diff"] < 1e-12


def test_band_filling_field_breaks_at_z_critical(live: dict[str, Any]) -> None:
    rows = {r["z_over_zc"]: r for r in live["band_edge"]["rows"]}
    assert rows[0.5]["random_phase"]["rel_l2"] < 0.05
    assert rows[1]["random_phase"]["rel_l2"] > 0.2
    assert rows[1]["random_phase"]["power_left_window"] > 0.05
    for r in rows.values():
        assert r["plain_gaussian"]["rel_l2"] < 1e-6


def test_float32_needs_the_rewritten_phase(live: dict[str, Any]) -> None:
    rows = live["precision"]["rows"]
    naive = [r["asm-naive-f32"] for r in rows]
    assert all(b > a for a, b in itertools.pairwise(naive))
    assert naive[-1] > 1e-3
    for r in rows:
        assert r["asm-f32"] < 5e-7
        assert r["asm-naive-f64"] < 1e-10


def test_split_step_is_second_order_and_conserves_energy(live: dict[str, Any]) -> None:
    g = live["grin"]
    for r in g["rows"][1:]:
        assert abs(r["observed_order"] - 2) < 0.03
    for r in g["rows"]:
        assert r["energy_rel_change"] < 1e-12
    assert abs(g["radius_split_step"] / g["radius_exact"] - 1) < 1e-4
    assert g["matched_mode_amplitude_change"] < 1e-4


def test_gradient_matches_adjoint_and_finite_differences(live: dict[str, Any]) -> None:
    gc = live["gradient_check"]
    assert gc["grad_vs_adjoint_max_rel"] < 1e-13
    assert gc["fd_max_rel"] < 1e-6


def test_split_step_without_a_medium_is_fresnel() -> None:
    g = Grid(64, 1e-5, 6.33e-7)
    u0 = jnp.asarray(beams.gaussian(g, 6e-5))
    a = split_step(u0, g, 5e-3, 7, np.zeros((64, 64)))
    b = propagate(u0, g, 5e-3, "fresnel")
    assert float(jnp.max(jnp.abs(a - b))) < 1e-14


def test_adjoint_is_the_adjoint() -> None:
    g = Grid(32, 1e-6, 6.33e-7)  # fine enough that part of the spectrum is evanescent
    rng = np.random.default_rng(0)
    u = jnp.asarray(rng.standard_normal((32, 32)) + 1j * rng.standard_normal((32, 32)))
    v = jnp.asarray(rng.standard_normal((32, 32)) + 1j * rng.standard_normal((32, 32)))
    lhs = jnp.vdot(propagate(u, g, 2e-6), v)
    rhs = jnp.vdot(u, propagate_adjoint(v, g, 2e-6))
    assert abs(complex(lhs - rhs)) < 1e-12 * abs(complex(lhs))


def test_grin_matched_mode_only_gains_phase() -> None:
    g = Grid(64, 1e-6, 6.33e-7, 1.5)
    wm = 1e-5
    gr = 2 / (g.k * wm**2)
    z = 7e-4
    u = beams.gaussian(g, wm, abcd=beams.grin_abcd(gr, z))
    u0 = beams.gaussian(g, wm)
    assert np.max(np.abs(u - np.exp(-1j * gr * z) * u0)) < 1e-12


def test_reference_reduces_to_paraxial_for_tiny_angles() -> None:
    assert abs(reference.on_axis_exact(1.0, 1e-4) / reference.on_axis_paraxial(1.0) - 1) < 1e-8


def test_embed_and_crop_round_trip() -> None:
    a = jnp.arange(16.0).reshape(4, 4)
    b = embed(a, 10)
    assert float(jnp.sum(b)) == float(jnp.sum(a))
    assert bool(jnp.all(crop(b, 4) == a))
