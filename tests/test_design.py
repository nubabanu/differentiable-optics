# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""The design methods and metrics, and the design claims as they stand in the committed results."""

from typing import Any

import jax.numpy as jnp
import numpy as np

from optics import design
from optics.propagate import apply_tf, transfer_function

SMALL: dict[str, Any] = {
    "wavelength": 6.33e-7,
    "n_mask": 32,
    "dx": 1e-5,
    "w_in": 8e-5,
    "z": 2e-3,
    "targets": {
        "disc": {"kind": "disc", "radius": 6e-5},
        "spots": {"kind": "spots", "w_spot": 2e-5, "centres": [[-5e-5, 0.0], [5e-5, 0.0]]},
    },
}


def test_metrics_of_the_target_itself() -> None:
    prob = design.make_problem(SMALL, "disc")
    eta, err = design.metrics(jnp.asarray(prob.target), jnp.asarray(prob.target), jnp.asarray(prob.signal))
    assert abs(float(eta) - 1) < 1e-15
    assert float(err) < 1e-15
    w = design.window_energy(jnp.asarray(prob.target), jnp.asarray(prob.signal))
    assert abs(float(w) - float(eta)) < 1e-15
    # The shape error ignores the overall scale, and efficiency ignores light outside the grid sum.
    eta2, err2 = design.metrics(3 * jnp.asarray(prob.target), jnp.asarray(prob.target), jnp.asarray(prob.signal))
    assert abs(float(eta2) - 1) < 1e-15 and float(err2) < 1e-15


def test_target_carries_the_input_power() -> None:
    for name in SMALL["targets"]:
        prob = design.make_problem(SMALL, name)
        assert abs(prob.target.sum() / (prob.amp_in**2).sum() - 1) < 1e-14


def test_gerchberg_saxton_error_never_increases() -> None:
    """Fienup's error-reduction property: with a unitary propagator the target-plane amplitude error of
    successive GS iterates does not increase."""
    prob = design.make_problem(SMALL, "disc")
    h = transfer_function(prob.grid, prob.z, "asm")
    amp_t = jnp.sqrt(jnp.asarray(prob.target))
    phi = design.random_phases([5], prob.grid.n)[0]
    errors = []
    for _ in range(60):
        out = apply_tf(jnp.asarray(prob.amp_in) * jnp.exp(1j * phi), h)
        errors.append(float(jnp.sum((jnp.abs(out) - amp_t) ** 2)))
        phi = jnp.angle(apply_tf(amp_t * jnp.exp(1j * jnp.angle(out)), jnp.conj(h)))
    e = np.asarray(errors)
    assert np.all(np.diff(e) <= 1e-12 * e[0])
    assert e[-1] < 0.5 * e[0]


def test_both_methods_improve_on_the_random_start() -> None:
    for name in SMALL["targets"]:
        prob = design.make_problem(SMALL, name)
        phi0 = design.random_phases([0, 1], prob.grid.n)
        _, eta_gs, _ = design.run_gs(phi0, prob, 60)
        _, eta_ad, err_ad = design.run_adam(phi0, prob, 60, 0.3)
        loss = np.asarray(err_ad) ** 2 + 1 - np.asarray(eta_ad)
        assert np.all(np.asarray(eta_gs[-1]) > np.asarray(eta_gs[0]) + 0.3)
        assert np.all(loss[-1] < 0.5 * loss[0])


def test_scan_metrics_match_a_fresh_evaluation() -> None:
    prob = design.make_problem(SMALL, "disc")
    phi0 = design.random_phases([2], prob.grid.n)
    phi, eta, err = design.run_gs(phi0, prob, 10)
    e, r = design.metrics(design.intensity(phi, prob), jnp.asarray(prob.target), jnp.asarray(prob.signal))
    assert abs(float(eta[-1, 0]) - float(e[0])) < 1e-14
    assert abs(float(err[-1, 0]) - float(r[0])) < 1e-14


def test_committed_design_claims(committed: dict[str, Any]) -> None:
    d = committed["design"]
    for name, t in d["targets"].items():
        assert np.median(t["gs"]["final_eta"]) > np.median(t["adam"]["final_eta"])
        assert np.median(t["adam"]["final_err"]) < np.median(t["gs"]["final_err"])
        assert t["paired"]["err"]["adam_better"] == t["paired"]["err"]["of"]
        assert t["paired"]["eta"]["adam_better"] == 0
        assert t["gs"]["checkpoints"]["25"]["eta_median"] > t["adam"]["checkpoints"]["25"]["eta_median"]
        rates = [r["lr"] for r in t["lr_sweep"]]
        assert min(rates) < t["lr"] < max(rates), "chosen rate at the edge of the grid: widen it"
        assert t["z_over_zc"] < 1
        for m in ("gs", "adam"):
            assert t[m]["recheck_max_abs_eta_change"] < 1e-3
            assert t[m]["recheck_max_rel_err_change"] < 0.01
        gs_err = np.asarray(t["gs"]["final_err"])
        gs_eta = np.asarray(t["gs"]["final_eta"])
        adam_err = np.asarray(t["adam"]["final_err"])
        adam_eta = np.asarray(t["adam"]["final_eta"])
        n_starts = t["paired"]["err"]["of"]
        assert n_starts == 10
        assert gs_err.shape == gs_eta.shape == adam_err.shape == adam_eta.shape == (n_starts,)
        published_gs = design.metric_loss(gs_err, gs_eta)
        published_adam = design.metric_loss(adam_err, adam_eta)
        # Efficiency alone (the RMS weight set to zero) picks Gerchberg-Saxton on every committed start.
        # The published loss does not: gradient descent is lower on all ten top-hat starts and nine two-spot starts.
        assert np.all(gs_eta > adam_eta)
        wins = int(np.sum(published_adam < published_gs))
        assert wins == {"top-hat": 10, "two-spots": 9}[name]
