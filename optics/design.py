# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""Phase-mask design: shape a Gaussian beam into a target intensity a distance z behind the mask.

Two methods on the same propagator, the same targets and the same random starting phases:
- Gerchberg-Saxton (GS): alternate projections between the mask plane (keep the input amplitude) and the
  target plane (impose the target amplitude, keep the phase).
- Gradient descent: jax.grad of a loss built from the two reported metrics, with Adam.

The mask (n_mask x n_mask pixels) sits in the middle of a grid padded by a factor 2, so light that leaves
the mask aperture is not wrapped back into the target plane as long as z <= z_critical of the mask grid.

lens_phases is a separate, fixed focusing phase. It is not one of the random starts above.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, cast

import jax
import jax.numpy as jnp
import numpy as np
import numpy.typing as npt

from optics.beams import gaussian
from optics.grid import Grid, embed
from optics.propagate import apply_tf, transfer_function


@dataclass(frozen=True)
class Problem:
    grid: Grid  # the padded propagation grid
    n_mask: int
    z: float
    amp_in: npt.NDArray[np.float64]  # input amplitude on the padded grid, zero outside the mask
    target: npt.NDArray[np.float64]  # target intensity, same total power as the input
    signal: npt.NDArray[np.bool_]  # bool: where the target is at least 1 % of its maximum

    @property
    def mask_grid(self) -> Grid:
        return Grid(self.n_mask, self.grid.dx, self.grid.wavelength, self.grid.n_medium)


def make_problem(cfg: dict[str, Any], target_name: str, pad: int = 2) -> Problem:
    mask = Grid(cfg["n_mask"], cfg["dx"], cfg["wavelength"])
    grid = mask.padded(pad)
    amp = np.abs(gaussian(mask, cfg["w_in"]))
    amp_in = np.asarray(embed(jnp.asarray(amp), grid.n), dtype=np.float64)
    x, y = grid.xy()
    t = cfg["targets"][target_name]
    if t["kind"] == "disc":
        target = (x**2 + y**2 <= t["radius"] ** 2).astype(np.float64)
    elif t["kind"] == "spots":
        target = np.zeros_like(x)
        for cx, cy in t["centres"]:
            target += np.exp(-2 * ((x - cx) ** 2 + (y - cy) ** 2) / t["w_spot"] ** 2)
    else:
        raise ValueError(t["kind"])
    target *= (amp_in**2).sum() / target.sum()
    signal = np.asarray(target >= 0.01 * target.max(), dtype=np.bool_)
    return Problem(grid, cfg["n_mask"], cfg["z"], amp_in, target, signal)


def intensity(phi: jax.Array, prob: Problem, h: jax.Array | None = None) -> jax.Array:
    if h is None:
        h = transfer_function(prob.grid, prob.z, "asm")
    u = apply_tf(jnp.asarray(prob.amp_in) * jnp.exp(1j * phi), h)
    return jnp.abs(u) ** 2


def window_energy(i: jax.Array, signal: jax.Array | npt.NDArray[np.bool_]) -> jax.Array:
    """Share of the optical power that lands inside the signal window.

    The same quantity as the efficiency from metrics: the window is where the target is at least 1 % of its peak.
    """
    s = jnp.asarray(signal, dtype=i.dtype)
    return jnp.sum(i * s, axis=(-2, -1)) / jnp.sum(i, axis=(-2, -1))


def metrics(
    i: jax.Array, target: jax.Array | npt.NDArray[np.float64], signal: jax.Array | npt.NDArray[np.bool_]
) -> tuple[jax.Array, jax.Array]:
    """Efficiency (share of the power inside the signal region) and RMS shape error inside it.

    The shape error compares the intensity with the target scaled by its best least-squares factor c, as a
    share of the mean of c * target over the region, so it does not depend on the efficiency.
    """
    s = jnp.asarray(signal, dtype=i.dtype)
    t_arr = jnp.asarray(target, dtype=i.dtype)
    eta = window_energy(i, s)
    t = t_arr * s
    c = jnp.sum(i * t, axis=(-2, -1)) / jnp.sum(t * t)
    c = c[..., None, None]
    rms = jnp.sqrt(jnp.sum(s * (i - c * t_arr) ** 2, axis=(-2, -1)) / jnp.sum(s))
    mean = jnp.sum(c * t, axis=(-2, -1)) / jnp.sum(s)
    return eta, rms / mean


def metric_loss(err: Any, eta: Any) -> Any:
    """Loss fixed before the published run: RMS error squared, plus the light outside the target.

    Efficiency alone is the same expression with the RMS term removed. On the committed starts
    that change of weight reverses who wins.
    """
    return err**2 + (1 - eta)


def design_loss(phi: jax.Array, prob: Problem, h: jax.Array) -> jax.Array:
    eta, err = metrics(intensity(phi, prob, h), prob.target, prob.signal)
    return cast(jax.Array, metric_loss(err, eta))


def run_gs(phi0: jax.Array, prob: Problem, iters: int) -> tuple[jax.Array, jax.Array, jax.Array]:
    """GS from the starting phases phi0 (batch, n, n). Returns final phases and per-iteration metrics.

    Metrics at index k are those of the phase after k iterations (index 0: the start).
    """
    h = transfer_function(prob.grid, prob.z, "asm")
    hc = jnp.conj(h)
    amp_in = jnp.asarray(prob.amp_in)
    amp_t = jnp.sqrt(jnp.asarray(prob.target))
    target, signal = jnp.asarray(prob.target), jnp.asarray(prob.signal)

    def step(phi: jax.Array, _: Any) -> tuple[jax.Array, tuple[jax.Array, jax.Array]]:
        out = apply_tf(amp_in * jnp.exp(1j * phi), h)
        m = metrics(jnp.abs(out) ** 2, target, signal)
        back = apply_tf(amp_t * jnp.exp(1j * jnp.angle(out)), hc)
        return jnp.angle(back), m

    phi, (eta, err) = jax.lax.scan(step, phi0, None, length=iters)
    eta_f, err_f = metrics(intensity(phi, prob, h), target, signal)
    return phi, jnp.concatenate([eta, eta_f[None]]), jnp.concatenate([err, err_f[None]])


def run_adam(
    phi0: jax.Array,
    prob: Problem,
    iters: int,
    lr: float,
    b1: float = 0.9,
    b2: float = 0.999,
    eps: float = 1e-8,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Adam on design_loss from phi0 (batch, n, n), each start independently. Same output as run_gs."""
    h = transfer_function(prob.grid, prob.z, "asm")
    target, signal = jnp.asarray(prob.target), jnp.asarray(prob.signal)
    amp_in = jnp.asarray(prob.amp_in)

    def loss(p: jax.Array) -> tuple[jax.Array, tuple[jax.Array, jax.Array]]:
        eta, err = metrics(jnp.abs(apply_tf(amp_in * jnp.exp(1j * p), h)) ** 2, target, signal)
        return metric_loss(err, eta), (eta, err)

    value_and_grad = jax.vmap(jax.value_and_grad(loss, has_aux=True))

    def step(
        state: tuple[jax.Array, jax.Array, jax.Array], t: jax.Array
    ) -> tuple[tuple[jax.Array, jax.Array, jax.Array], tuple[jax.Array, jax.Array]]:
        phi, m, v = state
        (_, mt), g = value_and_grad(phi)
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g**2
        mhat = m / (1 - b1 ** (t + 1))
        vhat = v / (1 - b2 ** (t + 1))
        return (phi - lr * mhat / (jnp.sqrt(vhat) + eps), m, v), mt

    zeros = jnp.zeros_like(phi0)
    (phi, _, _), (eta, err) = jax.lax.scan(step, (phi0, zeros, zeros), jnp.arange(iters))
    eta_f, err_f = metrics(jnp.abs(apply_tf(amp_in * jnp.exp(1j * phi), h)) ** 2, target, signal)
    return phi, jnp.concatenate([eta, eta_f[None]]), jnp.concatenate([err, err_f[None]])


def lens_phases(grid: Grid, focal_lengths: Sequence[float]) -> jax.Array:
    """Quadratic thin-lens phases, phi = -k r^2 / (2 f), one array per focal length.

    Each phase is fixed by its focal length. Nothing here is drawn from a random generator, so a run that
    starts from these phases is not another draw of the published random-phase sweep.
    """
    r2 = jnp.asarray(grid.r2())
    k = float(grid.k)
    return jnp.stack([(-k * r2) / (2.0 * float(f)) for f in focal_lengths])


def random_phases(seeds: Sequence[int], n: int) -> jax.Array:
    return jnp.stack([jax.random.uniform(jax.random.key(int(s)), (n, n), minval=0.0, maxval=2 * np.pi) for s in seeds])


def adjoint_gradient(phi: jax.Array, prob: Problem, h: jax.Array) -> jax.Array:
    """Gradient of L = sum((I - T)^2) with respect to the phase, by hand: one forward and one adjoint propagation.

    With U_in = A exp(i phi), U_out = P U_in and G = dL/dconj(U_out) = 2 (I - T) U_out:
    dL/dphi = -2 Im(U_in conj(P^H G)).
    """
    u_in = jnp.asarray(prob.amp_in) * jnp.exp(1j * phi)
    u_out = apply_tf(u_in, h)
    g = 2 * (jnp.abs(u_out) ** 2 - jnp.asarray(prob.target)) * u_out
    back = apply_tf(g, jnp.conj(h))
    return -2 * jnp.imag(u_in * jnp.conj(back))


def squared_loss(phi: jax.Array, prob: Problem, h: jax.Array) -> jax.Array:
    return jnp.sum((intensity(phi, prob, h) - jnp.asarray(prob.target)) ** 2)
