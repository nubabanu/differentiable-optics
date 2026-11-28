"""Phase-mask design: shape a Gaussian beam into a target intensity a distance z behind the mask.

Two methods on the same propagator, the same targets and the same random starting phases:
- Gerchberg-Saxton (GS): alternate projections between the mask plane (keep the input amplitude) and the
  target plane (impose the target amplitude, keep the phase).
- Gradient descent: jax.grad of a loss built from the two reported metrics, with Adam.

The mask (n_mask x n_mask pixels) sits in the middle of a grid padded by a factor 2, so light that leaves
the mask aperture is not wrapped back into the target plane as long as z <= z_critical of the mask grid.
"""

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from optics.beams import gaussian
from optics.grid import Grid, embed
from optics.propagate import apply_tf, transfer_function


@dataclass(frozen=True)
class Problem:
    grid: Grid  # the padded propagation grid
    n_mask: int
    z: float
    amp_in: np.ndarray  # input amplitude on the padded grid, zero outside the mask
    target: np.ndarray  # target intensity, same total power as the input
    signal: np.ndarray  # bool: where the target is at least 1 % of its maximum

    @property
    def mask_grid(self) -> Grid:
        return Grid(self.n_mask, self.grid.dx, self.grid.wavelength, self.grid.n_medium)


def make_problem(cfg: dict, target_name: str, pad: int = 2) -> Problem:
    mask = Grid(cfg["n_mask"], cfg["dx"], cfg["wavelength"])
    grid = mask.padded(pad)
    amp = np.abs(gaussian(mask, cfg["w_in"]))
    amp_in = np.asarray(embed(jnp.asarray(amp), grid.n))
    x, y = grid.xy()
    t = cfg["targets"][target_name]
    if t["kind"] == "disc":
        target = (x**2 + y**2 <= t["radius"] ** 2).astype(float)
    elif t["kind"] == "spots":
        target = np.zeros_like(x)
        for cx, cy in t["centres"]:
            target += np.exp(-2 * ((x - cx) ** 2 + (y - cy) ** 2) / t["w_spot"] ** 2)
    else:
        raise ValueError(t["kind"])
    target *= (amp_in**2).sum() / target.sum()
    signal = target >= 0.01 * target.max()
    return Problem(grid, cfg["n_mask"], cfg["z"], amp_in, target, signal)


def intensity(phi, prob: Problem, h=None):
    if h is None:
        h = transfer_function(prob.grid, prob.z, "asm")
    u = apply_tf(prob.amp_in * jnp.exp(1j * phi), h)
    return jnp.abs(u) ** 2


def metrics(i, target, signal):
    """Efficiency (share of the power inside the signal region) and RMS shape error inside it.

    The shape error compares the intensity with the target scaled by its best least-squares factor c, as a
    share of the mean of c * target over the region, so it does not depend on the efficiency.
    """
    s = signal.astype(i.dtype)
    eta = jnp.sum(i * s, axis=(-2, -1)) / jnp.sum(i, axis=(-2, -1))
    t = target * s
    c = jnp.sum(i * t, axis=(-2, -1)) / jnp.sum(t * t)
    c = c[..., None, None]
    rms = jnp.sqrt(jnp.sum(s * (i - c * target) ** 2, axis=(-2, -1)) / jnp.sum(s))
    mean = jnp.sum(c * t, axis=(-2, -1)) / jnp.sum(s)
    return eta, rms / mean


def design_loss(phi, prob: Problem, h):
    eta, err = metrics(intensity(phi, prob, h), prob.target, prob.signal)
    return err**2 + (1 - eta)


def run_gs(phi0, prob: Problem, iters: int):
    """GS from the starting phases phi0 (batch, n, n). Returns final phases and per-iteration metrics.

    Metrics at index k are those of the phase after k iterations (index 0: the start).
    """
    h = transfer_function(prob.grid, prob.z, "asm")
    hc = jnp.conj(h)
    amp_in = jnp.asarray(prob.amp_in)
    amp_t = jnp.sqrt(jnp.asarray(prob.target))
    target, signal = jnp.asarray(prob.target), jnp.asarray(prob.signal)

    def step(phi, _):
        out = apply_tf(amp_in * jnp.exp(1j * phi), h)
        m = metrics(jnp.abs(out) ** 2, target, signal)
        back = apply_tf(amp_t * jnp.exp(1j * jnp.angle(out)), hc)
        return jnp.angle(back), m

    phi, (eta, err) = jax.lax.scan(step, phi0, None, length=iters)
    eta_f, err_f = metrics(intensity(phi, prob, h), target, signal)
    return phi, jnp.concatenate([eta, eta_f[None]]), jnp.concatenate([err, err_f[None]])


def run_adam(phi0, prob: Problem, iters: int, lr: float, b1=0.9, b2=0.999, eps=1e-8):
    """Adam on design_loss from phi0 (batch, n, n), each start independently. Same output as run_gs."""
    h = transfer_function(prob.grid, prob.z, "asm")
    target, signal = jnp.asarray(prob.target), jnp.asarray(prob.signal)
    amp_in = jnp.asarray(prob.amp_in)

    def loss(p):
        eta, err = metrics(jnp.abs(apply_tf(amp_in * jnp.exp(1j * p), h)) ** 2, target, signal)
        return err**2 + (1 - eta), (eta, err)

    value_and_grad = jax.vmap(jax.value_and_grad(loss, has_aux=True))

    def step(state, t):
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


def random_phases(seeds, n: int) -> jnp.ndarray:
    return jnp.stack([jax.random.uniform(jax.random.key(int(s)), (n, n), minval=0.0, maxval=2 * np.pi) for s in seeds])


def adjoint_gradient(phi, prob: Problem, h):
    """Gradient of L = sum((I - T)^2) with respect to the phase, by hand: one forward and one adjoint propagation.

    With U_in = A exp(i phi), U_out = P U_in and G = dL/dconj(U_out) = 2 (I - T) U_out:
    dL/dphi = -2 Im(U_in conj(P^H G)).
    """
    u_in = prob.amp_in * jnp.exp(1j * phi)
    u_out = apply_tf(u_in, h)
    g = 2 * (jnp.abs(u_out) ** 2 - prob.target) * u_out
    back = apply_tf(g, jnp.conj(h))
    return -2 * jnp.imag(u_in * jnp.conj(back))


def squared_loss(phi, prob: Problem, h):
    return jnp.sum((intensity(phi, prob, h) - prob.target) ** 2)
