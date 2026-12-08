# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""Free-space propagation (angular spectrum, Fresnel) and split-step propagation through a medium.

All fields are envelopes: the carrier exp(i k z) of the plane wave along z is taken out, so a field that
does not change shape stays constant. Arrays are (..., n, n); leading axes are a batch.
"""

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.typing import DTypeLike

from optics.grid import Grid


def real_dtype(dtype: DTypeLike) -> jax.numpy.dtype:
    return jnp.zeros((), dtype).real.dtype


def _spectrum_geometry(
    grid: Grid, z: float | jax.Array, dtype: DTypeLike
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Mask and axial wavenumber shared by the stable and naive angular-spectrum transfers.

    Returns ``(s, kz, propagating, root, decay)`` with ``s = (lambda f)^2``.
    """
    rdt = real_dtype(dtype)
    s = jnp.asarray(grid.wavelength_medium**2 * grid.f2(), rdt)
    kz = jnp.asarray(grid.k, rdt) * z
    propagating = s <= 1
    root = jnp.sqrt(jnp.where(propagating, 1 - s, 0))
    decay = jnp.sqrt(jnp.where(propagating, 0, s - 1))
    return s, kz, propagating, root, decay


def angular_spectrum_tf(grid: Grid, z: float | jax.Array, dtype: DTypeLike = jnp.complex128) -> jax.Array:
    """Exact transfer function of the Helmholtz equation, carrier removed.

    Propagating part (s = (lambda f)^2 <= 1): exp(i k z (sqrt(1 - s) - 1)). The phase is computed as
    -k z s / (1 + sqrt(1 - s)), the same number without the cancellation of 1 - s and sqrt(1 - s) - 1.
    Evanescent part (s > 1): exp(-k z sqrt(s - 1)) exp(-i k z).
    """
    s, kz, prop, root, decay = _spectrum_geometry(grid, z, dtype)
    phase = -kz * s / (1 + root)
    return jnp.where(prop, jnp.exp(1j * phase), jnp.exp(-kz * decay - 1j * kz)).astype(dtype)


def angular_spectrum_tf_naive(grid: Grid, z: float | jax.Array, dtype: DTypeLike = jnp.complex128) -> jax.Array:
    """The transfer function as it is usually written, carrier included: exp(i k z sqrt(1 - s)).

    Used only to measure what this form costs in float32. Its output is the full field, not the envelope;
    compare intensities.
    """
    _s, kz, prop, root, decay = _spectrum_geometry(grid, z, dtype)
    return jnp.where(prop, jnp.exp(1j * kz * root), jnp.exp(-kz * decay)).astype(dtype)


def fresnel_tf(grid: Grid, z: float | jax.Array, dtype: DTypeLike = jnp.complex128) -> jax.Array:
    """Paraxial transfer function exp(-i pi lambda z f^2), carrier removed."""
    rdt = real_dtype(dtype)
    a = jnp.asarray(np.pi * grid.wavelength_medium * grid.f2(), rdt)
    return jnp.exp(-1j * a * z).astype(dtype)


def transfer_function(
    grid: Grid, z: float | jax.Array, method: str = "asm", dtype: DTypeLike = jnp.complex128
) -> jax.Array:
    if method == "asm":
        return angular_spectrum_tf(grid, z, dtype)
    if method == "fresnel":
        return fresnel_tf(grid, z, dtype)
    if method == "asm-naive":
        return angular_spectrum_tf_naive(grid, z, dtype)
    raise ValueError(f"unknown method {method!r}")


def apply_tf(u: jax.Array, h: jax.Array) -> jax.Array:
    return jnp.fft.ifft2(jnp.fft.fft2(u) * h)


def propagate(u: jax.Array, grid: Grid, z: float | jax.Array, method: str = "asm") -> jax.Array:
    """Field after a distance z of free space (in the medium of the grid)."""
    return apply_tf(u, transfer_function(grid, z, method, u.dtype))


def propagate_adjoint(u: jax.Array, grid: Grid, z: float | jax.Array, method: str = "asm") -> jax.Array:
    """Adjoint of propagate: the same filter with the conjugate transfer function."""
    return apply_tf(u, jnp.conj(transfer_function(grid, z, method, u.dtype)))


def split_step(u: jax.Array, grid: Grid, z: float, steps: int, delta_n: Any) -> jax.Array:
    """Paraxial propagation through an index n_medium + delta_n(x, y), symmetric (Strang) splitting.

    Equation: dU/dz = i/(2k) laplacian(U) + i k0 delta_n U, with k = k0 n_medium. Each step is half a step
    of diffraction, the full phase of the index, half a step of diffraction. Error O(dz^2) per unit length.
    """
    dtype = u.dtype
    rdt = real_dtype(dtype)
    dz = z / steps
    h_half = fresnel_tf(grid, dz / 2, dtype)
    k0 = 2 * np.pi / grid.wavelength
    lens = jnp.exp(1j * jnp.asarray(k0 * dz * np.asarray(delta_n), rdt)).astype(dtype)

    def body(_: Any, v: jax.Array) -> jax.Array:
        v = apply_tf(v, h_half)
        v = v * lens
        return apply_tf(v, h_half)

    out: jax.Array = lax.fori_loop(0, steps, body, u)
    return out


def energy(u: jax.Array) -> jax.Array:
    """Sum of |u|^2 over the grid (power up to the factor dx^2)."""
    return jnp.sum(jnp.abs(u) ** 2, axis=(-2, -1))
