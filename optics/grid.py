# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""A square sampling grid in the transverse plane."""

from dataclasses import dataclass
from typing import Any

import jax
import numpy as np
import numpy.typing as npt


@dataclass(frozen=True)
class Grid:
    """n x n samples, spacing dx [m], vacuum wavelength [m], refractive index of the medium.

    x = 0 sits at index n // 2. The FFT treats the window as one tile of a periodic plane.
    """

    n: int
    dx: float
    wavelength: float
    n_medium: float = 1.0

    @property
    def width(self) -> float:
        return self.n * self.dx

    @property
    def wavelength_medium(self) -> float:
        return self.wavelength / self.n_medium

    @property
    def k(self) -> float:
        """Wavenumber in the medium [1/m]."""
        return float(2.0 * np.pi / self.wavelength_medium)

    @property
    def z_critical(self) -> float:
        """Distance up to which the transfer function is sampled without aliasing at the band edge.

        The phase of exp(-i pi lambda z f^2) changes by pi lambda z / (n dx^2) between the last two frequency
        samples (spacing 1/(n dx), last sample 1/(2 dx)). Keeping that step at or below pi gives
        z <= n dx^2 / lambda. It is also the distance at which light at the band edge, travelling at the angle
        lambda / (2 dx), has moved half a window sideways.
        """
        return self.n * self.dx**2 / self.wavelength_medium

    def x(self) -> npt.NDArray[np.float64]:
        return np.asarray((np.arange(self.n) - self.n // 2) * self.dx, dtype=np.float64)

    def xy(self) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        x = self.x()
        gx, gy = np.meshgrid(x, x, indexing="xy")
        return np.asarray(gx, dtype=np.float64), np.asarray(gy, dtype=np.float64)

    def r2(self) -> npt.NDArray[np.float64]:
        x, y = self.xy()
        return x**2 + y**2

    def f(self) -> npt.NDArray[np.float64]:
        return np.asarray(np.fft.fftfreq(self.n, d=self.dx), dtype=np.float64)

    def f2(self) -> npt.NDArray[np.float64]:
        """fx^2 + fy^2 in FFT order [1/m^2]."""
        f = self.f()
        fx, fy = np.meshgrid(f, f, indexing="xy")
        return np.asarray(fx**2 + fy**2, dtype=np.float64)

    def padded(self, factor: int) -> "Grid":
        return Grid(self.n * factor, self.dx, self.wavelength, self.n_medium)


def embed(u: jax.Array, n_out: int) -> jax.Array:
    """Place an n x n array in the centre of an n_out x n_out array of zeros (same index of x = 0)."""
    import jax.numpy as jnp

    n = u.shape[-1]
    lo = n_out // 2 - n // 2
    out = jnp.zeros((*u.shape[:-2], n_out, n_out), dtype=u.dtype)
    return out.at[..., lo : lo + n, lo : lo + n].set(u)


def crop(u: Any, n: int) -> Any:
    """Inverse of embed: the central n x n block."""
    n_in = u.shape[-1]
    lo = n_in // 2 - n // 2
    return u[..., lo : lo + n, lo : lo + n]
