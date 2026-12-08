# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""Exact paraxial Gaussian beams (complex beam parameter, ABCD law) and beam measures.

Convention: envelope U = (q0 / q) exp(i k r^2 / (2 q)) with q = z - i zR in free space, so that
|U(0, z)| = w0 / w(z) and arg U(0, z) = -arctan(z / zR) (Gouy phase). Computed in NumPy float64.
"""

from typing import Any

import numpy as np
import numpy.typing as npt

from optics.grid import Grid


def rayleigh_range(w0: float, wavelength_medium: float) -> float:
    return float(np.pi * w0**2 / wavelength_medium)


def beam_radius(w0: float, wavelength_medium: float, z: npt.ArrayLike) -> npt.NDArray[np.float64]:
    zr = rayleigh_range(w0, wavelength_medium)
    return np.asarray(w0 * np.sqrt(1 + (np.asarray(z, dtype=np.float64) / zr) ** 2), dtype=np.float64)


def free_space_abcd(z: float) -> tuple[float, float, float, float]:
    return 1.0, z, 0.0, 1.0


def grin_abcd(g: float, z: float) -> tuple[float, float, float, float]:
    """Parabolic index n = n0 (1 - g^2 r^2 / 2): a continuous lens."""
    return float(np.cos(g * z)), float(np.sin(g * z) / g), float(-g * np.sin(g * z)), float(np.cos(g * z))


def gaussian(
    grid: Grid,
    w0: float,
    z: float = 0.0,
    abcd: tuple[float, float, float, float] | None = None,
    shift: tuple[float, float] = (0.0, 0.0),
) -> npt.NDArray[np.complex128]:
    """Envelope of a beam with waist w0 at z = 0 (peak amplitude 1), after free space z or a given ABCD system."""
    a, b, c, d = free_space_abcd(z) if abcd is None else abcd
    zr = rayleigh_range(w0, grid.wavelength_medium)
    q0 = -1j * zr
    q = (a * q0 + b) / (c * q0 + d)
    x, y = grid.xy()
    r2 = (x - shift[0]) ** 2 + (y - shift[1]) ** 2
    return np.asarray((1.0 / (a + b / q0)) * np.exp(1j * grid.k * r2 / (2 * q)), dtype=np.complex128)


def periodic_gaussian(grid: Grid, w0: float, z: float = 0.0, images: int = 4) -> npt.NDArray[np.complex128]:
    """The same beam summed over the periodic copies of the window, (2 images + 1)^2 of them."""
    total = np.zeros((grid.n, grid.n), dtype=np.complex128)
    for i in range(-images, images + 1):
        for j in range(-images, images + 1):
            total += gaussian(grid, w0, z, shift=(i * grid.width, j * grid.width))
    return total


def second_moment_radius(intensity: npt.ArrayLike, grid: Grid) -> float:
    """w = sqrt(2 <r^2>) about the centroid; equals the 1/e^2 radius for a Gaussian (ISO 11146 second moments)."""
    i = np.asarray(intensity, dtype=np.float64)
    x, y = grid.xy()
    p = i.sum()
    xc, yc = (x * i).sum() / p, (y * i).sum() / p
    r2 = ((x - xc) ** 2 + (y - yc) ** 2) * i
    return float(np.sqrt(2 * r2.sum() / p))


def on_axis(u: Any, grid: Grid) -> Any:
    c = grid.n // 2
    return u[..., c, c]
