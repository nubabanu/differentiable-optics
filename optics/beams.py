"""Exact paraxial Gaussian beams (complex beam parameter, ABCD law) and beam measures.

Convention: envelope U = (q0 / q) exp(i k r^2 / (2 q)) with q = z - i zR in free space, so that
|U(0, z)| = w0 / w(z) and arg U(0, z) = -arctan(z / zR) (Gouy phase). Computed in NumPy float64.
"""

import numpy as np

from optics.grid import Grid


def rayleigh_range(w0: float, wavelength_medium: float) -> float:
    return np.pi * w0**2 / wavelength_medium


def beam_radius(w0: float, wavelength_medium: float, z) -> np.ndarray:
    zr = rayleigh_range(w0, wavelength_medium)
    return w0 * np.sqrt(1 + (np.asarray(z) / zr) ** 2)


def gouy_phase(w0: float, wavelength_medium: float, z) -> np.ndarray:
    return np.arctan(np.asarray(z) / rayleigh_range(w0, wavelength_medium))


def free_space_abcd(z: float):
    return 1.0, z, 0.0, 1.0


def grin_abcd(g: float, z: float):
    """Parabolic index n = n0 (1 - g^2 r^2 / 2): a continuous lens."""
    return np.cos(g * z), np.sin(g * z) / g, -g * np.sin(g * z), np.cos(g * z)


def gaussian(grid: Grid, w0: float, z: float = 0.0, abcd=None, shift=(0.0, 0.0)) -> np.ndarray:
    """Envelope of a beam with waist w0 at z = 0 (peak amplitude 1), after free space z or a given ABCD system."""
    a, b, c, d = free_space_abcd(z) if abcd is None else abcd
    zr = rayleigh_range(w0, grid.wavelength_medium)
    q0 = -1j * zr
    q = (a * q0 + b) / (c * q0 + d)
    x, y = grid.xy()
    r2 = (x - shift[0]) ** 2 + (y - shift[1]) ** 2
    return (1.0 / (a + b / q0)) * np.exp(1j * grid.k * r2 / (2 * q))


def periodic_gaussian(grid: Grid, w0: float, z: float = 0.0, images: int = 4) -> np.ndarray:
    """The same beam summed over the periodic copies of the window, (2 images + 1)^2 of them."""
    total = np.zeros((grid.n, grid.n), dtype=complex)
    for i in range(-images, images + 1):
        for j in range(-images, images + 1):
            total += gaussian(grid, w0, z, shift=(i * grid.width, j * grid.width))
    return total


def second_moment_radius(intensity, grid: Grid) -> float:
    """w = sqrt(2 <r^2>) about the centroid; equals the 1/e^2 radius for a Gaussian (ISO 11146 second moments)."""
    i = np.asarray(intensity, dtype=float)
    x, y = grid.xy()
    p = i.sum()
    xc, yc = (x * i).sum() / p, (y * i).sum() / p
    r2 = ((x - xc) ** 2 + (y - yc) ** 2) * i
    return float(np.sqrt(2 * r2.sum() / p))


def on_axis(u, grid: Grid):
    c = grid.n // 2
    return u[..., c, c]
