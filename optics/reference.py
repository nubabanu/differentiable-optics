# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""An independent reference: the exact (non-paraxial) on-axis field of a Gaussian, by quadrature.

The input exp(-r^2 / w0^2) has the 2D spectrum pi w0^2 exp(-pi^2 w0^2 rho^2). Propagated with the exact
transfer function and evaluated on the axis, with u = pi^2 w0^2 rho^2 and theta = lambda / (pi w0):

    U(0, z) = integral_0^inf exp(-u) exp(i (2 zeta / theta^2) (sqrt(1 - theta^2 u) - 1)) du,  zeta = z / zR,

evanescent for u > 1 / theta^2. The paraxial limit is 1 / (1 + i zeta). No FFT and no grid are involved.
"""

from collections.abc import Callable

import numpy as np
from scipy import integrate

_U_MAX = 80.0  # exp(-80) = 1.8e-35: the rest of the integral is far below round-off


def _quad_complex(f: Callable[[float], complex], a: float, b: float) -> complex:
    re, _ = integrate.quad(lambda u: f(u).real, a, b, limit=2000, epsabs=1e-15, epsrel=1e-13)
    im, _ = integrate.quad(lambda u: f(u).imag, a, b, limit=2000, epsabs=1e-15, epsrel=1e-13)
    return complex(re + 1j * im)


def on_axis_exact(zeta: float, theta: float) -> complex:
    """Envelope (carrier exp(i k z) removed) of the exact on-axis field, peak input amplitude 1."""
    c = 2 * zeta / theta**2  # = k z

    def prop(u: float) -> complex:
        root = float(np.sqrt(1 - theta**2 * u))
        return complex(np.exp(-u) * np.exp(-1j * 2 * zeta * u / (1 + root)))

    def evan(u: float) -> complex:
        return complex(np.exp(-u) * np.exp(-c * np.sqrt(theta**2 * u - 1)) * np.exp(-1j * c))

    u_edge = 1 / theta**2
    if u_edge >= _U_MAX:
        return _quad_complex(prop, 0.0, _U_MAX)
    return _quad_complex(prop, 0.0, u_edge) + _quad_complex(evan, u_edge, u_edge + _U_MAX)


def on_axis_exact_substituted(zeta: float, theta: float) -> complex:
    """The same integral in the variable t = sqrt(|1 - theta^2 u|), which removes the square-root edge at
    u = 1 / theta^2. A second, differently computed reference for the first."""
    c = 2 * zeta / theta**2

    def prop(t: float) -> complex:
        return complex(np.exp(-(1 - t * t) / theta**2) * np.exp(1j * c * (t - 1)) * 2 * t / theta**2)

    def evan(t: float) -> complex:
        return complex(np.exp(-(1 + t * t) / theta**2) * np.exp(-c * t) * np.exp(-1j * c) * 2 * t / theta**2)

    t0 = float(np.sqrt(max(0.0, 1 - _U_MAX * theta**2)))
    return _quad_complex(prop, t0, 1.0) + _quad_complex(evan, 0.0, float(np.sqrt(_U_MAX) * theta))


def on_axis_paraxial(zeta: float) -> complex:
    return 1 / (1 + 1j * zeta)


def paraxial_deviation_leading_order(zeta: float, theta: float) -> float:
    """|U_exact / U_paraxial - 1| to leading order in theta: zeta theta^2 / (2 (1 + zeta^2)).

    From sqrt(1 - s) = 1 - s/2 - s^2/8 - ...: the s^2 term adds the phase -zeta theta^2 u^2 / 4 under the
    integral, which integrates to a relative change -i zeta theta^2 / (2 (1 + i zeta)^2).
    """
    return zeta * theta**2 / (2 * (1 + zeta**2))
