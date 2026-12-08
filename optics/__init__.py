# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""Scalar wave propagation in JAX: angular spectrum, Fresnel, split-step, and phase-mask design.

float64 stays off until ``enable_x64`` is called. The tests and the run scripts call it before
building any array, because the verification compares against exact answers to round-off.
Every function also runs in float32 when it is given complex64 input.
"""

from typing import Any

import jax

from optics.grid import Grid


def enable_x64() -> None:
    """Turn on float64 for this process. Call it before the first JAX array is created."""
    config: Any = jax.config
    config.update("jax_enable_x64", True)


__all__ = ["Grid", "enable_x64"]
