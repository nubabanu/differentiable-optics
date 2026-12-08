# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""Scalar wave propagation in JAX: angular spectrum, Fresnel, split-step, and phase-mask design.

float64 is switched on here because the verification compares against exact answers to round-off.
Every function also runs in float32 when it is given complex64 input.
"""

from typing import Any

import jax

_config: Any = jax.config
_config.update("jax_enable_x64", True)

from optics.grid import Grid  # noqa: E402

__all__ = ["Grid"]
