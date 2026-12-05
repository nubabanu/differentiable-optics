# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Zuhal Karadavut

"""The committed results/verification.json is what the code gives today.

Values at round-off level depend on the machine and the FFT library (a float32 result can be one rounding
step apart on another CPU), so values below 1e-6 on both sides are only bounded by the tests of their own
claim. Float32 values and anything below 1e-5 must agree within a factor of 2, everything else to 1e-6.
"""

import math
from collections.abc import Iterator
from typing import Any


def _leaves(x: Any, path: str = "") -> Iterator[tuple[str, Any]]:
    if isinstance(x, dict):
        for k, v in x.items():
            yield from _leaves(v, f"{path}/{k}")
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from _leaves(v, f"{path}/{i}")
    else:
        yield path, x


def test_verification_results_reproduce(live: dict[str, Any], committed: dict[str, Any]) -> None:
    saved = committed["verification"]
    checked = 0
    for case, result in live.items():
        old = dict(_leaves(saved[case]))
        for path, new in _leaves(result):
            ref = old[path]
            if isinstance(new, bool) or new is None or isinstance(new, str):
                assert new == ref, f"{case}{path}"
                continue
            if max(abs(new), abs(ref)) < 1e-6:
                continue
            if "f32" in path or min(abs(new), abs(ref)) < 1e-5:
                assert 0.5 * abs(ref) < abs(new) < 2 * abs(ref), f"{case}{path}: {new} vs {ref}"
                continue
            assert math.isclose(new, ref, rel_tol=1e-6, abs_tol=1e-12), f"{case}{path}: {new} vs {ref}"
            checked += 1
    assert checked > 200
