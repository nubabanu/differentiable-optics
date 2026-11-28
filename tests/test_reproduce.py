"""The committed results/verification.json is what the code gives today.

Values at round-off level depend on the machine and the FFT library: below 1e-10 they are skipped, and
float32 values and anything below 1e-5 must only agree within a factor of 2. Everything else must agree to
1e-6.
"""

import math


def _leaves(x, path=""):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from _leaves(v, f"{path}/{k}")
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from _leaves(v, f"{path}/{i}")
    else:
        yield path, x


def test_verification_results_reproduce(live, committed):
    saved = committed["verification"]
    checked = 0
    for case, result in live.items():
        old = dict(_leaves(saved[case]))
        for path, new in _leaves(result):
            ref = old[path]
            if isinstance(new, bool) or new is None or isinstance(new, str):
                assert new == ref, f"{case}{path}"
                continue
            if abs(new) < 1e-10 and abs(ref) < 1e-10:
                continue
            if "f32" in path or min(abs(new), abs(ref)) < 1e-5:
                assert 0.5 < abs(new) / abs(ref) < 2, f"{case}{path}: {new} vs {ref}"
                continue
            assert math.isclose(new, ref, rel_tol=1e-6, abs_tol=1e-12), f"{case}{path}: {new} vs {ref}"
            checked += 1
    assert checked > 200
