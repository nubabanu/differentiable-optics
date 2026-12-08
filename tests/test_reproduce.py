# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""The committed results/verification.json is what the code gives today.

Values at round-off level depend on the machine and the FFT library (a float32 result can be one rounding
step apart on another CPU), so values below 1e-6 on both sides are only bounded by the tests of their own
claim. Float32 values and anything below 1e-5 must agree within a factor of 2, everything else to 1e-6.
"""

import json
import math
import re
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from scripts import run_verification

ROOT = Path(__file__).resolve().parents[1]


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


def test_quickstart_smoke_verification(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    nb = json.loads((ROOT / "notebooks" / "quickstart.ipynb").read_text(encoding="utf-8"))
    commands = "\n".join("".join(cell.get("source", [])) for cell in nb["cells"])
    match = re.search(r"python -m scripts\.run_verification --config (\S+)", commands)
    assert match is not None
    config_rel = match.group(1)
    config_path = ROOT / config_rel
    assert config_path.is_file()
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    assert "verification" in cfg

    monkeypatch.setattr(
        sys,
        "argv",
        ["run_verification", "--config", str(config_path), "--results", str(tmp_path)],
    )
    run_verification.main()

    out_path = tmp_path / "verification.json"
    assert out_path.is_file()
    result = json.loads(out_path.read_text(encoding="utf-8"))
    expected_cases = {
        "gaussian",
        "refinement",
        "window",
        "nonparaxial",
        "energy",
        "band_edge",
        "precision",
        "grin",
        "gradient_check",
    }
    assert expected_cases.issubset(result.keys())
    for case in expected_cases:
        for path, val in _leaves(result[case]):
            if isinstance(val, float):
                assert math.isfinite(val), f"{case}{path} is not finite: {val}"
    assert result["gaussian"]["rows"][0]["f64"]["field_rel_l2"] < 1e-6
    assert result["gradient_check"]["grad_vs_adjoint_max_rel"] < 1e-12
