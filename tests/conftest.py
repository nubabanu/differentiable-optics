# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

import json
from pathlib import Path
from typing import Any

import pytest

from optics import enable_x64

enable_x64()

from optics import verify  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def cfg() -> dict[str, Any]:
    data: dict[str, Any] = json.loads((ROOT / "configs" / "full.json").read_text(encoding="utf-8"))
    return data


@pytest.fixture(scope="session")
def live(cfg: dict[str, Any]) -> dict[str, Any]:
    """Every verification case, computed now with the settings of the committed run."""
    c = cfg["verification"]
    lam = float(c["wavelength"])
    return {
        "gaussian": verify.gaussian_free_space(c["gaussian"], lam),
        "refinement": verify.grid_refinement(c["refinement"], lam),
        "window": verify.window_size(c["window"], lam),
        "nonparaxial": verify.nonparaxial(c["nonparaxial"]),
        "energy": verify.energy_conservation(c["energy"], lam),
        "band_edge": verify.band_edge(c["band_edge"], lam),
        "precision": verify.precision(c["precision"], lam),
        "grin": verify.grin(c["grin"], lam),
        "gradient_check": verify.gradient_check(c["gradient_check"]),
    }


@pytest.fixture(scope="session")
def committed() -> dict[str, Any]:
    return {
        "verification": json.loads((ROOT / "results" / "verification.json").read_text(encoding="utf-8")),
        "design": json.loads((ROOT / "results" / "design.json").read_text(encoding="utf-8")),
    }
