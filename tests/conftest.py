import json
from pathlib import Path

import pytest

from optics import verify

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def cfg():
    return json.loads((ROOT / "configs" / "full.json").read_text())


@pytest.fixture(scope="session")
def live(cfg):
    """Every verification case, computed now with the settings of the committed run."""
    c = cfg["verification"]
    lam = c["wavelength"]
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
def committed():
    return {
        "verification": json.loads((ROOT / "results" / "verification.json").read_text()),
        "design": json.loads((ROOT / "results" / "design.json").read_text()),
    }
