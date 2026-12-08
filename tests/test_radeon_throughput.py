# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Zuhal Karadavut

"""The committed OpenCL timing on the Radeon. The test does not launch a kernel."""

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_radeon_opencl_throughput_record() -> None:
    saved = json.loads((ROOT / "results" / "radeon_opencl.json").read_text(encoding="utf-8"))
    assert saved["gpu_throughput_measured"] is True
    assert saved["backend"] == "opencl"
    assert saved["cuda"] is False
    assert saved["nvidia_gpu"] is False
    assert saved["integrated_gpu_used"] is False
    assert saved["method"] == "angular-spectrum"
    assert saved["dtype"] == "complex64"
    assert saved["board_name"] == "AMD Radeon RX 6950 XT"
    assert saved["device_name"] == "gfx1030"
    assert saved["compute_units"] == 40
    assert saved["grid_n"] == 256
    assert saved["check_grid_n"] == 32
    note = str(saved["hardware_note"]).lower()
    assert "opencl" in note
    assert "radeon rx 6950 xt" in note
    assert "not a cuda or nvidia figure" in note
    assert "no nvidia gpu" in note
    n = int(saved["grid_n"])
    steps = int(saved["timed_steps"])
    span = float(saved["device_span_seconds"])
    fps = float(saved["fields_per_second"])
    cps = float(saved["cells_per_second"])
    assert math.isfinite(span) and span > 0.0
    assert math.isfinite(fps) and fps > 0.0
    assert math.isfinite(cps) and cps > 0.0
    assert math.isclose(fps, steps / span, rel_tol=1e-9)
    assert math.isclose(cps, fps * n * n, rel_tol=1e-9)
    assert math.isclose(float(saved["cells_per_field"]), n * n)
    for key in (
        "rel_l2_vs_jax_check",
        "rel_l2_vs_numpy_check",
        "rel_l2_vs_jax_random_check",
        "rel_l2_vs_numpy_random_check",
        "rel_l2_vs_jax_timed_grid",
        "rel_l2_vs_numpy_timed_grid",
    ):
        err = float(saved[key])
        assert math.isfinite(err)
        assert err < 1e-3
    assert saved["z_over_rayleigh"] == 1.0


def test_readme_limits_record_the_opencl_measurement() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    limits = readme.split("## Limits", 1)[1]
    assert "did not measure GPU throughput" not in limits
    assert "OpenCL" in limits
    assert "AMD Radeon RX 6950 XT" in limits
    assert "not a CUDA or NVIDIA figure" in limits
    assert "radeon_opencl.json" in limits
