# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""The committed OpenCL timing on the Radeon. The test does not launch a kernel."""

import json
import math
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest

from scripts import run_radeon_throughput as radeon

ROOT = Path(__file__).resolve().parents[1]


class _FakeLogicError(Exception):
    pass


@dataclass
class _FakeDevice:
    name: str
    max_compute_units: int
    extensions: str
    board: str | None = None
    fail_board_query: bool = False
    forbid_get_info: bool = False

    def get_info(self, info_id: int) -> str:
        if self.forbid_get_info:
            raise AssertionError("get_info must not be called without cl_amd_device_attribute_query")
        if self.fail_board_query:
            raise _FakeLogicError("BOARD_NAME_AMD unsupported")
        assert info_id == 0x4038
        assert self.board is not None
        return self.board


class _FakePlatform:
    def __init__(self, devices: list[_FakeDevice]) -> None:
        self._devices = devices

    def get_devices(self) -> list[_FakeDevice]:
        return list(self._devices)


def _fake_opencl(platforms: list[_FakePlatform] | None = None, *, platform_error: Exception | None = None) -> Any:
    def get_platforms() -> list[_FakePlatform]:
        if platform_error is not None:
            raise platform_error
        return list(platforms or [])

    return SimpleNamespace(
        LogicError=_FakeLogicError,
        device_info=SimpleNamespace(BOARD_NAME_AMD=0x4038),
        get_platforms=get_platforms,
    )


class _FakeQueue:
    def __init__(self) -> None:
        self.finishes = 0

    def finish(self) -> None:
        self.finishes += 1


class _FakeStep:
    def __init__(self, n: int) -> None:
        self.n = n
        self.queue = _FakeQueue()
        self.enqueues = 0

    def enqueue(self) -> list[Any]:
        self.enqueues += 1
        return []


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


def test_board_name_checks_amd_extension_and_handles_logic_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(radeon, "cl", _fake_opencl())
    non_amd = _FakeDevice(
        name="Intel(R) UHD Graphics",
        max_compute_units=24,
        extensions="cl_khr_fp64 cl_khr_icd",
        forbid_get_info=True,
    )
    broken_amd = _FakeDevice(
        name="gfx1030",
        max_compute_units=40,
        extensions="cl_amd_device_attribute_query cl_khr_fp64",
        fail_board_query=True,
    )
    radeon_dev = _FakeDevice(
        name="gfx1030",
        max_compute_units=40,
        extensions="cl_khr_fp64 cl_amd_device_attribute_query",
        board="  AMD Radeon RX 6950 XT  ",
    )
    assert radeon.board_name(non_amd) == ""
    assert radeon.board_name(broken_amd) == ""
    assert radeon.board_name(radeon_dev) == radeon.REQUIRED_BOARD


def test_select_device_skips_non_amd_and_finds_radeon(monkeypatch: pytest.MonkeyPatch) -> None:
    other = _FakeDevice(
        name="Portable Computing Language CPU",
        max_compute_units=16,
        extensions="cl_khr_fp64",
        forbid_get_info=True,
    )
    igpu = _FakeDevice(
        name="gfx1036",
        max_compute_units=1,
        extensions="cl_amd_device_attribute_query",
        board="AMD Radeon(TM) Graphics",
    )
    dgpu = _FakeDevice(
        name="gfx1030",
        max_compute_units=40,
        extensions="cl_amd_device_attribute_query cl_khr_fp64",
        board=radeon.REQUIRED_BOARD,
    )
    platform = _FakePlatform([other, igpu, dgpu])
    monkeypatch.setattr(radeon, "cl", _fake_opencl([platform]))
    chosen_platform, chosen_device = radeon.select_device()
    assert chosen_platform is platform
    assert chosen_device is dgpu


def test_select_device_rejects_missing_ambiguous_integrated_and_missing_platform(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    other = _FakeDevice(
        name="CPU",
        max_compute_units=8,
        extensions="cl_khr_fp64",
        forbid_get_info=True,
    )
    monkeypatch.setattr(radeon, "cl", _fake_opencl([_FakePlatform([other])]))
    with pytest.raises(SystemExit, match="found 0"):
        radeon.select_device()

    dgpu_a = _FakeDevice(
        name="gfx1030",
        max_compute_units=40,
        extensions="cl_amd_device_attribute_query",
        board=radeon.REQUIRED_BOARD,
    )
    dgpu_b = _FakeDevice(
        name="gfx1030",
        max_compute_units=40,
        extensions="cl_amd_device_attribute_query",
        board=radeon.REQUIRED_BOARD,
    )
    monkeypatch.setattr(radeon, "cl", _fake_opencl([_FakePlatform([dgpu_a, dgpu_b])]))
    with pytest.raises(SystemExit, match="found 2"):
        radeon.select_device()

    spoofed_igpu = _FakeDevice(
        name=radeon.REFUSED_NAME,
        max_compute_units=1,
        extensions="cl_amd_device_attribute_query",
        board=radeon.REQUIRED_BOARD,
    )
    monkeypatch.setattr(radeon, "cl", _fake_opencl([_FakePlatform([spoofed_igpu])]))
    with pytest.raises(SystemExit, match="integrated GPU"):
        radeon.select_device()

    monkeypatch.setattr(
        radeon,
        "cl",
        _fake_opencl(platform_error=_FakeLogicError("clGetPlatformIDs failed: PLATFORM_NOT_FOUND_KHR")),
    )
    with pytest.raises(SystemExit, match="found 0"):
        radeon.select_device()


def test_measure_grows_batch_and_computes_rates(monkeypatch: pytest.MonkeyPatch) -> None:
    seen_repeats: list[int] = []

    def fake_time_batch(_step: Any, repeats: int) -> tuple[float, float]:
        seen_repeats.append(repeats)
        span = repeats * 0.005
        return span, span + 0.01

    monkeypatch.setattr(radeon, "time_batch", fake_time_batch)
    step = _FakeStep(n=16)
    rates = radeon.measure(cast(radeon.AngularSpectrumStep, step))

    assert step.enqueues == radeon.WARMUP_STEPS
    assert step.queue.finishes == 1
    assert seen_repeats == [20, 40, 80, 160]
    assert rates["warmup_steps"] == radeon.WARMUP_STEPS
    assert rates["timed_steps"] == 160
    assert math.isclose(float(rates["device_span_seconds"]), 0.8)
    assert math.isclose(float(rates["wall_seconds"]), 0.81)
    assert math.isclose(float(rates["fields_per_second"]), 160 / 0.8)
    assert rates["cells_per_field"] == 256
    assert math.isclose(float(rates["cells_per_second"]), (160 / 0.8) * 256)


def test_measure_caps_repeats_and_rejects_short_span(monkeypatch: pytest.MonkeyPatch) -> None:
    seen_repeats: list[int] = []

    def reach_cap(_step: Any, repeats: int) -> tuple[float, float]:
        seen_repeats.append(repeats)
        span = 0.6 if repeats == radeon.MAX_TIMED_STEPS else 0.1
        return span, span + 0.01

    monkeypatch.setattr(radeon, "time_batch", reach_cap)
    step = _FakeStep(n=8)
    rates = radeon.measure(cast(radeon.AngularSpectrumStep, step))
    assert seen_repeats == [20, 40, 80, 160, 320, 640, 1280, 2560, radeon.MAX_TIMED_STEPS]
    assert rates["timed_steps"] == radeon.MAX_TIMED_STEPS
    assert math.isclose(float(rates["fields_per_second"]), radeon.MAX_TIMED_STEPS / 0.6)
    assert math.isclose(float(rates["cells_per_second"]), (radeon.MAX_TIMED_STEPS / 0.6) * 64)

    short_repeats: list[int] = []

    def always_short(_step: Any, repeats: int) -> tuple[float, float]:
        short_repeats.append(repeats)
        return 0.1, 0.12

    monkeypatch.setattr(radeon, "time_batch", always_short)
    with pytest.raises(SystemExit, match="shorter than the minimum device span"):
        radeon.measure(cast(radeon.AngularSpectrumStep, _FakeStep(n=8)))
    assert short_repeats[-1] == radeon.MAX_TIMED_STEPS
