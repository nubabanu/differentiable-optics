# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut
# mypy: ignore-errors

"""Time one angular-spectrum step on the AMD Radeon RX 6950 XT with OpenCL.

The OpenCL device is chosen by its AMD board name. The integrated GPU is refused.
The kernel is checked against optics.propagate before any result file is written.
This is not a CUDA run and this machine has no NVIDIA GPU.
"""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Any

os.environ["JAX_PLATFORMS"] = "cpu"

import jax
import jax.numpy as jnp
import numpy as np

try:
    import pyopencl as cl
except ImportError:
    cl = None

from optics import enable_x64
from optics.beams import gaussian, rayleigh_range
from optics.grid import Grid
from optics.propagate import propagate, transfer_function

ROOT = Path(__file__).resolve().parents[1]
REQUIRED_BOARD = "AMD Radeon RX 6950 XT"
REFUSED_NAME = "gfx1036"
CHECK_N = 32
REL_L2_LIMIT = 1e-3
WARMUP_STEPS = 10
MIN_SPAN_SECONDS = 0.5
MAX_TIMED_STEPS = 4000
RANDOM_SEED = 0

# Radix-2 FFT, decimation in time. One work-group owns one row and keeps it in
# local memory. A square transpose turns the same kernel into the column pass.
# Max work-group size on this device is 256, which is the published grid.
KERNEL = r"""
#define PI 3.14159265358979323846f

float2 cmul(float2 a, float2 b) {
    return (float2)(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

int bit_reverse(int x, int bits) {
    int y = 0;
    for (int i = 0; i < bits; ++i) {
        y = (y << 1) | (x & 1);
        x >>= 1;
    }
    return y;
}

__kernel void fft_rows(__global const float2 *in, __global float2 *out, int n, int sign) {
    int tid = get_local_id(0);
    int row = get_group_id(0);
    __local float2 buf[256];
    int bits = 0;
    int nn = n;
    while (nn > 1) {
        nn >>= 1;
        bits += 1;
    }
    buf[bit_reverse(tid, bits)] = in[row * n + tid];
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int len = 2; len <= n; len <<= 1) {
        int span = len >> 1;
        if (tid < (n >> 1)) {
            int group = tid / span;
            int j = tid - group * span;
            int i0 = group * len + j;
            int i1 = i0 + span;
            float ang = (float)sign * 2.0f * PI * (float)j / (float)len;
            float2 w = (float2)(cos(ang), sin(ang));
            float2 u = buf[i0];
            float2 v = cmul(buf[i1], w);
            buf[i0] = u + v;
            buf[i1] = u - v;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    out[row * n + tid] = buf[tid];
}

__kernel void transpose(__global const float2 *in, __global float2 *out, int n) {
    int col = get_global_id(0);
    int row = get_global_id(1);
    if (col >= n || row >= n) {
        return;
    }
    out[col * n + row] = in[row * n + col];
}

__kernel void mul(__global float2 *u, __global const float2 *h, int n2) {
    int i = get_global_id(0);
    if (i < n2) {
        u[i] = cmul(u[i], h[i]);
    }
}

__kernel void scale(__global float2 *u, float s, int n2) {
    int i = get_global_id(0);
    if (i < n2) {
        u[i] *= s;
    }
}
"""


def _require_opencl() -> Any:
    if cl is None:
        raise RuntimeError("pyopencl is required to run the Radeon OpenCL throughput script")
    return cl


def board_name(device: Any) -> str:
    opencl = _require_opencl()
    try:
        extensions = str(device.extensions).split()
    except opencl.LogicError:
        return ""
    if "cl_amd_device_attribute_query" not in extensions:
        return ""
    try:
        return str(device.get_info(opencl.device_info.BOARD_NAME_AMD)).strip()
    except opencl.LogicError:
        return ""


def _opencl_devices(opencl: Any) -> list[tuple[Any, Any]]:
    try:
        platforms = opencl.get_platforms()
    except opencl.LogicError as exc:
        if "PLATFORM_NOT_FOUND_KHR" in str(exc):
            return []
        raise
    devices_out: list[tuple[Any, Any]] = []
    for platform in platforms:
        try:
            devices = platform.get_devices()
        except opencl.LogicError as exc:
            if "DEVICE_NOT_FOUND" in str(exc):
                continue
            raise
        for device in devices:
            devices_out.append((platform, device))
    return devices_out


def select_device() -> tuple[Any, Any]:
    """The RX 6950 XT, by board name. Never the 1 CU integrated GPU."""
    opencl = _require_opencl()
    found: list[tuple[Any, Any]] = []
    for platform, device in _opencl_devices(opencl):
        board = board_name(device)
        units = int(device.max_compute_units)
        print(
            f"seen board={board!r} name={device.name!r} compute_units={units}",
            flush=True,
        )
        if board != REQUIRED_BOARD:
            continue
        if device.name == REFUSED_NAME or units < 2:
            raise SystemExit("refusing the integrated GPU; no throughput was written")
        found.append((platform, device))
    if len(found) != 1:
        raise SystemExit(f"expected one device named {REQUIRED_BOARD!r}, found {len(found)}; no throughput was written")
    return found[0]


def require_grid_n(n: int, max_group: int) -> None:
    power_of_two = n >= 2 and n & (n - 1) == 0
    if not power_of_two or n > 256 or n > max_group:
        raise SystemExit(f"grid n={n} is outside the OpenCL kernel's supported sizes; nothing was written")


def rel_l2(got: np.ndarray, reference: np.ndarray) -> float:
    ref = np.asarray(reference, dtype=np.complex128)
    denom = float(np.linalg.norm(ref))
    if not math.isfinite(denom) or denom == 0.0:
        raise SystemExit("reference field is zero or not finite; no throughput was written")
    err = float(np.linalg.norm(np.asarray(got, dtype=np.complex128) - ref) / denom)
    if not math.isfinite(err):
        raise SystemExit("relative L2 is not finite; no throughput was written")
    return err


def gaussian_field(grid: Grid, w0: float) -> np.ndarray:
    return np.ascontiguousarray(gaussian(grid, w0), dtype=np.complex64)


def random_field(n: int) -> np.ndarray:
    rng = np.random.default_rng(RANDOM_SEED)
    parts = rng.standard_normal((n, n, 2)).astype(np.float32)
    return np.ascontiguousarray(parts[..., 0] + 1j * parts[..., 1], dtype=np.complex64)


def library_step(grid: Grid, field: np.ndarray, z: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Transfer function and both CPU references for one angular-spectrum step."""
    field64 = np.ascontiguousarray(field, dtype=np.complex64)
    transfer = np.ascontiguousarray(
        np.asarray(transfer_function(grid, z, "asm", np.complex64)),
        dtype=np.complex64,
    )
    jax_out = np.ascontiguousarray(
        np.asarray(propagate(jnp.asarray(field64), grid, z, "asm")),
        dtype=np.complex64,
    )
    numpy_out = np.ascontiguousarray(np.fft.ifft2(np.fft.fft2(field64) * transfer), dtype=np.complex64)
    return transfer, jax_out, numpy_out


class AngularSpectrumStep:
    """One free-space angular-spectrum step: fft2, multiply by H, ifft2."""

    def __init__(self, context: Any, queue: Any, program: Any, field: np.ndarray, transfer: np.ndarray) -> None:
        opencl = _require_opencl()
        if field.shape != transfer.shape or field.ndim != 2 or field.shape[0] != field.shape[1]:
            raise SystemExit("field and transfer function shapes differ; nothing was written")
        self.n = int(field.shape[0])
        self.queue = queue
        nbytes = self.n * self.n * np.dtype(np.complex64).itemsize
        self.field = opencl.Buffer(context, opencl.mem_flags.READ_WRITE, nbytes)
        self.tmp = opencl.Buffer(context, opencl.mem_flags.READ_WRITE, nbytes)
        host_h = np.ascontiguousarray(transfer, dtype=np.complex64)
        self.transfer = opencl.Buffer(
            context, opencl.mem_flags.READ_ONLY | opencl.mem_flags.COPY_HOST_PTR, hostbuf=host_h
        )
        # Keep one kernel object. Fetching program.fft_rows inside the loop builds a new one every call.
        self.k_fft = opencl.Kernel(program, "fft_rows")
        self.k_transpose = opencl.Kernel(program, "transpose")
        self.k_mul = opencl.Kernel(program, "mul")
        self.k_scale = opencl.Kernel(program, "scale")
        self.upload(field)

    def upload(self, field: np.ndarray) -> None:
        opencl = _require_opencl()
        host = np.ascontiguousarray(field, dtype=np.complex64)
        opencl.enqueue_copy(self.queue, self.field, host)
        self.queue.finish()

    def download(self) -> np.ndarray:
        opencl = _require_opencl()
        out = np.empty((self.n, self.n), dtype=np.complex64)
        opencl.enqueue_copy(self.queue, out, self.field)
        self.queue.finish()
        return out

    def enqueue_fft(self, sign: int) -> list[Any]:
        n = self.n
        events = [
            self.k_fft(self.queue, (n * n,), (n,), self.field, self.tmp, np.int32(n), np.int32(sign)),
            self.k_transpose(self.queue, (n, n), None, self.tmp, self.field, np.int32(n)),
            self.k_fft(self.queue, (n * n,), (n,), self.field, self.tmp, np.int32(n), np.int32(sign)),
            self.k_transpose(self.queue, (n, n), None, self.tmp, self.field, np.int32(n)),
        ]
        return events

    def enqueue(self) -> list[Any]:
        n = self.n
        events = self.enqueue_fft(-1)
        events.append(self.k_mul(self.queue, (n * n,), None, self.field, self.transfer, np.int32(n * n)))
        events.extend(self.enqueue_fft(1))
        events.append(
            self.k_scale(
                self.queue,
                (n * n,),
                None,
                self.field,
                np.float32(1.0 / (n * n)),
                np.int32(n * n),
            )
        )
        return events

    def once(self) -> np.ndarray:
        self.enqueue()
        self.queue.finish()
        return self.download()


def build_program(context: Any, device: Any) -> Any:
    opencl = _require_opencl()
    program = opencl.Program(context, KERNEL)
    try:
        program.build(devices=[device])
    except opencl.RuntimeError as exc:
        print(exc, flush=True)
        raise SystemExit("OpenCL kernel failed to build; no throughput was written") from exc
    return program


def check_step(
    context: Any,
    queue: Any,
    program: Any,
    grid: Grid,
    field: np.ndarray,
    z: float,
    label: str,
) -> dict[str, float]:
    transfer, jax_out, numpy_out = library_step(grid, field, z)
    step = AngularSpectrumStep(context, queue, program, field, transfer)
    got = step.once()
    vs_jax = rel_l2(got, jax_out)
    vs_numpy = rel_l2(got, numpy_out)
    print(f"{label} rel_l2_vs_jax={vs_jax!r} rel_l2_vs_numpy={vs_numpy!r}", flush=True)
    if vs_jax > REL_L2_LIMIT or vs_numpy > REL_L2_LIMIT:
        raise SystemExit(f"{label} does not match the CPU reference; no throughput was written")
    return {"rel_l2_vs_jax": vs_jax, "rel_l2_vs_numpy": vs_numpy}


def time_batch(step: AngularSpectrumStep, repeats: int) -> tuple[float, float]:
    events: list[Any] = []
    wall0 = time.perf_counter()
    for _ in range(repeats):
        events.extend(step.enqueue())
    step.queue.finish()
    wall = time.perf_counter() - wall0
    start = int(events[0].profile.start)
    end = int(events[-1].profile.end)
    if end <= start:
        raise SystemExit("OpenCL profiling span is empty; no throughput was written")
    span = (end - start) * 1e-9
    if not math.isfinite(span) or span <= 0.0 or not math.isfinite(wall) or wall <= 0.0:
        raise SystemExit("timing was not finite; no throughput was written")
    if span > wall * 1.5 or span < wall / 500.0:
        raise SystemExit(f"device span {span} s disagrees with wall clock {wall} s; no throughput was written")
    return span, wall


def measure(step: AngularSpectrumStep) -> dict[str, float | int]:
    for _ in range(WARMUP_STEPS):
        step.enqueue()
    step.queue.finish()
    repeats = 20
    span, wall = time_batch(step, repeats)
    while span < MIN_SPAN_SECONDS and repeats < MAX_TIMED_STEPS:
        repeats = min(MAX_TIMED_STEPS, repeats * 2)
        span, wall = time_batch(step, repeats)
    if span < MIN_SPAN_SECONDS:
        raise SystemExit("timed batch was shorter than the minimum device span; no throughput was written")
    fields_per_second = repeats / span
    cells = step.n * step.n
    if not math.isfinite(fields_per_second) or fields_per_second <= 0.0:
        raise SystemExit("fields per second is not usable; no throughput was written")
    return {
        "warmup_steps": WARMUP_STEPS,
        "timed_steps": repeats,
        "device_span_seconds": span,
        "wall_seconds": wall,
        "fields_per_second": fields_per_second,
        "cells_per_field": cells,
        "cells_per_second": fields_per_second * cells,
    }


def main() -> None:
    enable_x64()
    opencl = _require_opencl()
    if jax.default_backend() != "cpu":
        raise SystemExit(f"JAX reference must run on CPU, got {jax.default_backend()}")
    platform, device = select_device()
    max_group = int(device.max_work_group_size)
    cfg = json.loads((ROOT / "configs" / "full.json").read_text(encoding="utf-8"))["verification"]
    gaussian_cfg = cfg["gaussian"]
    wavelength = float(cfg["wavelength"])
    n = int(gaussian_cfg["n"])
    dx = float(gaussian_cfg["dx"])
    w0 = float(gaussian_cfg["w0"])
    require_grid_n(n, max_group)
    require_grid_n(CHECK_N, max_group)
    if 1 not in gaussian_cfg["zeta"] and 1.0 not in gaussian_cfg["zeta"]:
        raise SystemExit("published gaussian cases have no propagation at one Rayleigh range")
    z = float(rayleigh_range(w0, wavelength))
    context = opencl.Context(devices=[device])
    queue = opencl.CommandQueue(context, device=device, properties=opencl.command_queue_properties.PROFILING_ENABLE)
    program = build_program(context, device)

    check_grid = Grid(CHECK_N, dx, wavelength)
    check_gaussian = check_step(
        context,
        queue,
        program,
        check_grid,
        gaussian_field(check_grid, w0),
        z,
        "check-gaussian",
    )
    check_random = check_step(
        context,
        queue,
        program,
        check_grid,
        random_field(CHECK_N),
        z,
        "check-random",
    )
    timed_grid = Grid(n, dx, wavelength)
    timed_field = gaussian_field(timed_grid, w0)
    timed_check = check_step(context, queue, program, timed_grid, timed_field, z, "timed-grid")
    transfer, _, _ = library_step(timed_grid, timed_field, z)
    timed = AngularSpectrumStep(context, queue, program, timed_field, transfer)
    rates = measure(timed)

    board = board_name(device)
    if board != REQUIRED_BOARD or device.name == REFUSED_NAME:
        raise SystemExit("device changed during the run; no throughput was written")
    out = {
        "gpu_throughput_measured": True,
        "backend": "opencl",
        "cuda": False,
        "nvidia_gpu": False,
        "method": "angular-spectrum",
        "step": "one free-space angular-spectrum propagation: fft2, multiply by the transfer function, ifft2",
        "transfer_function": "optics.propagate.transfer_function method asm, complex64, uploaded once",
        "transfer_function_rebuilt_each_step": False,
        "dtype": "complex64",
        "input": "gaussian waist at z=0, propagated one Rayleigh range",
        "config": "configs/full.json verification.gaussian",
        "grid_n": n,
        "dx_m": dx,
        "wavelength_m": wavelength,
        "w0_m": w0,
        "z_m": z,
        "z_over_rayleigh": 1.0,
        "check_grid_n": CHECK_N,
        "rel_l2_limit": REL_L2_LIMIT,
        "rel_l2_vs_jax_check": check_gaussian["rel_l2_vs_jax"],
        "rel_l2_vs_numpy_check": check_gaussian["rel_l2_vs_numpy"],
        "rel_l2_vs_jax_random_check": check_random["rel_l2_vs_jax"],
        "rel_l2_vs_numpy_random_check": check_random["rel_l2_vs_numpy"],
        "rel_l2_vs_jax_timed_grid": timed_check["rel_l2_vs_jax"],
        "rel_l2_vs_numpy_timed_grid": timed_check["rel_l2_vs_numpy"],
        "platform_name": str(platform.name),
        "board_name": board,
        "device_name": str(device.name),
        "device_vendor": str(device.vendor),
        "driver_version": str(device.driver_version),
        "device_version": str(device.version),
        "compute_units": int(device.max_compute_units),
        "max_work_group_size": max_group,
        "integrated_gpu_used": False,
        "timing": (
            "fields_per_second is timed_steps / device_span_seconds. "
            "device_span_seconds is the OpenCL profiling span from the start of the first kernel "
            "in the queued batch to the end of the last. The field stays on the device. "
            "Host copies and kernel compilation are not included. "
            "cells_per_second is fields_per_second times grid_n squared."
        ),
        "hardware_note": (
            "Measured with OpenCL on the AMD Radeon RX 6950 XT. "
            "This is not a CUDA or NVIDIA figure. This machine has no NVIDIA GPU. "
            "The integrated GPU was not used."
        ),
        "pyopencl": opencl.VERSION_TEXT if hasattr(opencl, "VERSION_TEXT") else getattr(opencl, "__version__", ""),
        "jax": jax.__version__,
        "numpy": np.__version__,
        **rates,
    }
    path = ROOT / "results" / "radeon_opencl.json"
    path.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {path}", flush=True)
    print("fields_per_second", repr(out["fields_per_second"]), flush=True)
    print("cells_per_second", repr(out["cells_per_second"]), flush=True)
    print("board_name", out["board_name"], flush=True)
    print("device_name", out["device_name"], flush=True)
    print("grid_n", out["grid_n"], flush=True)


if __name__ == "__main__":
    main()
