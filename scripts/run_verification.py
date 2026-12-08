# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""Run every verification case of the config and write results/verification.json."""

import argparse
import json
import platform
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import jax

from optics import enable_x64, verify


def main() -> None:
    enable_x64()
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/full.json")
    ap.add_argument("--results", default="results")
    args = ap.parse_args()
    cfg: dict[str, Any] = json.loads(Path(args.config).read_text(encoding="utf-8"))["verification"]
    lam = float(cfg["wavelength"])
    cases: dict[str, Callable[[], dict[str, Any]]] = {
        "gaussian": lambda: verify.gaussian_free_space(cfg["gaussian"], lam),
        "refinement": lambda: verify.grid_refinement(cfg["refinement"], lam),
        "window": lambda: verify.window_size(cfg["window"], lam),
        "nonparaxial": lambda: verify.nonparaxial(cfg["nonparaxial"]),
        "energy": lambda: verify.energy_conservation(cfg["energy"], lam),
        "band_edge": lambda: verify.band_edge(cfg["band_edge"], lam),
        "precision": lambda: verify.precision(cfg["precision"], lam),
        "grin": lambda: verify.grin(cfg["grin"], lam),
        "gradient_check": lambda: verify.gradient_check(cfg["gradient_check"]),
    }
    out: dict[str, Any] = {
        "config": args.config,
        "wavelength": lam,
        "jax": jax.__version__,
        "machine": platform.machine(),
    }
    for name, fn in cases.items():
        t0 = time.perf_counter()
        out[name] = fn()
        print(f"{name}: {time.perf_counter() - t0:.1f} s", flush=True)
    path = Path(args.results) / "verification.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
