# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""Phase-mask design, Gerchberg-Saxton against gradient descent, and write results/design.json.

Both methods start from the same random phases (one per seed). The Adam learning rate is chosen per target
on a separate tuning seed that is not among the reported seeds.
"""

import argparse
import json
import os
import platform
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from scipy.stats import binomtest

from optics import design, enable_x64
from optics.grid import crop, embed
from optics.propagate import transfer_function


def recheck(phi: jax.Array, cfg: dict[str, Any], target_name: str, prob: design.Problem) -> tuple[jax.Array, jax.Array]:
    """The final masks on a grid padded by cfg['recheck_pad'] instead of 2: does wrap-around change anything?"""
    big = design.make_problem(cfg, target_name, pad=cfg["recheck_pad"])
    mask_phase = crop(phi, prob.n_mask)
    phi_big = embed(mask_phase, big.grid.n)
    h = transfer_function(big.grid, big.z, "asm")
    i = design.intensity(phi_big, big, h)
    return design.metrics(i, jnp.asarray(big.target), jnp.asarray(big.signal))


def summarize(eta: jax.Array, err: jax.Array, checkpoints: Sequence[int]) -> dict[str, Any]:
    eta_np, err_np = np.asarray(eta), np.asarray(err)  # (iters + 1, seeds)
    return {
        "checkpoints": {
            str(k): {
                "eta_median": float(np.median(eta_np[k])),
                "err_median": float(np.median(err_np[k])),
            }
            for k in checkpoints
        },
        "final_eta": eta_np[-1].tolist(),
        "final_err": err_np[-1].tolist(),
        "start_eta_median": float(np.median(eta_np[0])),
        "start_err_median": float(np.median(err_np[0])),
    }


def timed(fn: Callable[..., Any], *args: Any) -> tuple[Any, float]:
    sync: Any = jax.block_until_ready
    t0 = time.perf_counter()
    out = sync(fn(*args))
    return out, time.perf_counter() - t0


def run_target(cfg: dict[str, Any], name: str) -> dict[str, Any]:
    iters = int(cfg["iterations"])
    prob = design.make_problem(cfg, name)
    n = prob.grid.n
    res: dict[str, Any] = {
        "grid_n": n,
        "z_over_zc": prob.z / prob.mask_grid.z_critical,
        "z_critical": prob.mask_grid.z_critical,
        "signal_pixels": int(prob.signal.sum()),
    }

    def adam_with(lr_val: float) -> Callable[[jax.Array], tuple[jax.Array, jax.Array, jax.Array]]:
        def _run(p: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
            return design.run_adam(p, prob, iters, lr_val)

        return jax.jit(_run)

    tune0 = design.random_phases([cfg["tuning_seed"]], n)
    sweep: list[dict[str, float]] = []
    for lr_cand in cfg["learning_rates"]:
        _, eta, err = adam_with(float(lr_cand))(tune0)
        sweep.append({"lr": float(lr_cand), "loss": float(err[-1, 0] ** 2 + 1 - eta[-1, 0])})
    lr = min(sweep, key=lambda r: r["loss"])["lr"]
    res["lr_sweep"] = sweep
    res["lr"] = lr

    phi0 = design.random_phases(cfg["seeds"], n)

    def _run_gs(p: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
        return design.run_gs(p, prob, iters)

    gs = jax.jit(_run_gs)
    adam = adam_with(lr)
    (phi_gs, eta_gs, err_gs), t_gs = timed(gs, phi0)
    (phi_ad, eta_ad, err_ad), t_ad = timed(adam, phi0)
    # Second call: compiled, so this is the run time alone.
    _, t_gs2 = timed(gs, phi0)
    _, t_ad2 = timed(adam, phi0)
    seeds = len(cfg["seeds"])
    res["gs"] = summarize(eta_gs, err_gs, cfg["checkpoints"])
    res["adam"] = summarize(eta_ad, err_ad, cfg["checkpoints"])
    res["gs"]["ms_per_iteration_per_start"] = 1e3 * t_gs2 / iters / seeds
    res["adam"]["ms_per_iteration_per_start"] = 1e3 * t_ad2 / iters / seeds
    res["gs"]["seconds_first_call"] = t_gs
    res["adam"]["seconds_first_call"] = t_ad

    fe_gs, fr_gs = np.asarray(eta_gs[-1]), np.asarray(err_gs[-1])
    fe_ad, fr_ad = np.asarray(eta_ad[-1]), np.asarray(err_ad[-1])
    paired = {}
    for metric, better in (("eta", fe_ad > fe_gs), ("err", fr_ad < fr_gs)):
        k = int(better.sum())
        paired[metric] = {"adam_better": k, "of": seeds, "sign_test_p": binomtest(k, seeds).pvalue}
    res["paired"] = paired

    for method, phi, fe, fr in (("gs", phi_gs, fe_gs, fr_gs), ("adam", phi_ad, fe_ad, fr_ad)):
        e4, r4 = recheck(phi, cfg, name, prob)
        res[method]["recheck_max_abs_eta_change"] = float(np.max(np.abs(np.asarray(e4) - fe)))
        res[method]["recheck_max_rel_err_change"] = float(np.max(np.abs(np.asarray(r4) / fr - 1)))
    gs_txt = f"GS {np.median(fe_gs):.4f}/{np.median(fr_gs):.4f}"
    ad_txt = f"Adam {np.median(fe_ad):.4f}/{np.median(fr_ad):.4f}"
    print(f"{name}: {gs_txt}, {ad_txt}, lr {lr}", flush=True)
    return res


def main() -> None:
    enable_x64()
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/full.json")
    ap.add_argument("--results", default="results")
    args = ap.parse_args()
    cfg = json.loads(Path(args.config).read_text())["design"]
    out = {
        "config": args.config,
        "jax": jax.__version__,
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "settings": {k: cfg[k] for k in ("wavelength", "n_mask", "dx", "w_in", "z", "iterations", "seeds")},
        "targets": {name: run_target(cfg, name) for name in cfg["targets"]},
    }
    path = Path(args.results) / "design.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
