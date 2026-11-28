"""The verification cases. Each function takes its part of the config and returns plain numbers (JSON).

The tests call the same functions, so a claim in the README and its test check the same computation.
"""

import time

import jax
import jax.numpy as jnp
import numpy as np

from optics import beams, design, reference
from optics.grid import Grid, crop, embed
from optics.propagate import energy, propagate, split_step


def rel_l2(a, b) -> float:
    a, b = np.asarray(a), np.asarray(b)
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def observed_orders(errors, floor: float = 1e-13):
    """log2 of successive error ratios; None where an error is at round-off level and the ratio means nothing."""
    e = np.asarray(errors, dtype=float)
    return [None] + [float(np.log2(e[i - 1] / e[i])) if e[i] > floor else None for i in range(1, len(e))]


def gaussian_free_space(c: dict, wavelength: float) -> dict:
    """Paraxial (Fresnel) propagation of a Gaussian against the exact Gaussian beam, float64 and float32."""
    g = Grid(c["n"], c["dx"], wavelength)
    w0 = c["w0"]
    zr = beams.rayleigh_range(w0, wavelength)
    u0 = beams.gaussian(g, w0)
    rows = []
    for zeta in c["zeta"]:
        z = zeta * zr
        exact = beams.gaussian(g, w0, z)
        row = {"zeta": zeta, "z": z}
        for name, dtype in (("f64", jnp.complex128), ("f32", jnp.complex64)):
            u = np.asarray(propagate(jnp.asarray(u0, dtype), g, z, "fresnel")).astype(complex)
            ax = beams.on_axis(u, g)
            w = beams.second_moment_radius(np.abs(u) ** 2, g)
            row[name] = {
                "field_rel_l2": rel_l2(u, exact),
                "radius": w,
                "radius_rel_err": abs(w / beams.beam_radius(w0, wavelength, z) - 1),
                "on_axis_amp_rel_err": abs(abs(ax) * np.sqrt(1 + zeta**2) - 1),
                "gouy": float(-np.angle(ax)),
                "gouy_abs_err": abs(-np.angle(ax) - np.arctan(zeta)),
            }
        row["radius_exact"] = float(beams.beam_radius(w0, wavelength, z))
        row["gouy_exact"] = float(np.arctan(zeta))
        rows.append(row)
    # The exact (angular spectrum) propagator against the same paraxial formula: the paraxial error itself.
    theta = wavelength / (np.pi * w0)
    u = np.asarray(propagate(jnp.asarray(u0), g, zr, "asm"))
    return {
        "n": g.n,
        "dx": g.dx,
        "w0": w0,
        "zr": zr,
        "width": g.width,
        "theta": theta,
        "rows": rows,
        "asm_vs_paraxial_formula_at_zr": {
            "on_axis_rel_dev": abs(beams.on_axis(u, g) * (1 + 1j) - 1),
            "predicted": reference.paraxial_deviation_leading_order(1.0, theta),
        },
    }


def grid_refinement(c: dict, wavelength: float) -> dict:
    """Fixed window, finer and finer samples: error against the exact beam (Fresnel, float64)."""
    w0, width = c["w0"], c["width"]
    z = c["zeta"] * beams.rayleigh_range(w0, wavelength)
    rows = []
    for n in c["n"]:
        g = Grid(n, width / n, wavelength)
        u = np.asarray(propagate(jnp.asarray(beams.gaussian(g, w0)), g, z, "fresnel"))
        rows.append(
            {
                "n": n,
                "dx": g.dx,
                "w0_over_dx": w0 / g.dx,
                "rel_l2": rel_l2(u, beams.gaussian(g, w0, z)),
                "spectrum_at_nyquist": float(np.exp(-((np.pi * w0 / (2 * g.dx)) ** 2))),
            }
        )
    orders = observed_orders([r["rel_l2"] for r in rows])
    for r, o in zip(rows, orders, strict=True):
        r["observed_order"] = o
    return {"w0": w0, "width": width, "zeta": c["zeta"], "rows": rows}


def window_size(c: dict, wavelength: float) -> dict:
    """Fixed samples, smaller and smaller windows: the error is the periodic copies of the beam."""
    w0, dx = c["w0"], c["dx"]
    z = c["zeta"] * beams.rayleigh_range(w0, wavelength)
    wz = float(beams.beam_radius(w0, wavelength, z))
    rows = []
    for n in c["n"]:
        g = Grid(n, dx, wavelength)
        u = np.asarray(propagate(jnp.asarray(beams.gaussian(g, w0)), g, z, "fresnel"))
        exact = beams.gaussian(g, w0, z)
        up = np.asarray(propagate(jnp.asarray(beams.periodic_gaussian(g, w0)), g, z, "fresnel"))
        rows.append(
            {
                "n": n,
                "width": g.width,
                "half_width_over_wz": g.width / 2 / wz,
                "max_err_isolated": float(np.max(np.abs(u - exact)) / np.max(np.abs(exact))),
                "edge_amplitude": float(np.exp(-((g.width / 2 / wz) ** 2))),
                "max_err_periodic": float(
                    np.max(np.abs(up - beams.periodic_gaussian(g, w0, z))) / np.max(np.abs(exact))
                ),
            }
        )
    return {"w0": w0, "dx": dx, "zeta": c["zeta"], "wz": wz, "rows": rows}


def nonparaxial(c: dict) -> dict:
    """Exact angular spectrum on the grid against the quadrature reference, on the axis (dimensionless)."""
    rows = []
    for theta in c["theta"]:
        wavelength = 1.0
        w0 = wavelength / (np.pi * theta)
        g = Grid(c["n"], c["dx_over_w0"] * w0, wavelength)
        zr = beams.rayleigh_range(w0, wavelength)
        u0 = jnp.asarray(beams.gaussian(g, w0))
        for zeta in c["zeta"]:
            ref = reference.on_axis_exact(zeta, theta)
            ax = complex(beams.on_axis(np.asarray(propagate(u0, g, zeta * zr, "asm")), g))
            par = reference.on_axis_paraxial(zeta)
            ref2 = reference.on_axis_exact_substituted(zeta, theta)
            rows.append(
                {
                    "theta": theta,
                    "zeta": zeta,
                    "w0_over_lambda": w0 / wavelength,
                    "width_over_w0": g.width / w0,
                    "quadratures_rel_diff": abs(ref2 - ref) / abs(ref),
                    "asm_vs_quadrature": abs(ax - ref) / abs(ref),
                    "paraxial_deviation": abs(ref / par - 1),
                    "predicted_deviation": reference.paraxial_deviation_leading_order(zeta, theta),
                }
            )
    slope = {}
    for zeta in c["zeta"]:
        sel = [r for r in rows if r["zeta"] == zeta]
        t = np.log([r["theta"] for r in sel])
        d = np.log([r["paraxial_deviation"] for r in sel])
        slope[str(zeta)] = float(np.polyfit(t, d, 1)[0])
    # The widest beam angle again, on larger windows and on finer samples.
    theta = max(c["theta"])
    w0 = 1.0 / (np.pi * theta)
    zr = beams.rayleigh_range(w0, 1.0)
    ref = reference.on_axis_exact(1.0, theta)
    windows = []
    for n, dxw in [(m, c["dx_over_w0"]) for m in c["window_n"]] + [(2 * c["n"], c["dx_over_w0"] / 2)]:
        g = Grid(n, dxw * w0, 1.0)
        ax = complex(beams.on_axis(np.asarray(propagate(jnp.asarray(beams.gaussian(g, w0)), g, zr, "asm")), g))
        windows.append(
            {"n": n, "dx_over_w0": dxw, "width_over_w0": g.width / w0, "asm_vs_quadrature": abs(ax - ref) / abs(ref)}
        )
    return {
        "n": c["n"],
        "dx_over_w0": c["dx_over_w0"],
        "rows": rows,
        "deviation_slope": slope,
        "widest_angle": {"theta": theta, "zeta": 1.0, "rows": windows},
    }


def energy_conservation(c: dict, wavelength: float) -> dict:
    """Energy before and after: unitary where every frequency propagates; exact evanescent loss otherwise."""
    out = {"propagating": []}
    g = Grid(c["n"], c["dx"], wavelength)
    rng = np.random.default_rng(c["seed"])
    u0 = beams.gaussian(g, c["w0"]) * np.exp(1j * rng.uniform(0, 2 * np.pi, (g.n, g.n)))
    out["all_propagating"] = bool(np.sqrt(2) / (2 * g.dx) < 1 / g.wavelength_medium)
    for method in ("asm", "fresnel"):
        for name, dtype in (("f64", jnp.complex128), ("f32", jnp.complex64)):
            u = jnp.asarray(u0, dtype)
            e0 = float(energy(u))
            e1 = float(energy(propagate(u, g, c["z"], method)))
            out["propagating"].append({"method": method, "dtype": name, "rel_change": abs(e1 / e0 - 1)})

    ev = c["evanescent"]
    lam = wavelength
    g = Grid(ev["n"], ev["dx_over_lambda"] * lam, lam)
    w0 = ev["w0_over_lambda"] * lam
    u0 = jnp.asarray(beams.gaussian(g, w0))
    spec = np.abs(np.fft.fft2(np.asarray(u0))) ** 2 / g.n**2
    s = lam**2 * g.f2()
    rows = []
    for zl in ev["z_over_lambda"]:
        z = zl * lam
        e0 = float(energy(u0))
        e1 = float(energy(propagate(u0, g, z, "asm")))
        decay = np.where(s > 1, np.exp(-2 * g.k * z * np.sqrt(np.maximum(s - 1, 0))), 1.0)
        predicted = float(np.sum(spec * (1 - decay)))
        rows.append(
            {
                "z_over_lambda": zl,
                "loss_share": (e0 - e1) / e0,
                "predicted_share": predicted / e0,
                "rel_diff": abs((e0 - e1) - predicted) / predicted,
            }
        )
    out["evanescent"] = {
        "dx_over_lambda": ev["dx_over_lambda"],
        "w0_over_lambda": ev["w0_over_lambda"],
        "evanescent_share_of_spectrum": float(spec[s > 1].sum() / spec.sum()),
        "rows": rows,
    }
    return out


def band_edge(c: dict, wavelength: float) -> dict:
    """A field that fills the whole band (random phase per pixel) on the periodic grid, against the same
    field on a grid padded by c['pad'], cropped back. The plain Gaussian is run alongside for contrast."""
    g = Grid(c["n"], c["dx"], wavelength)
    big = g.padded(c["pad"])
    rng = np.random.default_rng(c["seed"])
    amp = np.abs(beams.gaussian(g, c["w"]))
    fields = {
        "random_phase": amp * np.exp(1j * rng.uniform(0, 2 * np.pi, (g.n, g.n))),
        "plain_gaussian": amp.astype(complex),
    }
    rows = []
    for ratio in c["z_over_zc"]:
        z = ratio * g.z_critical
        row = {"z_over_zc": ratio, "z": z}
        for name, u0 in fields.items():
            small = np.asarray(propagate(jnp.asarray(u0), g, z, "asm"))
            ref_full = np.asarray(propagate(embed(jnp.asarray(u0), big.n), big, z, "asm"))
            ref = np.asarray(crop(jnp.asarray(ref_full), g.n))
            left = 1 - np.sum(np.abs(ref) ** 2) / np.sum(np.abs(ref_full) ** 2)
            row[name] = {"rel_l2": rel_l2(small, ref), "power_left_window": float(left)}
        rows.append(row)
    return {"n": g.n, "dx": g.dx, "w": c["w"], "z_critical": g.z_critical, "pad": c["pad"], "rows": rows}


def precision(c: dict, wavelength: float) -> dict:
    """float32 with the usual transfer function exp(i k z sqrt(1 - s)) against the cancellation-free one.

    Error = relative L2 difference of the intensity from the float64 result (cancellation-free form).
    """
    g = Grid(c["n"], c["dx"], wavelength)
    u0 = beams.gaussian(g, c["w0"])
    rows = []
    for z in c["z"]:
        ref = np.abs(np.asarray(propagate(jnp.asarray(u0, jnp.complex128), g, z, "asm"))) ** 2
        row = {"z": z, "kz": 2 * np.pi * z / wavelength}
        for method in ("asm-naive", "asm"):
            for name, dtype in (("f64", jnp.complex128), ("f32", jnp.complex64)):
                i = np.abs(np.asarray(propagate(jnp.asarray(u0, dtype), g, z, method)).astype(complex)) ** 2
                row[f"{method}-{name}"] = rel_l2(i, ref)
        rows.append(row)
    return {"n": g.n, "dx": g.dx, "w0": c["w0"], "rows": rows}


def grin(c: dict, wavelength: float) -> dict:
    """Split-step through a parabolic-index medium against the exact Gaussian (ABCD) solution."""
    n0, wm, w0 = c["n0"], c["w_mode"], c["w0"]
    g = Grid(c["n"], c["dx"], wavelength, n0)
    gr = 2 / (g.k * wm**2)  # n = n0 (1 - gr^2 r^2 / 2) holds the mode of radius wm
    delta_n = -n0 * gr**2 * g.r2() / 2
    z = c["z_over_quarter_period"] * np.pi / (2 * gr)
    u0 = jnp.asarray(beams.gaussian(g, w0))
    exact = beams.gaussian(g, w0, abcd=beams.grin_abcd(gr, z))
    rows = []
    for steps in c["steps"]:
        u = np.asarray(split_step(u0, g, z, steps, delta_n))
        rows.append(
            {
                "steps": steps,
                "dz": z / steps,
                "rel_l2": rel_l2(u, exact),
                "energy_rel_change": abs(float(energy(jnp.asarray(u)) / energy(u0)) - 1),
            }
        )
    orders = observed_orders([r["rel_l2"] for r in rows])
    for r, o in zip(rows, orders, strict=True):
        r["observed_order"] = o
    w_exact = float(np.sqrt(w0**2 * np.cos(gr * z) ** 2 + (wm**4 / w0**2) * np.sin(gr * z) ** 2))
    w_num = beams.second_moment_radius(np.abs(u) ** 2, g)
    um = jnp.asarray(beams.gaussian(g, wm))
    mode_change = rel_l2(np.abs(np.asarray(split_step(um, g, z, c["steps"][-1], delta_n))), np.abs(np.asarray(um)))
    return {
        "n0": n0,
        "g": gr,
        "w_mode": wm,
        "w0": w0,
        "z": z,
        "rows": rows,
        "radius_exact": w_exact,
        "radius_split_step": w_num,
        "matched_mode_amplitude_change": mode_change,
    }


def gradient_check(c: dict) -> dict:
    """jax.grad against a hand-written adjoint and against central finite differences."""
    prob = design.make_problem(c, "check")
    h = design.transfer_function(prob.grid, prob.z, "asm")
    rng = np.random.default_rng(c["seed"])
    phi = jnp.asarray(rng.uniform(0, 2 * np.pi, (prob.grid.n, prob.grid.n)))
    g_ad = np.asarray(jax.grad(design.squared_loss)(phi, prob, h))
    g_adj = np.asarray(design.adjoint_gradient(phi, prob, h))
    out = {"grad_vs_adjoint_max_rel": float(np.max(np.abs(g_ad - g_adj)) / np.max(np.abs(g_adj)))}
    fd = []
    gl = np.asarray(jax.grad(design.design_loss)(phi, prob, h))
    for k in range(c["directions"]):
        d = rng.standard_normal(phi.shape)
        d /= np.linalg.norm(d)
        for name, f, grad in (("squared", design.squared_loss, g_ad), ("design", design.design_loss, gl)):
            eps = c["fd_step"]
            num = (float(f(phi + eps * d, prob, h)) - float(f(phi - eps * d, prob, h))) / (2 * eps)
            ana = float(np.sum(grad * d))
            fd.append({"direction": k, "loss": name, "rel_diff": abs(num - ana) / abs(ana)})
    out["finite_difference"] = fd
    out["fd_max_rel"] = max(r["rel_diff"] for r in fd)
    return out


def timing(fn, *args, repeat: int = 5) -> float:
    jax.block_until_ready(fn(*args))
    t0 = time.perf_counter()
    for _ in range(repeat):
        jax.block_until_ready(fn(*args))
    return (time.perf_counter() - t0) / repeat
