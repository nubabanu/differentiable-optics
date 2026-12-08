# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""Write the results section of README.md from results/*.json and configs/full.json.

Everything between the two results markers is generated, and so is the short answer between the two answer
markers at the top. With --check, exit 1 if the README differs from what the
result files give. scripts/recount.py checks that the hand-written rest of the README holds no numbers.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

BEGIN, END = "<!-- results:begin -->", "<!-- results:end -->"
ANSWER_BEGIN, ANSWER_END = "<!-- answer:begin -->", "<!-- answer:end -->"
CI = "https://github.com/zuhalsicim/differentiable-optics/actions/workflows/ci.yml"


def f(x: float, digits: int = 3) -> str:
    """3 significant digits; scientific below 1e-3 and from 1e5 up."""
    x = float(x)
    if x == 0:
        return "0"
    if abs(x) < 1e-3 or abs(x) >= 1e5:
        m, e = f"{x:.{digits - 1}e}".split("e")
        return f"{m}e{int(e)}"
    if abs(x) >= 10 ** (digits - 1):
        return f"{x:.0f}"
    return f"{x:.{digits}g}"


def pct(x: float, digits: int = 3) -> str:
    return f"{100 * x:#.{digits}g}".rstrip(".") + " %"


def um(x: float) -> str:
    return f"{x * 1e6:.4g} µm"


def mm(x: float) -> str:
    return f"{x * 1e3:.4g} mm"


def answer(v: dict[str, Any], d: dict[str, Any]) -> str:
    """The short answer at the top of the README, from the same files as the results section."""
    f64 = [r["f64"] for r in v["gaussian"]["rows"]]
    th = d["targets"]["top-hat"]
    n_s = th["paired"]["eta"]["of"]

    def med(x: Any) -> float:
        return float(np.median(x))

    return (
        "Can I write a wave-optics simulator in JAX that is right to round-off, and is its gradient worth having?\n"
        "Yes to both, while the sampling conditions hold. Against the exact Gaussian beam the propagator is off by\n"
        f"at most {f(max(r['field_rel_l2'] for r in f64))} in float64 (relative L2 error), and where the sampling "
        "conditions fail, the error\nis the size the theory predicts. Designing a top-hat phase mask with jax.grad "
        f"brings the RMS error inside the\ntarget to {f(med(th['adam']['final_err']))}, against "
        f"{f(med(th['gs']['final_err']))} for Gerchberg-Saxton (medians over {n_s} starts, lower in "
        f"{th['paired']['err']['adam_better']} of {n_s}).\nGerchberg-Saxton still puts slightly more light into the "
        f"target, {pct(med(th['gs']['final_eta']))} against {pct(med(th['adam']['final_eta']))}, and gets\nthere "
        "sooner. Every number in this file is written from [`results/`](results/) by `scripts/make_tables.py`,\n"
        f"and [CI]({CI}) recomputes every case and checks that the file and the results agree."
    )


def render(v: dict[str, Any], d: dict[str, Any], cfg: dict[str, Any]) -> str:
    out: list[str] = []
    w = out.append
    lam = v["wavelength"]
    g = v["gaussian"]
    rows = g["rows"]
    f64 = [r["f64"] for r in rows]
    f32 = [r["f32"] for r in rows]
    npx = v["nonparaxial"]
    trusted = [r for r in npx["rows"] if r["theta"] <= 0.16]
    wide = npx["widest_angle"]
    win = v["window"]["rows"]
    be = v["band_edge"]
    be_at = {r["z_over_zc"]: r for r in be["rows"]}
    pr = v["precision"]["rows"]
    grin = v["grin"]
    gc = v["gradient_check"]
    en = v["energy"]
    ev = en["evanescent"]
    ds = d["settings"]
    th, ts = d["targets"]["top-hat"], d["targets"]["two-spots"]

    def med(x: Any) -> float:
        return float(np.median(x))

    w("### What came out")
    w("")
    w(
        f"The propagator matches exact answers to round-off. A Gaussian beam with a {um(g['w0'])} waist at "
        f"{lam * 1e9:.4g} nm, propagated over {f(rows[0]['zeta'])} to {f(rows[-1]['zeta'])} Rayleigh ranges, differs "
        f"from the exact beam by at most {f(max(r['field_rel_l2'] for r in f64))} in float64 and "
        f"{f(max(r['field_rel_l2'] for r in f32))} in float32 (relative L2 error over the grid). Its beam radius, "
        f"Gouy phase and on-axis amplitude agree with the formulas to {f(max(r['radius_rel_err'] for r in f64))}, "
        f"{f(max(r['gouy_abs_err'] for r in f64))} rad and {f(max(r['on_axis_amp_rel_err'] for r in f64))}."
    )
    w("")
    w(
        f"The textbook Gaussian-beam formula is itself only paraxial, so it cannot check the exact propagator. "
        f"I derived the first correction, a relative change of θ²/4 on the axis at one Rayleigh range "
        f"(θ = λ/(π w0)). For the {um(g['w0'])} beam the exact propagator is off the formula by "
        f"{f(g['asm_vs_paraxial_formula_at_zr']['on_axis_rel_dev'], 6)}, and the derivation predicts "
        f"{f(g['asm_vs_paraxial_formula_at_zr']['predicted'], 6)}. As the independent check I wrote the exact "
        f"on-axis field as a one-dimensional integral and computed it twice by quadrature, in two different "
        f"variables (they agree to {f(max(r['quadratures_rel_diff'] for r in npx['rows']))}). The FFT propagator "
        f"agrees with it to {f(max(r['asm_vs_quadrature'] for r in trusted))} for waists down to "
        f"{f(min(r['w0_over_lambda'] for r in trusted))} wavelengths."
    )
    w("")
    w(
        f"For the narrowest beam, a waist of {f(npx['rows'][0]['w0_over_lambda'])} wavelengths, it does not at "
        f"first: on a window {f(wide['rows'][0]['width_over_w0'])} "
        f"waists wide the difference is {f(wide['rows'][0]['asm_vs_quadrature'])}. It does not change with finer "
        f"samples ({f(wide['rows'][-1]['asm_vs_quadrature'])} at half the spacing) but falls as the window grows, "
        f"to {f(wide['rows'][-2]['asm_vs_quadrature'])} at {f(wide['rows'][-2]['width_over_w0'])} waists. Light "
        f"near grazing angles leaves the window and comes back in from the other side."
    )
    w("")
    w(
        f"Where the window is too small, the error is the size the periodic FFT predicts. Against an isolated "
        f"beam, the largest error equals the beam's amplitude at the window edge, exp(-(L/2w)²): "
        f"{f(win[1]['max_err_isolated'])} measured and {f(win[1]['edge_amplitude'])} predicted when half the window "
        f"is {f(win[1]['half_width_over_wz'])} beam radii, {f(win[3]['max_err_isolated'])} and "
        f"{f(win[3]['edge_amplitude'])} at {f(win[3]['half_width_over_wz'])}. Against the sum of the beam and its "
        f"periodic copies the error stays below {f(max(r['max_err_periodic'] for r in win))} for every window."
    )
    w("")
    r1, rh = be_at[1], be_at[0.5]
    w(
        f"For a field with fine structure the limit is the distance z_c = N dx²/λ. Beyond it the transfer "
        f"function is undersampled at the band edge, and light at the steepest angle the grid holds has moved half "
        f"a window sideways. A Gaussian with a random phase on every pixel fills the whole band. Compared with "
        f"the same field on a grid {be['pad']} times wider, the periodic grid is off by "
        f"{pct(rh['random_phase']['rel_l2'])} at z_c/2 and by {pct(r1['random_phase']['rel_l2'])} at z_c, where "
        f"{pct(r1['random_phase']['power_left_window'])} of the power has crossed the window edge. The same "
        f"Gaussian without the random phase stays at {f(max(r['plain_gaussian']['rel_l2'] for r in be['rows']))} "
        f"up to {f(be['rows'][-1]['z_over_zc'])} z_c. This is why the masks below are designed at "
        f"{f(th['z_over_zc'])} z_c on a grid padded to twice the mask."
    )
    w("")
    w(
        f"float32 needs one rewrite. With the transfer function written as usual, exp(i k z sqrt(1 - (λf)²)), "
        f"float32 gives an intensity error of {f(pr[-1]['asm-naive-f32'])} after {mm(pr[-1]['z'])}, and the error grows "
        f"with distance. The phase k z sqrt(1 - s) is large, and its rounding error differs from one spatial "
        f"frequency to the next, so it is not a harmless constant phase. Without the plane-wave "
        f"carrier and with sqrt(1 - s) - 1 computed as -s/(1 + sqrt(1 - s)), float32 stays at "
        f"{f(max(r['asm-f32'] for r in pr))} at every distance tested."
    )
    w("")
    w(
        f"Through a graded-index medium, split-step propagation converges at order "
        f"{grin['rows'][-1]['observed_order']:.3f} (theory 2) against the exact Gaussian solution and keeps the "
        f"energy to {f(max(r['energy_rel_change'] for r in grin['rows']))}. jax.grad agrees with my hand-written "
        f"adjoint gradient to {f(gc['grad_vs_adjoint_max_rel'])} and with central finite differences to "
        f"{f(gc['fd_max_rel'])}."
    )
    w("")
    n_s = th["paired"]["eta"]["of"]
    w(
        f"In mask design neither method wins both metrics. Gerchberg-Saxton (GS) puts more light into the target, "
        f"gradient descent makes it much more even. For the top-hat after {ds['iterations']} iterations, GS reaches "
        f"an efficiency of {pct(med(th['gs']['final_eta']))} against {pct(med(th['adam']['final_eta']))}, and "
        f"gradient descent an RMS error inside the target of {f(med(th['adam']['final_err']))} against "
        f"{f(med(th['gs']['final_err']))} (medians over {n_s} starts). Started from the same random phase, GS had "
        f"the higher efficiency in {n_s - th['paired']['eta']['adam_better']} of {n_s} starts and gradient descent "
        f"the lower error in {th['paired']['err']['adam_better']} of {n_s} (sign test p = "
        f"{f(th['paired']['err']['sign_test_p'])}). For two spots the split is the same: {pct(med(ts['gs']['final_eta']))} "
        f"against {pct(med(ts['adam']['final_eta']))}, and {f(med(ts['adam']['final_err']))} against "
        f"{f(med(ts['gs']['final_err']))}. GS also gets there sooner: after 25 iterations it is at "
        f"{pct(th['gs']['checkpoints']['25']['eta_median'])} efficiency where gradient descent is at "
        f"{pct(th['adam']['checkpoints']['25']['eta_median'])}, and it needs no learning rate."
    )
    w("")

    # Tables
    w("### Gaussian beam in free space (Fresnel transfer function against the exact beam)")
    w("")
    w(
        f"{v['gaussian']['n']} x {v['gaussian']['n']} samples, dx = {um(g['dx'])}, waist {um(g['w0'])}, "
        f"Rayleigh range {mm(g['zr'])}. The field error is the relative L2 error over the grid."
    )
    w("")
    w(
        "| z / zR | field error, float64 | float32 | beam radius, exact | measured (float64) | Gouy phase, exact | measured | on-axis amplitude error |"
    )
    w("|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        a = r["f64"]
        w(
            f"| {f(r['zeta'])} | {f(a['field_rel_l2'])} | {f(r['f32']['field_rel_l2'])} | {r['radius_exact'] * 1e6:.10g} µm | "
            f"{a['radius'] * 1e6:.10g} µm | {r['gouy_exact']:.10f} | {a['gouy']:.10f} | {f(a['on_axis_amp_rel_err'])} |"
        )
    w("")
    w("### The exact propagator against the quadrature reference, on the axis")
    w("")
    w(
        f"{npx['n']} x {npx['n']} samples, dx = w0 x {f(npx['dx_over_w0'])}. The paraxial deviation compares the "
        f"exact field with 1/(1 + i z/zR); the prediction is the first-order term z/zR θ² / (2 (1 + (z/zR)²))."
    )
    w("")
    w("| θ | w0 / λ | z / zR | grid against quadrature | two quadratures | paraxial deviation | predicted |")
    w("|---:|---:|---:|---:|---:|---:|---:|")
    for r in npx["rows"]:
        w(
            f"| {f(r['theta'])} | {f(r['w0_over_lambda'])} | {f(r['zeta'])} | {f(r['asm_vs_quadrature'])} | "
            f"{f(r['quadratures_rel_diff'])} | {f(r['paraxial_deviation'], 4)} | {f(r['predicted_deviation'], 4)} |"
        )
    sl = npx["deviation_slope"]
    w("")
    w(
        f"The slope of log(deviation) against log(θ) is {sl['1']:.4f} at z = zR and {sl['2']:.4f} at z = 2 zR (theory 2)."
    )
    w("")
    w(f"The widest beam, θ = {f(wide['theta'])}, at z = zR on larger windows and on finer samples:")
    w("")
    w("| samples | dx / w0 | window / w0 | grid against quadrature |")
    w("|---:|---:|---:|---:|")
    for r in wide["rows"]:
        w(f"| {r['n']} | {f(r['dx_over_w0'])} | {f(r['width_over_w0'])} | {f(r['asm_vs_quadrature'])} |")
    w("")
    w("### Sampling: finer samples, and smaller windows")
    w("")
    rf = v["refinement"]
    w(
        f"Finer samples on a fixed {mm(rf['width'])} window, at z = zR. The error falls faster than any power of dx, "
        f"roughly like the beam's spectrum at the Nyquist frequency, exp(-(π w0 / 2dx)²)."
    )
    w("")
    w("| samples | w0 / dx | error | spectrum at Nyquist |")
    w("|---:|---:|---:|---:|")
    for r in rf["rows"]:
        w(f"| {r['n']} | {f(r['w0_over_dx'])} | {f(r['rel_l2'])} | {f(r['spectrum_at_nyquist'])} |")
    w("")
    w(
        f"Smaller windows at dx = {um(v['window']['dx'])}, z = zR, beam radius there {um(v['window']['wz'])}. Errors are the largest difference, as a share of the peak."
    )
    w("")
    w(
        "| samples | half window / beam radius | against an isolated beam | edge amplitude exp(-(L/2w)²) | against the periodic sum |"
    )
    w("|---:|---:|---:|---:|---:|")
    for r in win:
        w(
            f"| {r['n']} | {f(r['half_width_over_wz'])} | {f(r['max_err_isolated'])} | {f(r['edge_amplitude'])} | "
            f"{f(r['max_err_periodic'])} |"
        )
    w("")
    w(f"### The band edge: z_c = {mm(be['z_critical'])} for {be['n']} samples at {um(be['dx'])}")
    w("")
    w("| z / z_c | random phase: error | power that left the window | plain Gaussian: error |")
    w("|---:|---:|---:|---:|")
    for r in be["rows"]:
        w(
            f"| {f(r['z_over_zc'])} | {f(r['random_phase']['rel_l2'])} | {f(r['random_phase']['power_left_window'])} | "
            f"{f(r['plain_gaussian']['rel_l2'])} |"
        )
    w("")
    w("### Energy")
    w("")
    by = {(r["method"], r["dtype"]): r["rel_change"] for r in en["propagating"]}
    w(
        f"With every frequency propagating, the relative change of the energy over the run is {f(by[('asm', 'f64')])} "
        f"(exact propagator) and {f(by[('fresnel', 'f64')])} (Fresnel) in float64, {f(by[('asm', 'f32')])} and "
        f"{f(by[('fresnel', 'f32')])} in float32. On a grid of λ x {f(ev['dx_over_lambda'])} with a waist of "
        f"λ x {f(ev['w0_over_lambda'])}, {pct(ev['evanescent_share_of_spectrum'])} of the spectrum is evanescent. "
        f"The energy lost then equals the evanescent energy that should decay:"
    )
    w("")
    w("| z / λ | energy lost | predicted | relative difference |")
    w("|---:|---:|---:|---:|")
    for r in ev["rows"]:
        w(f"| {f(r['z_over_lambda'])} | {f(r['loss_share'], 6)} | {f(r['predicted_share'], 6)} | {f(r['rel_diff'])} |")
    w("")
    w("### float32: the usual transfer function against the rewritten one")
    w("")
    w("Relative L2 error of the intensity against float64 (rewritten form). k z is the phase of the carrier.")
    w("")
    w("| z | k z (rad) | usual form, float32 | rewritten, float32 | usual form, float64 |")
    w("|---:|---:|---:|---:|---:|")
    for r in pr:
        w(f"| {mm(r['z'])} | {f(r['kz'])} | {f(r['asm-naive-f32'])} | {f(r['asm-f32'])} | {f(r['asm-naive-f64'])} |")
    w("")
    w("### Split-step through a graded-index medium")
    w("")
    w(
        f"Index n0 (1 - g² r² / 2) with n0 = {grin['n0']}, holding a mode of radius {um(grin['w_mode'])}; input "
        f"waist {um(grin['w0'])}, run over a quarter period ({mm(grin['z'])}), where the beam is widest. "
        f"Beam radius there: {grin['radius_exact'] * 1e6:.6g} µm exact, {grin['radius_split_step'] * 1e6:.6g} µm "
        f"with {grin['rows'][-1]['steps']} steps. The matched mode keeps its shape to "
        f"{f(grin['matched_mode_amplitude_change'])} with the same steps."
    )
    w("")
    w("| steps | error | observed order | energy change |")
    w("|---:|---:|---:|---:|")
    for r in grin["rows"]:
        o = "-" if r["observed_order"] is None else f"{r['observed_order']:.4f}"
        w(f"| {r['steps']} | {f(r['rel_l2'])} | {o} | {f(r['energy_rel_change'])} |")
    w("")
    w("### Mask design")
    w("")
    w(
        f"Mask {ds['n_mask']} x {ds['n_mask']} pixels of {um(ds['dx'])}, Gaussian input of radius {um(ds['w_in'])}, "
        f"λ = {ds['wavelength'] * 1e9:.4g} nm, target plane {mm(ds['z'])} behind the mask ({f(th['z_over_zc'])} z_c), "
        f"propagation on {th['grid_n']} x {th['grid_n']} samples. The top-hat is a disc of radius "
        f"{um(cfg['targets']['top-hat']['radius'])}, and the two spots are Gaussian spots of radius "
        f"{um(cfg['targets']['two-spots']['w_spot'])}, {um(2 * abs(cfg['targets']['two-spots']['centres'][0][0]))} "
        f"apart. Efficiency is the share of the power inside the target region (where the target is at least 1 % "
        f"of its peak). The RMS error is taken inside that region, against the target scaled to fit best, as a "
        f"share of its mean. "
        f"Gradient descent minimises RMS error² + (1 - efficiency) with Adam; that loss was fixed before the run. "
        f"Medians over {n_s} random starts, with the range in brackets."
    )
    w("")
    w(
        "| target | method | efficiency | RMS error | efficiency after 25 iterations | RMS error after 25 | ms per iteration |"
    )
    w("|---|---|---:|---:|---:|---:|---:|")
    for tname, t in d["targets"].items():
        for mname, label in (("gs", "Gerchberg-Saxton"), ("adam", f"gradient (Adam, rate {f(t['lr'])})")):
            m = t[mname]
            e, r = np.asarray(m["final_eta"]), np.asarray(m["final_err"])
            w(
                f"| {tname} | {label} | {pct(med(e))} [{pct(e.min())}, {pct(e.max())}] | {f(med(r))} [{f(r.min())}, "
                f"{f(r.max())}] | {pct(m['checkpoints']['25']['eta_median'])} | {f(m['checkpoints']['25']['err_median'])} | "
                f"{m['ms_per_iteration_per_start']:.2f} |"
            )
    w("")
    rates = ", ".join(f(x["lr"]) for x in th["lr_sweep"])
    w(
        f"The Adam rate was chosen per target from {rates} on one extra start that is not among the {n_s}. "
        f"Run on my PC's CPU ({d['cpu_count']} threads), all starts as one batch with jax.vmap; ms per iteration "
        f"is per start. Re-run on a grid padded four times instead of twice, the final masks change the efficiency "
        f"by at most {f(max(t[m]['recheck_max_abs_eta_change'] for t in d['targets'].values() for m in ('gs', 'adam')))} "
        f"of the input power and the RMS error by at most "
        f"{pct(max(t[m]['recheck_max_rel_err_change'] for t in d['targets'].values() for m in ('gs', 'adam')))} of "
        f"itself, so nothing depends on light wrapped around the grid."
    )

    def published_loss_wins(target: dict[str, Any]) -> int:
        gs_loss = np.asarray(target["gs"]["final_err"]) ** 2 + (1 - np.asarray(target["gs"]["final_eta"]))
        adam_loss = np.asarray(target["adam"]["final_err"]) ** 2 + (1 - np.asarray(target["adam"]["final_eta"]))
        return int(np.sum(adam_loss < gs_loss))

    gs_eta_wins = {
        name: int(np.sum(np.asarray(t["gs"]["final_eta"]) > np.asarray(t["adam"]["final_eta"])))
        for name, t in d["targets"].items()
    }
    n_ts = ts["paired"]["eta"]["of"]
    w("")
    w(
        f"Scoring the same final masks with efficiency alone (dropping the RMS term) reverses who wins: "
        f"Gerchberg-Saxton has the higher efficiency on {gs_eta_wins['top-hat']} of {n_s} top-hat starts and "
        f"{gs_eta_wins['two-spots']} of {n_ts} two-spot starts, while the published loss is lower for gradient "
        f"descent on {published_loss_wins(th)} of {n_s} top-hat starts and {published_loss_wins(ts)} of {n_ts} "
        f"two-spot starts."
    )
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--config", default="configs/full.json")
    ap.add_argument("--readme", default="README.md")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    res = Path(args.results)
    v = json.loads((res / "verification.json").read_text(encoding="utf-8"))
    d = json.loads((res / "design.json").read_text(encoding="utf-8"))
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))["design"]
    block = render(v, d, cfg)
    readme = Path(args.readme).read_text(encoding="utf-8")
    head, rest = readme.split(BEGIN)
    _, tail = rest.split(END)
    new = f"{head}{BEGIN}\n{block}\n{END}{tail}"
    if ANSWER_BEGIN in new:
        top, rest = new.split(ANSWER_BEGIN, 1)
        _, bottom = rest.split(ANSWER_END, 1)
        new = f"{top}{ANSWER_BEGIN}\n{answer(v, d)}\n{ANSWER_END}{bottom}"
    if args.check:
        if new != readme:
            print("README results section is out of date: run python scripts/make_tables.py")
            sys.exit(1)
        print("README results section matches the result files")
        return
    Path(args.readme).write_text(new, encoding="utf-8")
    print("README results section written")


if __name__ == "__main__":
    main()
