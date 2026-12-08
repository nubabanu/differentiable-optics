# differentiable-optics

<p align="left">
  <a href="https://github.com/zuhalsicim/differentiable-optics/actions/workflows/ci.yml">
    <img src="https://github.com/zuhalsicim/differentiable-optics/actions/workflows/ci.yml/badge.svg" alt="CI" />
  </a>
  <a href="https://doi.org/10.5281/zenodo.24948713">
    <img src="https://zenodo.org/badge/DOI/10.5281/zenodo.24948713.svg" alt="DOI" />
  </a>
  <a href="https://colab.research.google.com/github/zuhalsicim/differentiable-optics/blob/main/notebooks/quickstart.ipynb">
    <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open in Colab" />
  </a>
  <a href="https://zuhalsicimkaradavut.com/projects/differentiable-optics/">
    <img src="https://img.shields.io/badge/Project-Proof_Page-blue" alt="Project Page" />
  </a>
</p>

<p align="center">
  <a href="https://zuhalsicimkaradavut.com/projects/differentiable-optics/">
    <img src="https://zuhalsicimkaradavut.com/thumbs/differentiable-optics.webp" alt="Differentiable JAX wave optics propagator and phase mask comparison" />
  </a>
</p>

**Project page & proof:** [zuhalsicimkaradavut.com/projects/differentiable-optics](https://zuhalsicimkaradavut.com/projects/differentiable-optics/) · **Author:** [Zuhal Karadavut (Zuhal Sicim · @zuhalsicim)](https://zuhalsicimkaradavut.com)

<!-- answer:begin -->
Can I write a wave-optics simulator in JAX that is right to round-off, and is its gradient worth having?
Yes to both, while the sampling conditions hold. Against the exact Gaussian beam the propagator is off by
at most 8.43e-16 in float64 (relative L2 error), and where the sampling conditions fail, the error
is the size the theory predicts. Designing a top-hat phase mask with jax.grad brings the RMS error inside the
target to 0.0735, against 0.196 for Gerchberg-Saxton (medians over 10 starts, lower in 10 of 10).
Gerchberg-Saxton still puts slightly more light into the target, 95.2 % against 93.1 %, and gets
there sooner. Every number in this file is written from [`results/`](results/) by `scripts/make_tables.py`,
and [CI](https://github.com/zuhalsicim/differentiable-optics/actions/workflows/ci.yml) recomputes every case and checks that the file and the results agree.
<!-- answer:end -->

To reproduce: `python -m scripts.run_verification` and `python -m scripts.run_design` write `results/`, then
`python scripts/make_tables.py` rewrites this file. Everything runs on a CPU.

The simulator propagates a scalar field through free space with the angular spectrum method (exact) and its
paraxial Fresnel form, and through a graded-index medium by split-step. I checked each part against an exact
answer. Then I used jax.grad to design phase masks that turn a Gaussian beam into a top-hat or two spots, and
compared them with the classical Gerchberg-Saxton algorithm on the same targets and the same random starts.

Everything in the results section and in the answer above is written by `scripts/make_tables.py` from the
files in `results/`. CI fails if the two disagree, and `scripts/recount.py` fails if a number appears
anywhere else in this file.

## Results

<!-- results:begin -->
### What came out

The propagator matches exact answers to round-off. A Gaussian beam with a 50 µm waist at 633 nm, propagated over 0.5 to 3 Rayleigh ranges, differs from the exact beam by at most 8.43e-16 in float64 and 2.09e-7 in float32 (relative L2 error over the grid). Its beam radius, Gouy phase and on-axis amplitude agree with the formulas to 3.33e-16, 2.22e-16 rad and 4.44e-16.

The textbook Gaussian-beam formula is itself only paraxial, so it cannot check the exact propagator. I derived the first correction, a relative change of θ²/4 on the axis at one Rayleigh range (θ = λ/(π w0)). For the 50 µm beam the exact propagator is off the formula by 4.05983e-6, and the derivation predicts 4.05983e-6. As the independent check I wrote the exact on-axis field as a one-dimensional integral and computed it twice by quadrature, in two different variables (they agree to 1.33e-12). The FFT propagator agrees with it to 1.17e-15 for waists down to 1.99 wavelengths.

For the narrowest beam, a waist of 0.995 wavelengths, it does not at first: on a window 32 waists wide the difference is 3.89e-6. It does not change with finer samples (3.89e-6 at half the spacing) but falls as the window grows, to 2.57e-8 at 256 waists. Light near grazing angles leaves the window and comes back in from the other side.

Where the window is too small, the error is the size the periodic FFT predicts. Against an isolated beam, the largest error equals the beam's amplitude at the window edge, exp(-(L/2w)²): 0.00597 measured and 0.00598 predicted when half the window is 2.26 beam radii, 9.93e-6 and 9.93e-6 at 3.39. Against the sum of the beam and its periodic copies the error stays below 6.75e-16 for every window.

For a field with fine structure the limit is the distance z_c = N dx²/λ. Beyond it the transfer function is undersampled at the band edge, and light at the steepest angle the grid holds has moved half a window sideways. A Gaussian with a random phase on every pixel fills the whole band. Compared with the same field on a grid 4 times wider, the periodic grid is off by 3.18 % at z_c/2 and by 33.5 % at z_c, where 9.77 % of the power has crossed the window edge. The same Gaussian without the random phase stays at 9.78e-8 up to 2 z_c. This is why the masks below are designed at 0.742 z_c on a grid padded to twice the mask.

float32 needs one rewrite. With the transfer function written as usual, exp(i k z sqrt(1 - (λf)²)), float32 gives an intensity error of 0.00545 after 100 mm, and the error grows with distance. The phase k z sqrt(1 - s) is large, and its rounding error differs from one spatial frequency to the next, so it is not a harmless constant phase. Without the plane-wave carrier and with sqrt(1 - s) - 1 computed as -s/(1 + sqrt(1 - s)), float32 stays at 2.13e-7 at every distance tested.

Through a graded-index medium, split-step propagation converges at order 2.000 (theory 2) against the exact Gaussian solution and keeps the energy to 1.37e-13. jax.grad agrees with my hand-written adjoint gradient to 1.94e-16 and with central finite differences to 1.97e-8.

In mask design neither method wins both metrics. Gerchberg-Saxton (GS) puts more light into the target, gradient descent makes it much more even. For the top-hat after 400 iterations, GS reaches an efficiency of 95.2 % against 93.1 %, and gradient descent an RMS error inside the target of 0.0735 against 0.196 (medians over 10 starts). Started from the same random phase, GS had the higher efficiency in 10 of 10 starts and gradient descent the lower error in 10 of 10 (sign test p = 0.00195). For two spots the split is the same: 95.0 % against 93.4 %, and 0.0884 against 0.193. GS also gets there sooner: after 25 iterations it is at 93.9 % efficiency where gradient descent is at 72.1 %, and it needs no learning rate.

### Gaussian beam in free space (Fresnel transfer function against the exact beam)

256 x 256 samples, dx = 10 µm, waist 50 µm, Rayleigh range 12.41 mm. The field error is the relative L2 error over the grid.

| z / zR | field error, float64 | float32 | beam radius, exact | measured (float64) | Gouy phase, exact | measured | on-axis amplitude error |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.5 | 4.16e-16 | 1.94e-7 | 55.90169944 µm | 55.90169944 µm | 0.4636476090 | 0.4636476090 | 2.22e-16 |
| 1 | 4.71e-16 | 1.90e-7 | 70.71067812 µm | 70.71067812 µm | 0.7853981634 | 0.7853981634 | 2.22e-16 |
| 2 | 7.46e-16 | 2.01e-7 | 111.8033989 µm | 111.8033989 µm | 1.1071487178 | 1.1071487178 | 4.44e-16 |
| 3 | 8.43e-16 | 2.09e-7 | 158.113883 µm | 158.113883 µm | 1.2490457724 | 1.2490457724 | 2.22e-16 |

### The exact propagator against the quadrature reference, on the axis

128 x 128 samples, dx = w0 x 0.25. The paraxial deviation compares the exact field with 1/(1 + i z/zR); the prediction is the first-order term z/zR θ² / (2 (1 + (z/zR)²)).

| θ | w0 / λ | z / zR | grid against quadrature | two quadratures | paraxial deviation | predicted |
|---:|---:|---:|---:|---:|---:|---:|
| 0.32 | 0.995 | 1 | 3.89e-6 | 1.14e-16 | 0.02543 | 0.0256 |
| 0.32 | 0.995 | 2 | 2.28e-5 | 9.03e-16 | 0.0201 | 0.02048 |
| 0.16 | 1.99 | 1 | 1.58e-16 | 8.51e-16 | 0.006397 | 0.0064 |
| 0.16 | 1.99 | 2 | 1.17e-15 | 2.06e-15 | 0.005096 | 0.00512 |
| 0.08 | 3.98 | 1 | 3.52e-16 | 5.91e-15 | 0.0016 | 0.0016 |
| 0.08 | 3.98 | 2 | 3.35e-16 | 4.81e-14 | 0.001279 | 0.00128 |
| 0.04 | 7.96 | 1 | 2.36e-16 | 2.81e-14 | 4.000e-4 | 4.000e-4 |
| 0.04 | 7.96 | 2 | 3.98e-16 | 2.05e-13 | 3.199e-4 | 3.200e-4 |
| 0.02 | 15.9 | 1 | 1.11e-16 | 3.09e-13 | 1.000e-4 | 1.000e-4 |
| 0.02 | 15.9 | 2 | 4.16e-16 | 4.25e-13 | 7.999e-5 | 8.000e-5 |
| 0.01 | 31.8 | 1 | 1.11e-16 | 3.39e-13 | 2.500e-5 | 2.500e-5 |
| 0.01 | 31.8 | 2 | 4.16e-16 | 1.33e-12 | 2.000e-5 | 2.000e-5 |

The slope of log(deviation) against log(θ) is 1.9986 at z = zR and 1.9956 at z = 2 zR (theory 2).

The widest beam, θ = 0.32, at z = zR on larger windows and on finer samples:

| samples | dx / w0 | window / w0 | grid against quadrature |
|---:|---:|---:|---:|
| 128 | 0.25 | 32 | 3.89e-6 |
| 256 | 0.25 | 64 | 3.36e-7 |
| 512 | 0.25 | 128 | 1.78e-7 |
| 1024 | 0.25 | 256 | 2.57e-8 |
| 256 | 0.125 | 32 | 3.89e-6 |

### Sampling: finer samples, and smaller windows

Finer samples on a fixed 2.56 mm window, at z = zR. The error falls faster than any power of dx, roughly like the beam's spectrum at the Nyquist frequency, exp(-(π w0 / 2dx)²).

| samples | w0 / dx | error | spectrum at Nyquist |
|---:|---:|---:|---:|
| 32 | 0.625 | 0.354 | 0.381 |
| 40 | 0.781 | 0.171 | 0.222 |
| 48 | 0.937 | 0.0772 | 0.114 |
| 56 | 1.09 | 0.0326 | 0.0522 |
| 64 | 1.25 | 0.0125 | 0.0212 |
| 80 | 1.56 | 0.00131 | 0.00242 |
| 96 | 1.87 | 8.58e-5 | 1.71e-4 |
| 128 | 2.5 | 8.84e-8 | 2.01e-7 |
| 256 | 5 | 4.71e-16 | 1.62e-27 |

Smaller windows at dx = 10 µm, z = zR, beam radius there 70.71 µm. Errors are the largest difference, as a share of the peak.

| samples | half window / beam radius | against an isolated beam | edge amplitude exp(-(L/2w)²) | against the periodic sum |
|---:|---:|---:|---:|---:|
| 24 | 1.7 | 0.0566 | 0.0561 | 4.23e-16 |
| 32 | 2.26 | 0.00597 | 0.00598 | 4.00e-16 |
| 40 | 2.83 | 3.35e-4 | 3.35e-4 | 4.23e-16 |
| 48 | 3.39 | 9.93e-6 | 9.93e-6 | 3.93e-16 |
| 64 | 4.53 | 1.28e-9 | 1.28e-9 | 5.66e-16 |
| 96 | 6.79 | 3.93e-16 | 9.72e-21 | 3.93e-16 |
| 128 | 9.05 | 6.75e-16 | 2.65e-36 | 6.75e-16 |
| 256 | 18.1 | 4.58e-16 | 4.90e-143 | 4.58e-16 |

### The band edge: z_c = 40.44 mm for 256 samples at 10 µm

| z / z_c | random phase: error | power that left the window | plain Gaussian: error |
|---:|---:|---:|---:|
| 0.125 | 0.00698 | 2.33e-5 | 3.34e-8 |
| 0.25 | 0.0143 | 9.89e-5 | 4.25e-8 |
| 0.5 | 0.0318 | 5.35e-4 | 5.51e-8 |
| 1 | 0.335 | 0.0977 | 7.27e-8 |
| 2 | 1.77 | 0.757 | 9.78e-8 |

### Energy

With every frequency propagating, the relative change of the energy over the run is 2.22e-16 (exact propagator) and 2.22e-16 (Fresnel) in float64, 1.73e-7 and 1.73e-7 in float32. On a grid of λ x 0.25 with a waist of λ x 0.3, 17.3 % of the spectrum is evanescent. The energy lost then equals the evanescent energy that should decay:

| z / λ | energy lost | predicted | relative difference |
|---:|---:|---:|---:|
| 0.05 | 0.0567643 | 0.0567643 | 1.29e-15 |
| 0.2 | 0.127982 | 0.127982 | 2.29e-15 |
| 1 | 0.168229 | 0.168229 | 2.33e-15 |
| 5 | 0.172245 | 0.172245 | 1.99e-15 |

### float32: the usual transfer function against the rewritten one

Relative L2 error of the intensity against float64 (rewritten form). k z is the phase of the carrier.

| z | k z (rad) | usual form, float32 | rewritten, float32 | usual form, float64 |
|---:|---:|---:|---:|---:|
| 1 mm | 9926 | 9.03e-7 | 1.63e-7 | 7.52e-16 |
| 10 mm | 99260 | 5.77e-5 | 1.77e-7 | 3.82e-13 |
| 30 mm | 2.98e5 | 4.98e-4 | 1.59e-7 | 1.38e-12 |
| 100 mm | 9.93e5 | 0.00545 | 2.13e-7 | 1.44e-11 |

### Split-step through a graded-index medium

Index n0 (1 - g² r² / 2) with n0 = 1.5, holding a mode of radius 10 µm; input waist 6 µm, run over a quarter period (1.169 mm), where the beam is widest. Beam radius there: 16.6667 µm exact, 16.6666 µm with 256 steps. The matched mode keeps its shape to 4.71e-6 with the same steps.

| steps | error | observed order | energy change |
|---:|---:|---:|---:|
| 4 | 0.0283 | - | 1.78e-15 |
| 8 | 0.00697 | 2.0198 | 4.22e-15 |
| 16 | 0.00174 | 2.0049 | 7.99e-15 |
| 32 | 4.34e-4 | 2.0012 | 1.58e-14 |
| 64 | 1.08e-4 | 2.0003 | 3.04e-14 |
| 128 | 2.71e-5 | 2.0001 | 6.46e-14 |
| 256 | 6.78e-6 | 2.0000 | 1.37e-13 |

### Mask design

Mask 128 x 128 pixels of 10 µm, Gaussian input of radius 300 µm, λ = 633 nm, target plane 15 mm behind the mask (0.742 z_c), propagation on 256 x 256 samples. The top-hat is a disc of radius 200 µm, and the two spots are Gaussian spots of radius 50 µm, 400 µm apart. Efficiency is the share of the power inside the target region (where the target is at least 1 % of its peak). The RMS error is taken inside that region, against the target scaled to fit best, as a share of its mean. Gradient descent minimises RMS error² + (1 - efficiency) with Adam; that loss was fixed before the run. Medians over 10 random starts, with the range in brackets.

| target | method | efficiency | RMS error | efficiency after 25 iterations | RMS error after 25 | ms per iteration |
|---|---|---:|---:|---:|---:|---:|
| top-hat | Gerchberg-Saxton | 95.2 % [94.8 %, 95.4 %] | 0.196 [0.189, 0.204] | 93.9 % | 0.24 | 3.02 |
| top-hat | gradient (Adam, rate 0.3) | 93.1 % [92.9 %, 93.5 %] | 0.0735 [0.0709, 0.0762] | 72.1 % | 0.176 | 3.23 |
| two-spots | Gerchberg-Saxton | 95.0 % [93.7 %, 95.4 %] | 0.193 [0.165, 0.215] | 93.3 % | 0.278 | 3.17 |
| two-spots | gradient (Adam, rate 1) | 93.4 % [92.3 %, 94.4 %] | 0.0884 [0.0764, 0.101] | 14.1 % | 0.23 | 3.18 |

The Adam rate was chosen per target from 0.01, 0.03, 0.1, 0.3, 1, 3 on one extra start that is not among the 10. Run on my PC's CPU (16 threads), all starts as one batch with jax.vmap; ms per iteration is per start. Re-run on a grid padded four times instead of twice, the final masks change the efficiency by at most 1.76e-4 of the input power and the RMS error by at most 0.410 % of itself, so nothing depends on light wrapped around the grid.

Scoring the same final masks with efficiency alone (dropping the RMS term) reverses who wins: Gerchberg-Saxton has the higher efficiency on 10 of 10 top-hat starts and 10 of 10 two-spot starts, while the published loss is lower for gradient descent on 10 of 10 top-hat starts and 9 of 10 two-spot starts.
<!-- results:end -->

## How to run

The verification and the design runs use the CPU.

```
python -m venv .venv
.venv/bin/pip install -r requirements-dev.txt      # on Windows: .venv\Scripts\pip
python -m pytest -q                                 # every claim above has a test
python -m scripts.run_verification                  # writes results/verification.json
python -m scripts.run_design                        # writes results/design.json
python -m scripts.run_warm_start                    # writes results/warm_start.json
python scripts/make_tables.py                       # rewrites the results section of this README
```

The settings for both runs are in `configs/full.json`.

### Optional OpenCL throughput run

One angular-spectrum step was also measured separately with OpenCL on this machine's `AMD Radeon RX 6950 XT`
(throughput in `results/radeon_opencl.json`; not a CUDA or NVIDIA figure). Re-running it is optional,
keeps the CPU setup above independent, and requires a compatible AMD Radeon OpenCL runtime/ICD plus
`pyopencl`:

```
.venv/bin/pip install pyopencl==2026.1.5            # on Windows: .venv\Scripts\pip
python -m scripts.run_radeon_throughput             # OpenCL, writes results/radeon_opencl.json
```

## How it works

All fields are envelopes, with the plane-wave carrier along z taken out. `optics/propagate.py` holds the
transfer functions, the propagator and its adjoint, and the split-step loop. `optics/beams.py` gives the exact
Gaussian beam through any ABCD system (free space, a graded-index medium) with the complex beam parameter.
`optics/reference.py` is the independent check: the exact non-paraxial field on the axis as a one-dimensional
integral, computed by quadrature with no FFT and no grid. `optics/design.py` has both design methods, the two
metrics, and a hand-written adjoint gradient that the tests compare with jax.grad. `optics/verify.py` runs the
cases; the tests call the same functions with the same settings.

The design grid is twice the size of the mask, so light that leaves the mask aperture is not folded back into
the target plane, and the target distance is below the sampling limit z_c of the mask grid. Both design
methods use the same propagator, the same targets and the same random starting phases, one per seed.

## Limits

- Scalar, monochromatic waves only. No polarisation, so nothing here holds for features so small that the
  vector nature of light matters.
- The medium case is paraxial: one smooth graded-index profile, no reflections, no absorption.
- I measured one angular-spectrum step on this machine's `AMD Radeon RX 6950 XT` with OpenCL. The grid, the
  device name and the throughput are in `results/radeon_opencl.json`. That figure is an OpenCL measurement
  on this Radeon, not a CUDA or NVIDIA figure. I did not measure GPU memory, and nothing is sharded across
  devices. This machine has no NVIDIA GPU. The batch of design starts is one jax.vmap on one device.
- The design comparison is one setup: one mask size, one distance, two targets, plain Gerchberg-Saxton from
  random phases. Gerchberg-Saxton from a non-random focusing-lens phase, three fixed curvatures on that same
  mask and distance, was run; the RMS error and the window energy are in `results/warm_start.json`. A weighted
  target was not run. This is not a verdict on phase retrieval in general.
- Gradient descent optimises the two reported metrics directly and Gerchberg-Saxton does not, so the
  comparison favours gradient descent on the RMS error by construction. I fixed the loss weights once, before
  the run. On the committed starts, dropping the RMS term reverses the winner; the counts under efficiency
  alone and under the published loss are generated in the Mask design section above and checked in
  `tests/test_design.py`. No new mask was designed for that check. Other weights would move the trade-off.
- The mask is ideal, with phase-only pixels and no crosstalk, quantisation, aberrations or noise.
- Timings come from one PC and are a rough guide only.
