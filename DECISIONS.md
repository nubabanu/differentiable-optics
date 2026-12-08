# Decisions

Each entry: what was chosen, why, and what was rejected.

## Wave-optics physics and inverse design

### Cancellation-free angular spectrum phase with plane-wave carrier removed

Writing the Helmholtz transfer function naively as `exp(i k z sqrt(1 - s))` with `s = (lambda f)^2` loses precision in `float32` whenever `s << 1` and `k z >> 1`: `sqrt(1 - s)` rounds toward `1`, and multiplying by a large `k z` creates frequency-dependent phase noise that degrades the propagated intensity as `z` grows. `optics/propagate.py` factors out the plane-wave carrier `exp(i k z)` so all fields are envelopes, and rewrites `sqrt(1 - s) - 1` algebraically as `-s / (1 + sqrt(1 - s))` (`angular_spectrum_tf`). That keeps `float32` error flat across propagation distances while `angular_spectrum_tf_naive` is kept solely as a benchmark control. Rejected: running `float32` with the textbook `sqrt(1 - s)` formula, or restricting the simulator to `float64` only.

### Critical propagation distance and padded aperture grids

On a periodic `N x N` FFT grid of spacing `dx`, the phase step of the transfer function between adjacent spatial frequencies near Nyquist (`1 / (2 dx)`) reaches `pi` at `z_critical = N dx^2 / lambda`, which is also the distance where rays at the steepest grid angle cross half the window (`optics/grid.py`). Phase masks are designed at `z < z_critical` of the `n_mask` aperture inside a `2x`-padded propagation grid so diffracted light cannot wrap periodically into the target region, and every final mask is rechecked on a `4x`-padded grid (`scripts/run_design.py`) to verify that wrap-around changes efficiency by less than `1e-3`. Rejected: unpadded FFT propagation, which optimizes spurious wrap-around interference, or absorbing sponge layers that break exact unitarity on free-space propagation.

### Dual-variable 1D quadrature reference for non-paraxial verification

The closed-form ABCD Gaussian beam (`optics/beams.py`) is an exact solution of the paraxial equation, so comparing the exact Helmholtz propagator (`asm`) against it measures the `O(theta^2)` paraxial approximation error rather than numerical error. `optics/reference.py` evaluates the exact non-paraxial on-axis Sommerfeld integral by adaptive Gauss-Kronrod quadrature (`scipy.integrate.quad`) in two independent integration variables: radial spectral power `u` (`on_axis_exact`) and `t = sqrt(|1 - theta^2 u|)` (`on_axis_exact_substituted`), which removes the square-root branch singularity at the evanescent boundary `u = 1 / theta^2`. Both quadratures agree to `< 1e-11` without using any grid or FFT. Rejected: verifying `asm` against a finer FFT grid alone, which shares periodic boundary conditions and transfer-function algebra.

### Scale-invariant target shape error alongside diffraction efficiency

Phase-mask design faces two competing objectives: putting high power inside the target support (`eta`) and matching the target intensity profile evenly inside that support (`err`). `optics/design.py` defines `err` around the least-squares scale factor `c = <I, T> / <T, T>` normalized by the mean scaled target over the signal mask (`T >= 0.01 max(T)`), making shape error invariant to overall efficiency. Gradient optimization minimizes `err^2 + (1 - eta)` with Adam (`jax.vmap(jax.value_and_grad(...))` compiled inside `jax.lax.scan`), with the learning rate selected on a held-out tuning seed separate from the reported evaluation seeds. Rejected: unnormalized MSE `(I - T)^2` over the full plane, which conflates background speckle outside the target with uniformity inside it, or tuning Adam's learning rate on the test seeds.

### Focusing-lens start, measured apart from the published sweep

The published comparison starts both methods from uniform random phases. `scripts/run_warm_start.py` instead starts Gerchberg-Saxton from the thin-lens phase `phi = -k r^2 / (2 f)` with `f = z / scale` and scales 1/2, 1 and 3/2, so the focal lengths are twice the target distance, the target distance, and two thirds of it. It uses the mask size, pixel pitch and distance already in `configs/full.json`, both published targets, and the same iteration count, but only those three starts. The final masks are rechecked on the wider `recheck_pad` grid (matching `scripts/run_design.py`), and the final RMS error, signal-window energy, and wider-grid differences are written to `results/warm_start.json` by that script. The process forces `JAX_PLATFORMS=cpu` and refuses a CUDA or GPU device. Rejected: a weighted target in the same change, repeating the ten random seeds, and any GPU timing in that run.

### OpenCL throughput of one angular-spectrum step on the Radeon

This machine has no NVIDIA GPU, so the step was not timed with CUDA. `scripts/run_radeon_throughput.py` selects the OpenCL device whose AMD board name is `AMD Radeon RX 6950 XT` and refuses the integrated GPU. It applies one free-space angular-spectrum step (`fft2`, multiply by the library transfer function, `ifft2`) in complex64 on the published verification grid, checks the field against `optics.propagate` on a small grid and on that grid, and only then writes `results/radeon_opencl.json`. The README points at the file and does not copy the figure into the prose. pyopencl is not in `requirements.txt`: the published CPU results do not need it, and CI has no such device. The script carries `# mypy: ignore-errors` because pyopencl ships no type stubs and strict mypy rejects those untyped calls. Rejected: CUDA, the integrated GPU, and any throughput the run did not measure.

## Checks and CI

### pre-commit runs the checks

One file, `.pre-commit-config.yaml`, lists every check with a pinned version. The same hooks run locally before each commit and in CI on every push (job `pre-commit` in `.github/workflows/ci.yml`), so a check cannot pass in one place and fail in the other. Rejected: a Makefile or a script, which runs only when someone remembers it, and pre-commit.ci, which needs a GitHub App with write access to the repository.

### Basic file checks (pre-commit-hooks)

`check-yaml` and `check-toml` stop config files that would not parse, `check-merge-conflict` stops leftover conflict markers, `check-added-large-files` stops a file over 500 kB from being committed by accident, and two fixers remove trailing spaces and add the final newline, so diffs show only real changes. No hook touches `results/`: those files are written by code and must stay byte for byte as it wrote them.

### ruff check and ruff format

One fast tool for lint, import order and formatting. It used to run as a step of the test job; now it runs once, in the pre-commit job, at the same version (0.17.6) as in `requirements-dev.txt`. Rejected: flake8, isort and black, three tools for what ruff does alone.

### Strict static typing, dead-code detection, and module boundaries

`mypy --strict` (`2.4.1`) checks `optics/`, `scripts/`, and `tests/` (`optics/py.typed` marks the package as typed). `vulture` (`2.16`) flags unused functions, parameters, and variables, and `import-linter` (`2.17`) enforces a four-layer architecture (`verify -> design -> propagate | beams | reference -> grid`) plus mutual independence of `optics.propagate`, `optics.beams`, and `optics.reference` so analytical and quadrature reference solutions never import the FFT propagator they verify. Rejected: leaving `mypy` off or relying on manual review to keep reference solvers independent of the propagator.

### typos

Finds misspelled words in code, comments and the README. It knows a list of common misspellings and flags nothing else, so most names and units pass. It only reports: a German word or a name that looks like a misspelling would otherwise be "corrected" in place. `pyproject.toml` lets through Strang splitting. Rejected: codespell, which does the same with a longer list of exceptions to keep.

### actionlint

Checks the workflow files before they are pushed: syntax, `${{ }}` expressions, the inputs of known actions, and every `run:` script through ShellCheck where ShellCheck is installed (as on GitHub's runners). Rejected: finding these errors only when a run fails.

### zizmor

Security checks for the workflows: actions not pinned to a commit, the checkout token left in the workspace, permissions wider than needed, values from outside pasted into shell commands. Rejected: reviewing workflows by eye only; zizmor knows the attacks that have hit real projects and runs on every change.

### gitleaks

Stops a commit that contains a key, a token or a password. Before a commit it reads what is staged; in CI, where nothing is staged, the step "No secret in any commit" reads the whole history (hence `fetch-depth: 0`). GitHub's secret scanning and push protection are on as well, but they act only when a commit reaches GitHub; gitleaks stops it before it leaves the machine. Rejected: the gitleaks GitHub Action, a second copy of the same tool with a version of its own to keep up to date.

### Coverage in the run summary

The tests run under coverage.py (`coverage run -m pytest`, with branch coverage), and `coverage report --format=markdown` writes the table into the run summary, so every run shows what the tests reach. Coverage counts the package `optics/`; the scripts in `scripts/` run in the smoke step. The floor `fail_under = 95` in `pyproject.toml` fails the run when coverage drops: 97.5 % on 29 Nov 2026, rounded down to the multiple of 5 at least one point below, so that a small difference between Linux and Windows runs cannot fail it. Rejected: Codecov, a third-party app with a token; coverage comments on pull requests, which need a bot with write access; pytest-cov, a plugin for what one more command does.

### pip-audit

`.github/workflows/pip-audit.yml` installs the packages the way CI installs them for the tests and checks every installed package, the dependencies of the dependencies included, against the Python advisory database: on pull requests, on pushes to `main` and every Monday, because new advisories appear without any change here. Rejected: Dependabot alerts alone, which see only the packages named in the requirement files, and `pypa/gh-action-pip-audit`, a wrapper around the same tool whose last release is from August 2024.

### Actions pinned to commit SHAs

A tag such as `v7` can be moved to other code; a commit SHA cannot. The version stays as a comment, and Dependabot updates both. Every checkout sets `persist-credentials: false`, because no job pushes, and the token of every job may only read the repository (`contents: read`); only the CodeQL job may also write its findings (`security-events: write`). Rejected: tags, which trust the action's owner and everyone who can push to it.

### Dependabot

Once a week, one grouped pull request per ecosystem: GitHub Actions, the pre-commit hooks and pip (`requirements*.txt`). A release is proposed only when it is seven days old, so a broken or hijacked release is usually withdrawn before it gets here. `requirements.txt` holds the versions the published results were made with (JAX, NumPy, SciPy). Its pull requests are never merged automatically: a bump to one of these pins needs a new run first, and is merged together with that run's results or closed. Rejected: Renovate, which needs an app, and updating by hand, which does not happen.

### CodeQL

GitHub's code scanning for the Python code: injection, path traversal, unsafe deserialisation, weak cryptography. It runs on pushes to `main` and on pull requests, and its findings appear under Security > Code scanning. Rejected: Bandit, which looks at one statement at a time, while CodeQL follows a value from where it enters to where it is used.

### CONTRIBUTING.md

The contributor guide (setup, checks, layout, rules for every change) is `CONTRIBUTING.md`, the file GitHub links when someone opens an issue or a pull request. Rejected: rules spread over the README, where nobody looks for them before a change.
