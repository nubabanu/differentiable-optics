# Working on this repository

How to set it up, run the checks and make a change. Why each tool and setting is
there: [DECISIONS.md](DECISIONS.md).

## Set up, test, lint

```bash
python -m venv .venv && . .venv/bin/activate         # Python 3.12
pip install -r requirements-dev.txt
pip install pre-commit==4.7.0 && pre-commit install  # hooks run before every commit
pytest -q                                            # every case again, on CPU JAX
mypy
vulture
PYTHONPATH=. lint-imports
coverage run -m pytest -q && coverage report         # with coverage, as in CI
python scripts/make_tables.py --check                # the README results match results/
python scripts/recount.py                            # no README number outside the generated part
pre-commit run --all-files                           # every hook, as CI runs them
```

## Layout

- `optics/`: the package: grid, beams, propagation, the design, the reference solutions and the verification.
- `scripts/`: `run_verification.py`, `run_design.py`, `run_warm_start.py` and `run_radeon_throughput.py` write `results/`, `make_tables.py` writes the README results from it, `recount.py` fails on a README number outside the generated part.
- `configs/`: `full.json`, the settings of both runs, and `smoke.json`.
- `results/`: `verification.json`, `design.json`, `warm_start.json` and `radeon_opencl.json`.
- `tests/`: the tests.

## Rules for every change

- Every number in the README comes from a file in `results/`. `scripts/make_tables.py` writes the results section and `scripts/recount.py` finds any number outside it; never type a number by hand.
- Result files are written by the code. Never edit one by hand; run the code again.
- No dead code: no unused functions, arguments, settings or commented-out code.
- Comments say why the code does something, not what it does.
- A new dependency, tool, limit or threshold gets a short entry in DECISIONS.md: why, and which alternative was rejected.
