# VectorForge design notes

Each design decision, why we made it, and what we chose not to do. Newest decisions go at the
bottom of their section.

## Packaging (step 3)

- **`pyproject.toml` with setuptools.** One plain-data config file, the current Python standard
  (PEP 621). setuptools is the most widely used build tool; version 64+ supports editable
  installs from `pyproject.toml` alone (PEP 660). *Not chosen:* `setup.py` (an executable script,
  the older way), Poetry / uv / hatch (an extra tool to learn and explain).
- **Editable install (`pip install -e ".[dev]"`).** Puts a pointer to the source folder in the
  venv's `site-packages`, so `import vectorforge` works from any folder (tests, benchmarks,
  scripts) and edits take effect without reinstalling. *Not chosen:* `sys.path` hacks or
  `PYTHONPATH` (fragile, machine-specific), pytest's `pythonpath` setting (fixes tests only).
- **Flat layout (`vectorforge/` at the repo root).** Simple and matches the planned project layout. *Not chosen:*
  `src/` layout; it guards against importing an un-installed copy, but the editable install
  already covers that for us.
- **Minimal dependencies.** The engine needs only NumPy at runtime; pytest is an optional `dev`
  extra. This shows the indexing and search code is our own.
  - `pyproject.toml` gives loose ranges (`numpy>=2.0`): what the library needs to work.
  - `requirements.txt` pins exact versions (`numpy==2.5.5`): how to reproduce my environment.
  - NumPy 2.0 is the minimum because it changed how float32 mixes with other number types
    (NEP 50), and the engine stores all vectors as float32.

## Tooling and CI (step 4)

- **Ruff as the only linter.** Static analysis catches bugs without running the code (unused
  imports, undefined names, mutable default arguments). Ruff 0.17's defaults already cover
  ~400 bug-focused rules; we add the full `B` (bugbear), `I` (import order), `UP` (modern
  syntax) and `NPY` (NumPy) groups. `NPY002` matters most: it bans the global
  `np.random.seed()` / `np.random.rand()` in favour of `np.random.default_rng(seed)`, so every
  random dataset is reproducible from its own seed. *Not chosen:* flake8 + isort + black (three
  tools for one job), pylint (slow, noisy), mypy (useful later, but needs type hints everywhere).
- **Ruff pinned exactly (`ruff==0.17.8`), pytest by range (`pytest>=8`).** A new ruff release
  can add rules and turn CI red with no code change; a new pytest cannot fail passing tests.
  We upgrade ruff on purpose, not by accident.
- **GitHub Actions on every push and pull request.** A fresh Ubuntu machine installs only what
  `pyproject.toml` declares, then runs `ruff check .` and `pytest`; the exit codes decide pass
  or fail. This proves the code works on a clean machine and that no undeclared library (e.g.
  a forbidden one) is used. *Not chosen:* pre-commit hooks alone (they only run on my machine).
- **Python matrix 3.11 and 3.14.** 3.11 is the oldest we promise (`requires-python`), 3.14 is
  what I develop on. NumPy 2.5 needs Python 3.12+, so on 3.11 pip installs an older NumPy 2.x:
  the loose `numpy>=2.0` range is what makes that possible. Consequence: the exact pins in
  `requirements.txt` only install on 3.12+, so install instructions use `pip install -e ".[dev]"`.
- **One smoke test from the start.** pytest exits with code 5 when it finds no tests, which CI
  treats as failure. `tests/test_package.py` checks the package imports and was installed by pip.
