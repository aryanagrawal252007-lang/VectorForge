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
