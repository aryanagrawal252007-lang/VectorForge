"""Smoke test: the vectorforge package is installed and importable."""

import importlib
from importlib.metadata import version


def test_package_is_installed():
    # Raises ModuleNotFoundError if Python cannot find the package.
    importlib.import_module("vectorforge")
    # Install metadata exists only if pip installed the package. Finding the
    # folder by luck (running from the repo root) would not create it.
    assert version("vectorforge")
