"""Shared helpers for the smoke tests.

The repository is a set of scripts, not a package, and several folders contain
modules with the same name (for example ``CycleGAN.py`` in ``CycleGAN/h5`` and
``CycleGAN/keras``). ``load_module`` imports a module from a given folder and
forgets the sibling modules afterwards, so the two copies do not collide.
"""
import importlib
import os
import sys
from pathlib import Path

import pytest

# Must be set before keras is imported anywhere.
os.environ.setdefault("KERAS_BACKEND", "torch")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

ROOT = Path(__file__).resolve().parents[1]


def _folder_modules(folder: Path):
    return {p.stem for p in folder.glob("*.py")}


def load_module(rel_dir: str, name: str):
    """Import ``name`` from ``ROOT/rel_dir`` using that folder as sys.path[0]."""
    folder = ROOT / rel_dir
    siblings = _folder_modules(folder)
    saved = {n: sys.modules.pop(n) for n in list(sys.modules) if n in siblings}
    sys.path.insert(0, str(folder))
    try:
        return importlib.import_module(name)
    finally:
        sys.path.remove(str(folder))
        for n in siblings:
            sys.modules.pop(n, None)
        sys.modules.update(saved)


@pytest.fixture
def load():
    return load_module


@pytest.fixture(scope="session")
def root() -> Path:
    return ROOT
