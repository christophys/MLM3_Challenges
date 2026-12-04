"""Find emtwin (the Koch group's ray tracer) without making it a hard install requirement.

Search order: an installed ``emtwin`` package; the folder in the ``EMTWIN_PATH`` environment variable (the folder
that contains the ``emtwin`` package, e.g. ``.../tem-alignment-twin/emtwin_koch``); a folder ``emtwin`` or
``emtwin_koch`` next to this repository.
"""
from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def load():
    try:
        return importlib.import_module("emtwin")
    except ImportError:
        pass
    candidates = [os.environ.get("EMTWIN_PATH"), REPO.parent / "emtwin_koch", REPO.parent / "emtwin",
                  REPO.parent / "tem-alignment-twin" / "emtwin_koch"]
    for c in candidates:
        if c and (Path(c) / "emtwin" / "__init__.py").is_file():
            sys.path.insert(0, str(c))
            return importlib.import_module("emtwin")
    raise ImportError(
        "emtwin not found. Install it, or set EMTWIN_PATH to the folder that contains the 'emtwin' package "
        "(see the README of this repository).")
