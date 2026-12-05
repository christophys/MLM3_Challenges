"""Tests of the GeminiSEM harness (need EDMORE: $EDMORE or next to this repository).

    python -m pytest tests -q
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
try:
    from mlm3 import _emtwin
    _emtwin.load()
except ImportError:                                   # pragma: no cover
    pytest.skip("emtwin not available", allow_module_level=True)

from mlm3.sem import GeminiColumn, GeminiSEM, probe_diameters  # noqa: E402
from mlm3.sem.score import score_s1  # noqa: E402


def test_calibration_reference_point():
    """20 kV, 20 um aperture, WD 5 mm: alpha and probe current as measured on the GeminiSEM 500."""
    col = GeminiColumn()
    p = col.probe(20.0, col.col.cond_ref, 0, False, 5.0)              # the reference condenser of the calibration
    assert abs(p["alpha"] - 7.456e-3) / 7.456e-3 < 0.05
    assert abs(p["current_A"] - 10.57e-9) / 10.57e-9 < 0.05


def test_condenser_branch_current_and_best_probe():
    """On the operating branch the current falls with the condenser; the best probe at 15 kV is about 0.6 nm."""
    col = GeminiColumn()
    c1, c2 = col.branch(15.0)
    ps = [col.probe(15.0, c, 0, False, 5.0) for c in np.geomspace(c1, c2, 6)]
    I = [p["current_A"] for p in ps]
    assert all(b < a for a, b in zip(I, I[1:]))
    usable = [p for p in ps if p["alpha"] < 0.0299 and p["current_A"] < 2e-8]     # not clipped by the bore
    assert 0.5e-9 < min(probe_diameters(p)["d50_m"] for p in usable) < 0.7e-9


def test_acquire_and_score_s1():
    sem = GeminiSEM(task="S1", seed=3)
    sem.set_eht(15.0); sem.set_aperture(1); sem.set_condenser(14.0)
    sem.set_scan(store=1, mag=50_000, scan_rate=5)
    shot = sem.acquire()
    assert shot["image"].ndim == 2 and shot["dose_e_per_nm2"] > 0 and sem.clock_s > 0
    r = score_s1(sem, shot, "S1-a")
    assert set(r) >= {"passed", "score", "resolution_nm"}


def test_absd_has_four_segments():
    sem = GeminiSEM(task="S2", seed=3)
    sem.set_eht(15.0); sem.set_detector("aBSD"); sem.set_scan(store=1, mag=20_000, scan_rate=3)
    shot = sem.acquire()
    assert isinstance(shot["image"], dict) and len(shot["image"]) == 4
