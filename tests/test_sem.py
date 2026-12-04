"""Tests of the GeminiSEM harness (need emtwin: installed, or EMTWIN_PATH).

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
    p = GeminiColumn().probe(20.0, 1.0, 0, False, 5.0)
    assert abs(p["alpha"] - 7.456e-3) / 7.456e-3 < 0.05
    assert abs(p["current_A"] - 10.57e-9) / 10.57e-9 < 0.05


def test_smaller_aperture_less_current_and_finer_probe():
    col = GeminiColumn()
    big, small = col.probe(15.0, 1.0, 0, False, 5.0), col.probe(15.0, 12.0, 1, False, 5.0)   # aperture index: 0 = 20 um, 1 = 7 um
    assert small["current_A"] < big["current_A"]
    assert probe_diameters(small)["d50_m"] < probe_diameters(big)["d50_m"]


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
