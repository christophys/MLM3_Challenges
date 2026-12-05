"""
Tasks and scoring of the SEM challenges (practice seeds < 1000; secret seeds on the organisers' machine).

S1  resolution, sampling and dose: deliver one image of gold on carbon with a target resolution.
    Passes if (a) the probe diameter d50 at the specimen (incl. defocus and astigmatism) is <= the target,
    (b) the pixel size is between target / 3 and target / 2 (Nyquist, without heavy oversampling), and
    (c) the gold / carbon contrast-to-noise ratio per pixel is >= 5 (Rose criterion).
    Score of a passing image: 1 / (1 + t / 60 s), t = instrument time used from the start (focusing, stigmating
    and test images included); 0 otherwise.

S2  3-D surface: deliver, for the task's field, an image in which every pixel was in focus and the height of every
    pixel. Pass per pixel if the probe d50 at the WD you report for that pixel is <= the target resolution.
    Score = in-focus fraction x 1 / (1 + height RMS error / 100 nm) x 1 / (1 + t / 600 s); with the aBSD a team
    may also use shape-from-shading for the height map (it must calibrate the segment gains first).
"""
from __future__ import annotations

import math

import numpy as np

from .column import probe_diameters
from .microscope import GeminiSEM

S1_TASKS = {
    "S1-a": dict(eht_kv=15.0, target_nm=2.0, store=0),
    "S1-b": dict(eht_kv=5.0, target_nm=4.0, store=0),
    "S1-c": dict(eht_kv=15.0, target_nm=10.0, store=2),
}
S2_TASKS = {
    # depth of field (15 kV / 5 kV, 20 / 10 / 7 um aperture) is smaller than the relief of the field: it matters
    "S2-a": dict(eht_kv=15.0, target_nm=25.0, store=2, mag=40000.0, specimen="tin_balls"),   # 25 um, 12.2 nm px; DOF ~4/8/12 um, relief ~6-9 um
    "S2-b": dict(eht_kv=5.0, target_nm=15.0, store=2, mag=80000.0, specimen="tin_balls"),    # 12.5 um, 6.1 nm px; DOF ~2/4/6 um, relief ~2-7 um
    "S2-c": dict(eht_kv=15.0, target_nm=200.0, store=2, mag=5000.0, specimen="paper"),       # 201 um, 98 nm px; DOF ~33/65/93 um, relief ~70 um
    "S2-d": dict(eht_kv=5.0, target_nm=50.0, store=2, mag=20000.0, specimen="paper"),        # 50 um, 24.5 nm px; DOF ~7/13/19 um, relief ~60 um
}


def score_s1(sem: GeminiSEM, shot: dict, task: str, allow=False) -> dict:
    """Score the last acquisition of ``sem`` (``shot`` is what ``acquire`` returned) for an S1 task."""
    T = S1_TASKS[task]
    L = sem.truth(allow=allow)["last"]
    res = L["probe_d50_nm_median"]
    px = shot["pixel_size_nm"]
    clean, mat = np.asarray(L["clean"]), L["material"]
    au, c = clean[mat == 2], clean[mat == 0]
    cnr = (au.mean() - c.mean()) / math.sqrt(max(c.mean(), 1e-9)) if len(au) and len(c) else 0.0
    ok = dict(resolution=res <= T["target_nm"], sampling=T["target_nm"] / 3 <= px <= T["target_nm"] / 2,
              dose=cnr >= 5.0, eht=abs(shot["eht_kv"] - T["eht_kv"]) < 1e-6)
    passed = all(ok.values())
    return dict(task=task, passed=passed, checks=ok, resolution_nm=res, pixel_nm=px, cnr=cnr,
                dose_e_per_nm2=shot["dose_e_per_nm2"], time_s=sem.clock_s,
                score=(1 / (1 + sem.clock_s / 60.0)) if passed else 0.0)


def s2_truth_heights(sem: GeminiSEM, task: str):
    """Height (um) of every pixel of the task field at the present stage x, y (organisers / practice)."""
    T = S2_TASKS[task]
    w, h = [(1024, 768), (512, 384), (2048, 1536), (3072, 2304), (4096, 3072)][T["store"]]
    px_um = 1003.4e-3 / T["mag"] / w * 1e6
    xc = (sem.stage["x_mm"] - sem._specimen_origin[0]) * 1e3
    yc = (sem.stage["y_mm"] - sem._specimen_origin[1]) * 1e3
    return sem.specimen.render(xc, yc, px_um, w, h)["h"], px_um


def score_s2(sem: GeminiSEM, height_um: np.ndarray, focus_wd_mm: np.ndarray, task: str, allow=False) -> dict:
    """Score a height map (um, one value per pixel of the task field) and the WD (mm, as SmartSEM reports it)
    at which each pixel of the delivered image was recorded."""
    if sem.seed >= 1000 and not allow:
        raise PermissionError("practice seeds only")
    T = S2_TASKS[task]
    h_true, px_um = s2_truth_heights(sem, task)
    err = np.asarray(height_um, float) - h_true
    err -= np.nanmean(err)                                   # an overall height offset is not scored
    rms_nm = float(np.sqrt(np.nanmean(err ** 2)) * 1e3)
    # defocus of every pixel when it was recorded: (reported WD + hidden offset) - surface WD
    surf_wd = sem.stage_wd_mm() - h_true * 1e-3
    dfoc_m = (np.asarray(focus_wd_mm, float) + sem._focus_offset_mm - surf_wd) * 1e-3
    p = sem._probe()
    grid = np.linspace(np.nanmin(dfoc_m), np.nanmax(dfoc_m), 25)
    d = np.array([probe_diameters(p, g, sem._astig_m())["d50_m"] * 1e9 for g in grid])
    d_px = np.interp(dfoc_m, grid, d)
    frac = float(np.mean(d_px <= T["target_nm"]))
    score = frac / (1 + rms_nm / 100.0) / (1 + sem.clock_s / 600.0)
    return dict(task=task, in_focus_fraction=frac, height_rms_nm=rms_nm, time_s=sem.clock_s, score=score)
