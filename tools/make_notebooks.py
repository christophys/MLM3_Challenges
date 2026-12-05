"""Generates the example notebooks of every challenge (edit here, then run, then execute with nbconvert)."""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]


def nb_of(cells):
    nb = nbf.v4.new_notebook()
    nb.cells = [nbf.v4.new_markdown_cell(t.strip()) if k == "md" else nbf.v4.new_code_cell(t.strip()) for k, t in cells]
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    return nb


SETUP = r"""
import sys, json, time, math
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import warnings; warnings.filterwarnings("ignore", category=DeprecationWarning)
plt.rcParams["figure.dpi"] = 80

ROOT = Path.cwd()
while not (ROOT / "mlm3").is_dir():                # the repository root, from any challenge folder
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))
# EDMORE (emtwin, TEM twin, SEM twin): the folder in $EDMORE, or EDMORE / edmore next to this repository (see README)
"""

# ------------------------------------------------------------------------------------------------ Titan
TITAN_PART_A = {
    "L1": r"""
col.reset()
col.set_lens("c3_lens", 0.5)                       # a wide, nearly parallel beam over the grating
shots = [("nominal projection system", col.acquire(binning=8))]
col.set_lens("intermediate_lens", 0.85)            # hidden: changes magnification, rotation and focus
shots.append(("intermediate lens 0.85", col.acquire(binning=8)))
col.set_lens("intermediate_lens", 1.0)
col.set_deflector("image_deflector_upper", 0.3, 0.0)   # hidden: moves the image
shots.append(("image deflector upper x = 0.3", col.acquire(binning=8)))
col.set_deflector("image_deflector_upper", 0.0, 0.0)
col.set_lens("projector_lens_2", 1.05)             # hidden: the last lens
shots.append(("projector 2 at 1.05", col.acquire(binning=8)))
""",
    "L2": r"""
col.reset()
col.set_lens("c3_lens", 0.5)                       # hidden at L2: spreads the beam
shots = [("C3 0.5", col.acquire(binning=8))]
col.set_lens("objective_lens", 1.002)              # hidden: 0.2 % more objective excitation defocuses strongly
shots.append(("objective 1.002", col.acquire(binning=8)))
col.set_lens("objective_lens", 1.0)
col.set_deflector("beam_deflector_lower", 2.0, 0.0)   # hidden: shifts and tilts the beam at the specimen
shots.append(("beam deflector lower x = 2", col.acquire(binning=8)))
col.set_deflector("beam_deflector_lower", 0.0, 0.0)
col.set_lens("mini_condenser", 0.6)                # hidden: illumination angle and size
shots.append(("mini-condenser 0.6", col.acquire(binning=8)))
""",
    "L3": r"""
col.reset()
col.set_lens("c3_lens", 0.5)
shots = [("C3 0.5", col.acquire(binning=8))]
for c1 in (0.9, 1.1):                              # hidden at L3: C1 changes the current through the C2 aperture
    col.set_lens("c1_lens", c1)
    s = col.acquire(binning=8)
    print("C1 %.1f: beam current %.3f nA" % (c1, s["beam_current_A"] * 1e9))
    shots.append(("C1 %.1f" % c1, s))
col.set_lens("c1_lens", 1.0)
# hysteresis: the same command reached from above and from below gives different fields
col.set_lens("intermediate_lens", 1.05); col.set_lens("intermediate_lens", 1.0)
down = col.acquire(binning=2, exposure_s=0.02)
col.set_lens("intermediate_lens", 0.95); col.set_lens("intermediate_lens", 1.0)
up = col.acquire(binning=2, exposure_s=0.02)
shots.append(("intermediate 1.0 from below - from above",
              dict(up, image=up["image"].astype(float) - down["image"].astype(float))))
""",
}

GRATING = r"""
GRATING_M = 463e-9

def grating(img, px, pad=8):
    # strongest grating peak of the zero-padded power spectrum, refined by a parabola
    im = (img - img.mean()) * np.outer(np.hanning(img.shape[0]), np.hanning(img.shape[1]))
    n = img.shape[0] * pad
    P = np.abs(np.fft.fftshift(np.fft.fft2(im, s=(n, n))))**2
    c = n // 2; r = 3 * pad
    P[c-r:c+r+1, c-r:c+r+1] = 0
    j, i = np.unravel_index(np.argmax(P), P.shape)
    def vertex(a, b, d): return 0.5 * (a - d) / (a - 2 * b + d) if (a - 2 * b + d) != 0 else 0.0
    dj = vertex(P[j-1, i], P[j, i], P[j+1, i]); di = vertex(P[j, i-1], P[j, i], P[j, i+1])
    ky, kx = (j + dj - c) / (n * px), (i + di - c) / (n * px)
    return 1 / np.hypot(kx, ky), np.degrees(np.arctan2(-ky, kx))

def crop(img, half=256):
    c = img.shape[0] // 2
    return img[c-half:c+half, c-half:c+half].astype(float)

col.reset(); col.set_lens("c3_lens", 0.5)
print("%-22s %14s %12s" % ("intermediate lens", "magnification", "rotation"))
for e in (0.95, 1.0, 1.05):
    col.set_lens("intermediate_lens", e)
    s = col.acquire(binning=1, exposure_s=0.02)
    p, ang = grating(crop(s["image"]), s["pixel_size_m"])
    print("%-22.2f %14.0f %11.1f°" % (e, p / GRATING_M, ang % 90))
col.reset()
"""

TEM_TWIN = r"""
from autoscript_tem_microscope_client import TemMicroscopeClient
from autoscript_tem_microscope_client.structures import StagePosition
from autoscript_tem_microscope_client.enumerations import CameraType

try:
    m = TemMicroscopeClient(); m.connect("127.0.0.1", 7524)
    cfg = m.service.autoscript.server.configuration
    print(m.service.system.name, "-", json.loads(cfg.get_value("twin.instrument")).get("name"))
except Exception as ex:
    m = None
    print("No TEM twin on port 7524 (start EDMORE, or python -m tem_twin3 --headless):", ex)
"""

TEM_TWIN_START = r"""
if m is not None:
    cfg.get_value("twin.holder=in")                            # specimen holder through the airlock
    t0 = time.time()
    while m.vacuum.state != "Ready" and time.time() - t0 < 180:
        time.sleep(2)
    m.vacuum.column_valves.open()
    m.optics.unblank()
    cfg.get_value('twin.state={"drift": false}')
    print("vacuum", m.vacuum.state, "| examples:", ", ".join(json.loads(cfg.get_value("twin.mexamples"))))
"""

TEM_TWIN_SAMPLE = r"""
if m is not None:
    # the default specimen: Au nanoparticles on holey carbon (another one: cfg.get_value("twin.msample=<name>"))
    cfg.get_value("twin.sample=default")
    m.specimen.stage.absolute_move(StagePosition(x=0.5e-6, y=-0.3e-6))     # metres
    mags = list(m.optics.magnification.available_values)
    images = {}
    for nominal, intensity, defocus in ((20000, 0.75, 0.0), (1050000, 0.50, -60e-9)):
        m.optics.magnification.value = next(x for x in mags if x.nominal == nominal)
        m.optics.intensity = intensity                          # C2 excitation: spread or condense the beam
        m.optics.focusing.tem.defocus = defocus                 # about Scherzer focus at high magnification
        t0 = time.time()
        img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 1024, 0.2)
        images[m.optics.magnification.value.label] = img.data
        print("%-18s 1024 px image in %.1f s" % (m.optics.magnification.value.label, time.time() - t0))
    fig, ax = plt.subplots(1, 2, figsize=(10, 5))
    for a, (k, v) in zip(ax, images.items()):
        lo, hi = np.percentile(v, [1, 99]); a.imshow(v, cmap="gray", vmin=lo, vmax=hi); a.set_title("TEM twin, " + k); a.axis("off")
    plt.show()
"""

TEM_TWIN_FULLSIM = r"""
if m is not None:
    print(cfg.get_value("twin.fullsim?"))
    t0 = time.time()
    r = json.loads(cfg.get_value("twin.fullsim=tem,512"))        # takes minutes, not seconds
    full = np.load(r["image_npy"])
    print("full simulation: %.0f s, image %s, NeXus file %s" % (time.time() - t0, full.shape, r["file"]))
    print("applied from the twin:", {k: r["applied"][k] for k in ("objective_astigmatism_nm", "beam_tilt_mrad") if k in r["applied"]})
    plt.figure(figsize=(5, 5)); plt.imshow(full, cmap="gray"); plt.title("full simulation: MoS2 reference, 8 nm field"); plt.axis("off"); plt.show()
"""


def titan_notebook(level):
    hidden = {"L1": "the projection system (diffraction, intermediate, projector 1 and 2 lenses; image deflectors)",
              "L2": "the projection system, the objective, C3, the mini-condenser and the beam deflectors",
              "L3": "the whole column, with lens hysteresis"}[level]
    cells = [
        ("md", f"""
# Titan column, level {level[1]}: example

Hidden at this level: {hidden}. This notebook shows the two ways to drive the microscope that the challenge offers.

**Part A, the column oracle (free lens control):** set lens excitations and deflector currents one by one, take the
calibration specimen in or out, and record camera images; measure magnification and image rotation from the grating.
Your solution may use only these calls.

**Part B, the TEM twin in EDMORE (operator controls):** choose a specimen and a stage position, go to high
magnification, record images with the twin's fast model, and run a full simulation (emtwin ray tracing + abTEM
multislice), with the computation time it costs.
"""),
        ("code", SETUP + f"""
from mlm3.column_oracle import ColumnOracle
col = ColumnOracle("{level}", seed=3)                 # or: from mlm3.column_oracle.client import ColumnClient; col = ColumnClient()
print("hidden:", json.dumps(col.hidden_parameters()))
"""),
        ("md", "## Part A: the column, element by element\n\nThe public design: every element and its nominal position. "
               "The hidden column deviates from it."),
        ("code", r"""
hidden = {e["name"]: e["hidden"] for e in col.elements()}
for n, v in sorted(col.nominal().items(), key=lambda kv: kv[1]["z_mm"]):
    print("%-24s %-9s z = %7.1f mm   %s" % (n, v["kind"], v["z_mm"], "HIDDEN" if hidden.get(n) else ""))
"""),
        ("md", "Set a state of the microscope with the free lens controls and record an image for each state:"),
        ("code", TITAN_PART_A[level] + r"""
fig, ax = plt.subplots(1, len(shots), figsize=(4.2 * len(shots), 4.2))
for a, (t, s) in zip(np.atleast_1d(ax), shots):
    im = s["image"].astype(float)                                   # the whole camera (57 mm), binned 8x
    half = im.shape[0] / 2 * s["pixel_size_m"] * 1e3
    a.imshow(np.sign(im) * np.log1p(np.abs(im)), cmap="gray", extent=[-half, half, -half, half])
    a.set_title(t, fontsize=9); a.set_xlabel("camera x (mm)")
plt.tight_layout(); plt.show()
print("state:", json.dumps(col.state()["lens"]))
"""),
        ("md", "A measurement from the images: the grating period gives the magnification (463 nm on the specimen), "
               "its direction the image rotation (modulo 90°)."),
        ("code", GRATING),
        ("md", """
## Part B: the TEM twin in EDMORE

Connect to the twin's AutoScript port (start EDMORE first, or run `python -m tem_twin3 --headless` in EDMORE's
`vendor/talos-twin`). These cells are skipped when no twin is running.
"""),
        ("code", TEM_TWIN),
        ("code", TEM_TWIN_START),
        ("md", "Choose the specimen and the stage position, then image at 20 000x and at 1 050 000x with the twin's fast "
               "model (about 1-2.5 s per image):"),
        ("code", TEM_TWIN_SAMPLE),
        ("md", """
**Full simulation.** At high magnification you may want the full physics: emtwin traces rays through the Titan
column with the twin's present optical state (high tension, apertures, defocus, astigmatism, beam tilt), turns them
into a wave, abTEM propagates it through a reference specimen (a MoS2 layer, 8 nm field: the full simulation does not
use the twin's own specimen) and the result is written as a NeXus file. Expect about **60-80 s per image** on a
2-core machine; use it for a few reference images, not inside loops.
"""),
        ("code", TEM_TWIN_FULLSIM),
        ("md", f"""
## Submission

Estimate every hidden parameter with an uncertainty, say which are identifiable, and score on practice seeds
(`python -m mlm3.column_oracle.score submission.json`). The nominal design as a baseline:
"""),
        ("code", f"""
from mlm3.column_oracle.score import score, prior_sigma
truth = col.truth()                                   # practice seeds only
baseline = {{"level": "{level}", "seed": 3, "estimates": {{
    n: {{k: [col.public_nominal[n].get(k, 1.0 if k == "gain" else 0.0), prior_sigma(k, col.public_nominal[n])] for k in d}}
    for n, d in truth.items()}}}}
r = score(baseline, truth, col.public_nominal)
print("nominal design: score %.3f (accuracy %.3f, interval %.3f)" % (r["total"], r["accuracy"], r["interval"]))
"""),
    ]
    return nb_of(cells)


# ------------------------------------------------------------------------------------------------ SEM
SEM_TWIN = r"""
try:
    sys.path.insert(0, str(Path(EDMORE) / "vendor" / "sem-twin")) if EDMORE else None
    from sem_twin.client import Dispatch                    # EDMORE's drop-in SmartSEM client
    twin = Dispatch("CZ.EMApiCtrl.1", port=8300); twin.InitialiseRemoting()
    print("SEM twin:", twin.Get("AP_MANUALKV", 0), twin.Get("AP_IPROBE", 0))
except Exception as ex:
    twin = None
    print("No SEM twin on port 8300 (start EDMORE, or python -m sem_twin in vendor/sem-twin):", ex)
"""

SEM_TWIN_IMAGE = r"""
if twin is not None:
    Z_TOP = 47.3248e-3                  # calibrated stage Z of the specimen surface at WD 0 (EDMORE calibration)
    z = 41.5e-3                         # stage Z (max 41.92 mm): specimen at about WD 5.8 mm
    twin.MoveStage(STUB_X, 0.065, z, 0.0, 0.0, 0.0)               # metres; the stub of the specimen
    time.sleep(0.5); t0 = time.time()
    while twin.Get("DP_STAGE_IS", 0)[1] != "Idle" and time.time() - t0 < 60:
        time.sleep(0.3)
    twin.Set("AP_MANUALKV", 15000.0); twin.Set("AP_MAG", float(TWIN_MAG)); twin.Set("DP_IMAGE_STORE", "1024 * 768")
    twin.Set("AP_WD", Z_TOP - z)        # focus near the specimen first: autofocus only searches a narrow range
    twin.Execute("CMD_SCANRATE5"); twin.Execute("CMD_AUTO_FOCUS_FINE"); time.sleep(0.3)
    while twin.Get("DP_AUTO_FN_STATUS", 0)[1] != "Idle":
        time.sleep(0.3)
    twin.Execute("CMD_FREEZE_ALL"); time.sleep(1)
    out = str(Path.cwd() / "sem_twin_grab.tif")
    t0 = time.time(); twin.Grab(0, 0, 1024, 768, 0, out); twin.Execute("CMD_UNFREEZE_ALL")
    from PIL import Image
    im = np.array(Image.open(out))
    print("grabbed in %.1f s, WD %.3f mm, probe current %.2f nA" % (time.time() - t0, twin.Get("AP_WD", 0)[1] * 1e3,
                                                                  twin.Get("AP_IPROBE", 0)[1] * 1e9))
    plt.figure(figsize=(6, 4.5)); plt.imshow(im, cmap="gray"); plt.title("EDMORE SEM twin"); plt.axis("off"); plt.show()
"""


def sem_notebook(task):
    if task == "S1":
        body = [
            ("md", """
# GeminiSEM: an image of a given resolution, sampled and dosed right (example)

**Part A** uses the challenge harness: free lens control (condenser excitation and aperture set probe current and
probe size), focus and stigmation from images, Nyquist sampling and dose, and the score. **Part B** shows the same
operations on the SEM twin in EDMORE through the SmartSEM Remote API.
"""),
            ("code", SETUP + r"""
import os
EDMORE = os.environ.get("EDMORE")   # path of an EDMORE checkout, if sem_twin is not importable otherwise
from mlm3.sem import GeminiSEM, SEMCAL, probe_diameters
from mlm3.sem.score import score_s1, S1_TASKS
sem = GeminiSEM(task="S1", seed=3)
print(S1_TASKS)
"""),
            ("md", """
## Part A: probe current against probe size

The condenser excitation and the aperture trade probe current against probe size. The harness reports the current
(as a Faraday cup would); the probe size here comes from `truth()` (practice only): your tool has to judge it from
images.
"""),
            ("code", r"""
sem.set_eht(15.0)
rows = []
for ap in (1, 2, 0):
    sem.set_aperture(ap)
    c1, c2 = sem.col.branch(sem.eht_kv)                           # operating branch of the condenser
    for c in np.round(np.geomspace(c1, c2, 6), 2):
        sem.set_condenser(c)
        p = sem._probe()                                            # practice: the probe model behind the image
        rows.append((sem.state()["aperture_um"], c, sem.probe_current() * 1e9, probe_diameters(p)["d50_m"] * 1e9))
print("%8s %10s %12s %10s" % ("aperture", "condenser", "current nA", "d50 nm"))
for r in rows:
    print("%6.0f um %10.1f %12.3f %10.2f" % r)
"""),
            ("md", "Choose a setting, then **focus from images**: a through-focus series with a sharpness measure "
                   "(the WD read-back has a hidden offset)."),
            ("code", r"""
sem.set_aperture(0); sem.set_condenser(sem.col.branch(15.0)[1])   # 20 um aperture, strongest condenser of the branch
sem.set_scan(store=1, mag=300_000, scan_rate=8)
def sharpness(im):
    # specimen power at low-mid spatial frequencies over the white shot-noise floor at the highest ones
    im = im.astype(float); g = np.abs(np.fft.fft2((im - im.mean()) / im.mean()))**2
    k = np.hypot(np.fft.fftfreq(im.shape[0])[:, None], np.fft.fftfreq(im.shape[1])[None, :])
    return g[(k > 0.02) & (k < 0.2)].sum() / g[k > 0.4].sum()
def focus_series(wds):
    sh = []
    for wd in wds:
        sem.set_wd(wd); sh.append(sharpness(sem.acquire()["image"]))
    return wds[int(np.argmax(sh))], sh
wds = np.arange(4.985, 5.0151, 0.003)                      # coarse: 3 um steps at 300 kx
best, sh = focus_series(wds)
plt.figure(figsize=(5, 3)); plt.plot(wds, sh, "o-"); plt.axvline(best, ls="--"); plt.xlabel("WD (mm)"); plt.ylabel("sharpness"); plt.show()
sem.set_scan(store=1, mag=1_000_000, scan_rate=8)          # fine: 0.3 um steps at 1 Mx
best, _ = focus_series(best + np.arange(-0.0015, 0.00151, 0.0003))
sem.set_wd(best)
print("best WD %.4f mm; instrument time so far %.1f s" % (best, sem.clock_s))
"""),
            ("md", "**Stigmate** the same way (a small search over the two stigmators), then set the **sampling** "
                   "(pixel = target / 2.5) and the **dose** (dwell, line averaging) for task S1-a (2 nm at 15 kV):"),
            ("code", r"""
best_s, best_v = (0.0, 0.0), -1
for sx in (-1.0, -0.5, 0.0, 0.5, 1.0):
    for sy in (-1.0, -0.5, 0.0, 0.5, 1.0):
        sem.set_stigmator(sx, sy); v = sharpness(sem.acquire()["image"])
        if v > best_v: best_s, best_v = (sx, sy), v
sem.set_stigmator(*best_s)
target = S1_TASKS["S1-a"]["target_nm"]
w = SEMCAL["store_resolutions"][0][0]
mag = SEMCAL["reference_width_mm"] * 1e-3 / (w * target / 2.5 * 1e-9)       # pixel = target / 2.5
sem.set_scan(store=0, mag=mag, scan_rate=9)
shot = sem.acquire()
print("stigmators", best_s, "| pixel %.2f nm, dwell %.1f us, frame %.2f s, dose %.0f e/nm^2" % (
    shot["pixel_size_nm"], shot["dwell_s"] * 1e6, shot["frame_time_s"], shot["dose_e_per_nm2"]))
print(score_s1(sem, shot, "S1-a"))
plt.figure(figsize=(7, 5.2)); plt.imshow(shot["image"], cmap="gray"); plt.title("S1-a candidate"); plt.axis("off"); plt.show()
"""),
            ("md", """
This simple baseline gets close (about 2.7 nm against the 2 nm target, with a 0.3 µm focus grid and a coarse
stigmator grid): finer focus and stigmator searches, a better choice of condenser and aperture, and less instrument
time are what your tool has to add.

**Computation time** of the harness: about 1-2 s per 1024 × 768 frame of this flat specimen, plus about 0.5 s the
first time a new high tension / condenser combination is ray traced. The *instrument* time that the score counts is
`sem.clock_s` (frame times, stage moves, high-tension changes).

## Part B: the SEM twin in EDMORE

The same instrument through the SmartSEM Remote API: go to the Au-nanoparticle stub, set the beam, autofocus and grab
a frame. Skipped when no SEM twin is running.
"""),
            ("code", SEM_TWIN),
            ("code", "STUB_X, TWIN_MAG = 0.085, 50000          # Au nanoparticles on carbon\n" + SEM_TWIN_IMAGE),
        ]
    else:
        body = [
            ("md", """
# GeminiSEM: in focus everywhere on a 3-D surface (example)

**Part A** uses the challenge harness: the 3-D field and its height range, depth of field against aperture, a focus
stack with height from focus, the four segments of the annular backscatter detector and their gain calibration, and
the score. **Part B** shows the tin-ball stub of the SEM twin in EDMORE.
"""),
            ("code", SETUP + r"""
import os
EDMORE = os.environ.get("EDMORE")
from mlm3.sem import GeminiSEM, SEMCAL, probe_diameters
from mlm3.sem.score import score_s2, S2_TASKS, s2_truth_heights
sem = GeminiSEM(task="S2", seed=3)
T = S2_TASKS["S2-a"]; print(T)
sem.set_eht(T["eht_kv"]); sem.set_scan(store=T["store"], mag=T["mag"], scan_rate=7)
"""),
            ("md", "## Part A: the field, and what one focus setting gives"),
            ("code", r"""
t0 = time.time(); shot = sem.acquire(); dt = time.time() - t0
L = sem.truth()["last"]                                           # practice only
print("frame computed in %.1f s; heights %.2f ... %.2f um" % (dt, L["height_um"].min(), L["height_um"].max()))
p = sem._probe()
d = [probe_diameters(p, x)["d50_m"] * 1e9 for x in np.percentile(L["defocus_m"], [0, 50, 100])]
print("probe d50 at the lowest / median / highest point: %.0f / %.0f / %.0f nm (target %.0f nm)" % (*d, T["target_nm"]))
fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
ax[0].imshow(shot["image"], cmap="gray"); ax[0].set_title("InLens, one focus"); ax[0].axis("off")
im = ax[1].imshow(L["height_um"]); ax[1].set_title("height (truth, um)"); ax[1].axis("off"); plt.colorbar(im, ax=ax[1])
plt.show()
"""),
            ("md", "**Depth of field against aperture**: the range of defocus within the target resolution, and the "
                   "current you pay for it."),
            ("code", r"""
print("%8s %12s %14s" % ("aperture", "current nA", "DOF (um)"))
for ap in (0, 2, 1):
    sem.set_aperture(ap); p = sem._probe()
    dz = np.linspace(-20e-6, 20e-6, 81)
    ok = [probe_diameters(p, z)["d50_m"] * 1e9 <= T["target_nm"] for z in dz]
    print("%6.0f um %12.2f %14.1f" % (sem.state()["aperture_um"], sem.probe_current() * 1e9, np.sum(ok) * (dz[1] - dz[0]) * 1e6))
sem.set_aperture(0)
"""),
            ("md", "**Focus stack**: frames at several WDs; per pixel, the frame with the highest local sharpness gives "
                   "the image value and the WD, i.e. the height (WD of the stage plane minus WD of best focus)."),
            ("code", r"""
from scipy.ndimage import uniform_filter, laplace
wd_stage = sem.stage_wd_mm()
stack, wds = [], np.arange(wd_stage - 0.004, wd_stage + 0.0105, 0.0025)
t0 = time.time()
for wd in wds:
    sem.set_wd(wd); stack.append(sem.acquire()["image"].astype(float))
stack = np.array(stack)
sharp = np.array([uniform_filter(laplace(uniform_filter(s, 2))**2, 9) for s in stack])
k = np.argmax(sharp, axis=0)
fused = np.take_along_axis(stack, k[None], 0)[0]
wd_px = wds[k]                                                     # WD (as reported) of every pixel
height = (wd_stage - wd_px) * 1e3                                  # um
print("%d frames, %.0f s of computing, instrument time %.1f s" % (len(wds), time.time() - t0, sem.clock_s))
print(score_s2(sem, height, wd_px, "S2-a"))
fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
ax[0].imshow(fused, cmap="gray"); ax[0].set_title("all-in-focus (fused)"); ax[0].axis("off")
im = ax[1].imshow(height); ax[1].set_title("height from focus (um)"); ax[1].axis("off"); plt.colorbar(im, ax=ax[1]); plt.show()
"""),
            ("md", "**The annular 4-segment backscatter detector.** Each segment sees the surface from one azimuth; "
                   "their gains and offsets differ and are hidden. On a flat region all four should read the same: "
                   "the ratios calibrate the gains."),
            ("code", r"""
sem.set_detector("aBSD"); sem.set_wd(wd_stage)
seg = sem.acquire()["image"]
flat = (sem.truth()["last"]["material"] == 0)                       # practice: substrate pixels; your tool must find flat regions itself
means = np.array([seg[s][flat].mean() for s in "ABCD"])
gain_est = means / means.mean()
print("segment means on the flat substrate:", np.round(means, 1), "-> relative gains", np.round(gain_est, 3))
print("hidden gains (truth):", np.round(np.array(sem.truth()["bsd_gain"]) / np.mean(sem.truth()["bsd_gain"]), 3))
cal = {s: seg[s] / g for s, g in zip("ABCD", gain_est)}
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
ax[0].imshow(sum(cal.values()), cmap="gray"); ax[0].set_title("A+B+C+D (material)")
ax[1].imshow(cal["A"] + cal["D"] - cal["B"] - cal["C"], cmap="gray"); ax[1].set_title("x slope: A+D-B-C")
ax[2].imshow(cal["A"] + cal["B"] - cal["C"] - cal["D"], cmap="gray"); ax[2].set_title("y slope: A+B-C-D")
for a in ax: a.axis("off")
plt.show()
"""),
            ("md", """
The slope images integrate to a height map (shape-from-shading); combined with the focus heights they can beat
either alone. **Computation time** of the harness: 5-15 s per frame of the 3-D field (one convolution per
depth-of-field slice). The score counts the instrument time, `sem.clock_s`.

## Part B: the tin-ball stub of the SEM twin in EDMORE
"""),
            ("code", SEM_TWIN),
            ("code", "STUB_X, TWIN_MAG = 0.065, 2000           # tin balls on carbon\n" + SEM_TWIN_IMAGE),
        ]
    return nb_of(body)


if __name__ == "__main__":
    for lev in ("L1", "L2", "L3"):
        nbf.write(titan_notebook(lev), ROOT / f"titan_column_{lev}" / "example.ipynb")
    nbf.write(sem_notebook("S1"), ROOT / "sem_resolution_dose" / "example.ipynb")
    nbf.write(sem_notebook("S2"), ROOT / "sem_3d_surface" / "example.ipynb")
    print("written")
