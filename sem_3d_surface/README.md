# GeminiSEM: 3-D surfaces: all-in-focus height maps (S2) and 3-D models from tilt series (S3)

ML in Microscopy Hackathon 3 (HU Berlin site) · Christoph Koch, Manish Kumar, Meng Zhao

The challenge has two parts. **S2** asks for an image in focus everywhere and a height map from a top view.
**S3** asks for a full **3-D model** of fully 3-D specimens, from images at several stage tilts and rotations, high
tensions and detectors. S3 is new; see [below](#s3-a-3-d-model-from-tilt-series).

## S2: in focus everywhere, with the height map

Two 3-D specimens are available:

- `tin_balls` (the default): the SEM twin's tin-ball stub, with balls from 7 nm to 8 µm on carbon. Heights vary by
  6-9 µm over a 25 µm field.
- `paper`: handmade **silk paper**, a network of 10-14 µm silk filaments and thin fibrils crossing over each other in
  several layers above open pores, with about 60 µm of relief. The model gives images like the SEM gallery of
  The Paper Project, which shows 100 % silk handmade paper at 100×, 1000× and 2500×; see
  [paperproject.org/semgallery](https://paperproject.org/semgallery/semgallery4c.html) for the experimental images.
  Choose it with `GeminiSEM(task="S2", seed=..., specimen="paper")`.

Both specimens carry **fine surface structure at every magnification**, so an algorithm can judge focus on the
surface itself: striations along the filaments, sericin residues, grains on the tin and roughness down to about
10 nm.

Build a tool that acquires an image of a given field that is **in focus everywhere** at a target resolution, and
**keeps the focus information to recover the 3-D surface**: a height for every pixel.

Strategies include:

- focus stacking: frames at several working distances, each pixel taken from the frame where it is sharpest; its WD
  gives its height;
- dynamic focus per region;
- a smaller aperture for a larger depth of field, at the cost of less current and more time.

**Optional:** select the ZEISS annular **4-segment backscatter detector** (`set_detector("aBSD")`). Its four segments
see the surface from four directions, so their differences give the surface slopes (shape-from-shading). But each
segment has its own **hidden gain and offset**: calibrate them first (e.g. on a flat region, or by comparing segment
pairs), then combine shading and focus.

All tasks use 2048 × 1536 frames. The target resolution is about twice the pixel. Depth of field is given for the
20 / 10 / 7 µm apertures.

| Task | Specimen | High tension | Field | Pixel | Target resolution | Depth of field | Relief of the field |
|---|---|---|---|---|---|---|---|
| S2-a | tin balls | 15 kV | 25 µm (mag 40 000) | 12.2 nm | 25 nm | 4 / 8 / 12 µm | 6-9 µm |
| S2-b | tin balls | 5 kV | 12.5 µm (mag 80 000) | 6.1 nm | 15 nm | 2 / 4 / 6 µm | 2-7 µm |
| S2-c | silk paper | 15 kV | 201 µm (mag 5 000) | 98 nm | 200 nm | 33 / 65 / 93 µm | about 70 µm |
| S2-d | silk paper | 5 kV | 50 µm (mag 20 000) | 24.5 nm | 50 nm | 7 / 13 / 19 µm | about 60 µm |

**Depth of field is smaller than the structure.** At high magnification the depth of field within the target is
only 2-5 µm with the large aperture, while the field has 6-9 µm of relief (tin balls) or about 60 µm (paper).

- One frame covers the field only with the smallest aperture, and only on the tin balls. That costs 8 times less
  current, so a frame takes much longer for the same signal to noise.
- On the paper, even the smallest aperture is not enough.

Focus stacking, dynamic focus or a smaller aperture is therefore a real trade-off against time and dose. The example
notebook computes the depth of field by bisection over ±1 mm of defocus.

**Training data: collected on the (virtual) microscope.** Collecting the training data is part of this project.
Every specimen seed gives a different, reproducible sample. It covers a whole 12.7 mm stub, with structure from
millimetres down to about 10 nm, so any amount of training data can be acquired from the microscope:

- the harness generator `mlm3.sem.dataset.fields(n, specimen, seed, mags=...)` yields frames at random positions,
  magnifications and focus settings, each with its height and defocus per pixel (practice seeds);
- the SEM twin in EDMORE gives the same samples (the harness renders the twin's specimens) through the SmartSEM API,
  on its eight stubs (calibration grid, tin balls, gold on carbon, silk paper, and the 3-D specimens of S3) and
  specimen seeds.

The digital twin has been shown to respond to API calls as the physical microscope, so tools developed on it can be
moved to the real instrument.

**Deliverable:** the all-in-focus image, the WD (as SmartSEM reports it) at which every pixel was recorded, and a
height map (µm) of the field at the stage position the task gives.

**Score** (`mlm3.sem.score.score_s2(sem, height_um, focus_wd_mm, task)`): in-focus fraction (pixels whose probe d50 at
their WD is within the target) × 1 / (1 + height RMS error / 100 nm) × 1 / (1 + t / 600 s); an overall height offset is
not scored.

**Example notebook:** [example.ipynb](example.ipynb). Choose the specimen at the top of Part A and the stub of the
twin at the top of Part B. It shows:

- the 3-D field and the depth of field against aperture;
- a focus stack with height from focus;
- the four aBSD segments and their gain calibration;
- the score;
- training data from the microscope;
- the SEM twin in EDMORE.

## S3: a 3-D model from tilt series

**Goal: reconstruct the specimen in a region of interest as a 3-D model** (a triangle mesh, or a point cloud) that
opens in a standard 3-D viewer (MeshLab, Blender, ParaView, the Windows 3D Viewer, macOS Preview, or an online
viewer). Formats: **PLY** (ASCII or binary), **OBJ** or **STL**, in µm.

Four fully 3-D specimens, modelled after real SEM images (silica spheres at 50 000×, MgO cubes with their size
histograms, a polycrystalline fracture surface at 5 µm and 2 µm scale bars, raspberry-like particles at 500 nm):

| Task | Specimen | Region of interest | τ | What it is |
|---|---|---|---|---|
| S3-a | `spheres` | 2 µm | 15 nm | SiO2 spheres, 120-300 nm, in hexagonal domains with vacancies, a partial second layer in the hollows; 15 % have a gold core |
| S3-b | `cubes` | 25 µm | 150 nm | MgO cubes, 1-8 µm (lognormal), corner-truncated, flat or tumbled, piled; 8 % Cu2O |
| S3-c | `fracture` | 10 µm | 80 nm | fracture surface of polycrystalline Al2O3: grains of 1-4 µm, intergranular facets, cleaved and pulled-out grains, buried ZrO2 inclusions, ZrO2 particles on the facets |
| S3-d | `pollen` | 3 µm | 20 nm | polystyrene spheres, 0.5-0.9 µm, covered with ~50 nm silica bumps and 4 nm AuPd |

```python
sem = GeminiSEM(task="S3-c", seed=3)   # the stage starts at the centre of the region of interest, at 0° tilt
sem.roi_um                             # where that is on the stub (µm from the stub centre): 0.2-1 mm away
```

**The specimens are fully 3-D.** The beam is cast through the scene, so a tilted view shows the sides of the
spheres, cubes and grains, what hides behind them, and the larger range of depth along the tilted surface. Every
surface carries fine texture (roughness, grains) for judging focus, and it blurs out of focus like the rest: each
pixel is blurred at its own defocus.

**Stage tilt and rotation** (`move_stage(t_deg=..., r_deg=...)`, tilt −4 … 70°, 6°/s) pivot about the centre of the
stub surface, at stage (x0, y0) = starting stage position − `sem.roi_um`. The region of interest is 0.2-1 mm from
that pivot, so it moves sideways and changes working distance when you tilt. For a point (x, y) from the pivot at
height z (rotation 0, tilt T), the beam sees it at stage (x0 + x, y0 + y cos T − z sin T), and it rises by
y sin T + z cos T towards the gun: re-centre and re-focus after every tilt. Tilt and rotation can be combined with the 4-segment aBSD.

**Contrast and the high tension.** The images come from the same signal models as the twin's:

- InLens (SE1): secant law of the local tilt, edge brightening, material yield;
- SE2 (Everhart-Thornley): SE2 from backscattered electrons, shadowing towards the detector;
- aBSD: backscatter yield η(Z) (Reuter), tilt law of Arnal et al.; each segment sees the surface from its azimuth,
  with shadowing; the segments have hidden gains and offsets.

The **information depth of backscattered electrons grows with the high tension** (0.15 × the Kanaya-Okayama range per
layer). At 1 kV the image shows the surface and its coating; at 15-20 kV gold cores in the silica spheres and the
ZrO2 inclusions under the alumina show through (Boughorbel et al. 2012). Low kV, on the other hand, gives a larger
probe. Both can be used: low kV for the surface, high kV for what lies below it.

**Score** (`mlm3.sem.score.score_s3(sem, "model.ply", task)`): the model is compared with the true surface, sampled as
it is seen from tilts 0, 30 and 60° at eight rotations. Coordinates: µm, x and y along the stage axes at zero tilt and
rotation, relative to the centre of the region of interest; z up. The overall position is not scored: the best
translation is found first. Then

- precision P = fraction of the model within τ of the true surface,
- recall R = fraction of the true surface within τ of the model,
- F = 2PR / (P + R), and **score = F × 1 / (1 + t / 1800 s)**, t the instrument time.

A height map from a top view (S2's method) reaches only part of the recall, because it misses the sides and what lies
under overhangs (spheres, tumbled cubes, pulled-out grains). Tilt series recover them.
`mlm3.sem.score.heightmap_mesh(height_um, pixel_um, "model.ply")` turns a height map into a mesh.

**Methods** that transfer to the real GeminiSEM 500 once the twin is calibrated to it:

- stereo pairs and tilt series: stereophotogrammetry (Tondare et al. 2017), multi-view stereo, structure from motion;
- shape from shading with the four aBSD segments (Reimer, Böngeler & Desai 1987; Paluszyński & Słówko 2005), with
  the segment gains calibrated, for example at known stage tilts on a flat region;
- depth from focus (S2), which fixes the absolute heights;
- learned reconstruction trained on data collected from the twin (any number of seeds and views, with truth);
  neural fields have been used for 3-D SEM (NFH-SEM, arXiv 2508.04728).

**Literature on the image model** (the twin's `sem_twin/scene3d.py`):

- H. Seiler, J. Appl. Phys. 54, R1 (1983): secondary electron emission; secant law.
- L. Reimer, *Image Formation in Low-Voltage Scanning Electron Microscopy*, SPIE (1993); L. Reimer, *Scanning
  Electron Microscopy*, Springer (1998).
- F. Arnal, P. Verdier, P.-D. Vincensini, C. R. Acad. Sci. Paris 268, 1526 (1969): backscatter coefficient against
  tilt.
- K. Kanaya, S. Okayama, J. Phys. D 5, 43 (1972): electron range.
- J. I. Goldstein et al., *Scanning Electron Microscopy and X-Ray Microanalysis*, 4th ed., Springer (2018):
  information depth of BSE and SE.
- F. Boughorbel, X. Zhuge, P. Potocek, B. Lich, Microsc. Microanal. 18 (S2), 560 (2012): depth from the variation of
  the landing energy.
- L. Reimer, R. Böngeler, V. Desai, Scanning Microsc. 1, 963 (1987): shape from shading with several detectors;
  J. Paluszyński, W. Słówko, Vacuum 78, 533 (2005).
- P. Cizmar, A. E. Vladár, B. Ming, M. T. Postek, Scanning 30, 381 (2008): ARTIMAGEN; P. Cizmar, C. G. Frase,
  H. Bosse (2013): fast 3-D SEM simulation.
- J. S. Villarrubia, V. N. Tondare, A. E. Vladár, Proc. SPIE 9778, 977809 (2016): virtual rough samples.
- L. van Kessel, C. W. Hagen, SoftwareX 12, 100605 (2020): Nebula, GPU Monte Carlo (for calibrating the yields).
- V. N. Tondare, J. S. Villarrubia, A. E. Vladár, Microsc. Microanal. 23, 967 (2017): 3-D from SEM
  stereophotogrammetry.

**Training data** come from the microscope as in S2: every seed is another sample, and the harness gives the true
surface point and normal seen by every pixel (`truth()["last"]["world_um"]`, practice seeds). The same specimens are
on the second row of stubs of the SEM twin in EDMORE.

**Example notebook:** [example_3d_model.ipynb](example_3d_model.ipynb). It shows:

- the region at 0°, 30° and 60° tilt, re-centred and re-focused after the tilt;
- the surface sensitivity at 1 and 20 kV;
- the four aBSD segments and a shape-from-shading height map;
- the model as a mesh (PLY), viewed in 3-D and scored;
- the same specimen, tilted, on the SEM twin in EDMORE.

## Setting up

```sh
git clone https://github.com/christophys/MLM3_Challenges && cd MLM3_Challenges
pip install -r requirements.txt
```

Everything runs on **EDMORE** (https://github.com/ben-mengz/EDMORE), the Microscopy Hackathon 3 desktop app:
the harnesses import its emtwin (`vendor/emtwin`), its TEM twin with the hidden column (`vendor/talos-twin`) and
its SEM twin with the emtwin column (`vendor/sem-twin`). Use EDMORE's main branch (the hackathon release v0.4.1).
Task S3 and the fully 3-D specimens need the SEM twin's `scene3d.py`, which comes with
[EDMORE PR #8](https://github.com/ben-mengz/EDMORE/pull/8); until it is merged, check out its branch:

```sh
git clone https://github.com/ben-mengz/EDMORE
export EDMORE=$PWD/EDMORE                 # or keep EDMORE next to this repository
git -C EDMORE checkout sem-3d-specimens   # for task S3, until EDMORE PR #8 is merged
```

Part B of the notebook uses the SEM twin in EDMORE (SEM card → Open twin; SmartSEM EM API on port 8300), or
`python -m sem_twin` in EDMORE's `vendor/sem-twin` folder.

## The harness: free lens control and SmartSEM-like controls (what your solution may call)

```python
from mlm3.sem import GeminiSEM
sem = GeminiSEM(task="S2", seed=3)         # practice seeds < 1000; the evaluation uses secret seeds
```

| Call | Arguments | Effect / returns |
|---|---|---|
| `set_eht(kv)` | 0.02-30 kV | acceleration voltage; 3.7 s |
| `set_aperture(index)` | 0-6 | aperture strip (`DP_APERTURE`): 20, 7, 10, 15, 30, 60, 120 µm |
| `set_high_current(on)` | bool | high-current mode: current × 4, larger source image |
| `set_condenser(excitation)` | 0.3-30 | **free lens control** (the SEM twin's `AP_TWIN_CONDENSER`; 1.0 = 20 mT at 30 kV). Sets current, convergence angle and source demagnification together. On the operating branch (`sem.col.branch(kv)`, about 5-14) a stronger condenser gives a smaller current and probe; below it the condenser forms a crossover near the aperture and the objective bore cuts the beam |
| `set_objective(excitation)` | relative | **free lens control.** Objective excitation (1 = focus at WD 5 mm for this beam; about −11 mm of focus per unit) |
| `set_wd(wd_mm)` / `get_wd()` | mm | focus on a working distance, as SmartSEM `AP_WD` does (the read-back has a small hidden offset: focus from images) |
| `set_stigmator(x_pct, y_pct)` | −100…100 | stigmators (`AP_STIG_X/_Y`) |
| `move_stage(x_mm, y_mm, z_mm, t_deg, r_deg)` | mm, deg | stage; the specimen covers the stub around (65, 65) mm; WD of the stage plane = 1.099 × (47.32 − z). Tilt −4 … 70° about the stage x axis and rotation about the stub normal (task S3) pivot about the centre of the stub surface (the specimen origin); 6°/s |
| `set_scan(store, mag, scan_rate, line_avg)` | store 0-4, mag 1137-1.76e7, rate 0-15 | stores 1024×768, 512×384, 2048×1536, 3072×2304, 4096×3072; field width = 1003.4 mm / mag; dwell 62 ns … 1.64 ms |
| `set_detector(name)` | `InLens`, `SE2`, `aBSD` | InLens: secondary electrons (material, edges); SE2: Everhart-Thornley (topography); aBSD: annular backscatter detector with four segments A-D (azimuths 45°, 135°, 225°, 315°) |
| `acquire()` | | one frame: `image` (detected electrons per pixel; for aBSD a dict of four images), `pixel_size_nm`, `dwell_s`, `frame_time_s`, `probe_current_A`, `dose_e_per_nm2`, `wd_mm`, `clock_s` |
| `probe_current()` | | probe current (A), as a Faraday cup measures it |
| `scan_info()`, `state()` | | field width, pixel size, dwell, frame time; every setting, instrument clock, dose |
| `truth()` | | practice seeds only: focus offset, residual astigmatism, aBSD gains and offsets, and for the last image the noise-free image, height and defocus of every pixel, probe d50; on 3-D scenes also the specimen point (`world_um`) and surface normal seen by every pixel |

The instrument clock (`sem.clock_s`) counts frame times, stage moves, high-tension and detector changes: it is part
of the score. Every frame also adds to the electron dose on the specimen.

## The microscope model

The probe-forming column is the SEM twin's own: EDMORE's emtwin ray tracing of the ZEISS GeminiSEM 500 (Schottky
source, condenser, aperture strip, beam booster at +8 kV below 20 kV retarding in the gap below the pole piece, Gemini
objective; EDMORE `vendor/sem-twin/instruments/geminisem_500_column.yaml`, `sem_twin/emtwin_column.py`). For every
high tension, condenser excitation, aperture and WD it gives the convergence angle, the source demagnification and the
probe's Cs and Cc. The harness's probes are those of the SEM twin (`sem.TwinColumn({...})` over the SmartSEM API).
emtwin's numbers are scaled to the real GeminiSEM 500 (EDMORE
`vendor/sem-twin/instruments/geminisem_500_calibration.yaml`, measured on 3 Dec 2026):

| Calibrated | Value | From |
|---|---|---|
| convergence semi-angle, 20 µm aperture, 20 kV, WD 5 mm, reference condenser | 7.46 mrad (emtwin angles × 0.80) | through-focus blur growth |
| source image | scaled so that the best probe at 15 kV is 0.6 nm (data sheet) | resolution specification |
| probe current scale | SmartSEM `AP_IPROBE` at the reference setting: 3.70 nA (1 kV) … 10.6 nA (20 kV) | `AP_IPROBE` table, detector calibration |
| Cs, Cc at WD 5 mm, 15 kV | 1.3 mm, 1.6 mm (profile values; emtwin gives the dependence on kV, condenser, WD) | instrument profile |
| field width | 1003.4 mm / magnification | `AP_WIDTH × AP_MAG` over 24 magnifications |
| pixel dwell, line overhead | 62 ns … 1.64 ms over scan rates 0-15 | frame times |
| detected electrons per incident electron | InLens 0.00264 (SE2 0.0018 and aBSD 0.06 are estimates) | noise of frame pairs |
| WD against stage z | dWD/dz = −1.099, WD 0 at z = 47.32 mm | three heights |
| stage | 0.97 s + distance / 7.93 mm/s | moves |
| high-tension change | 3.7 s | |
| stigmator | line-focus separation 0.54 / 0.79 µm per %; residual astigmatism at start 0.33 / 0.85 µm | through-focus series |
| drift | random 8.2 nm/s^½, steady −0.19 / −0.23 nm/s | 18 frames over 170 s |

The best probes the model reaches (d50, diameter with half the current): 0.47 nm at 30 kV, 0.57 nm at 15 kV,
0.8 nm at 5 kV, 1.2 nm at 2 kV, 1.4 nm at 1 kV (data sheet 1.1 nm). On the condenser's operating branch (about 5-14,
`sem.col.branch(kv)`) a stronger condenser gives a smaller current and a smaller probe.

Probe intensity: wave optics (aperture, defocus, Cs, two-fold astigmatism) with the chromatic defocus spread (0.6 eV)
and the Gaussian source image; geometric optics when the probe is far out of focus. Images: the probe convolved with
the specimen at the defocus of every pixel (the specimen surface is 3-D), sampled at the pixel centres with drift,
and shot noise.

### Challenge harness and SEM twin: what is the same, what differs

The harness (`mlm3.sem.GeminiSEM`) and EDMORE's SEM twin (`python -m sem_twin`, SmartSEM Remote API on port 8300)
share three things:

- **The specimens.** The harness renders the twin's specimen models (`sem_twin/specimen.py`: calibration grid, tin
  balls, gold on carbon, silk paper; `sem_twin/scene3d.py`: the fully 3-D spheres, cubes, fracture surface and
  pollen-like particles, and every tilted or rotated view). The same seed gives the same sample, and the harness
  specimen coordinates map to the twin's stage: stub centre plus (stage − hidden specimen origin).
- **The contrast model.** Secondary-electron yield, edge effect and interaction range follow `sem_twin/imaging.py`.
  `shot["display"]` is the frame as SmartSEM, and the twin, show it at brightness = contrast = 50 %. `shot["image"]`
  is the detected electron count.
- **The probe-forming column.** Both use emtwin's GeminiSEM ray tracing, calibrated as above.

The same place therefore looks the same in both. The twin's image is rotated by its calibrated scan rotation
(about 171°) and shifted by its stage error (a few µm).

They differ in purpose:

| | Challenge harness | SEM twin |
|---|---|---|
| Purpose | scored tasks: hidden truth per seed, an instrument clock, dose bookkeeping | a stand-in for the real microscope: the same SmartSEM API, a live page, MCP tools |
| Control | free lens control (condenser excitation, objective), plus SmartSEM-like operator controls | only what SmartSEM offers (AP_/DP_ parameters, CMD_ commands, Grab, MoveStage) |
| Focus | every pixel blurred by the wave-optical probe at its own defocus (depth of field on a 3-D surface) | one Gaussian point-spread function per frame (per band when the stage is tilted), from the probe size and the defocus at the field centre |
| Hidden per seed | WD read-back offset, astigmatism, drift, specimen origin, aBSD gains | misalignments, stage error and backlash, drift, specimen seed |
| Speed | 1-30 s per frame (3-D fields at 2048 px) | live (a few frames per second) |
| Detectors | InLens, SE2, 4-segment aBSD | InLens, SE2, ESB, AsB, STEM |

Develop and score on the harness. Use the twin to move a tool to the real instrument: it answers the SmartSEM API
calls as the physical GeminiSEM 500 does (calibrated on 3 Dec 2026, see above).

## The SEM twin in EDMORE: specimens, stage, auto functions

The same instrument as an operator sees it, scripted through ZEISS's SmartSEM Remote API (EDMORE `vendor/sem-twin`,
EM API on port 8300). Its holder carries eight 12.7 mm stubs in two rows (stage x / y in mm):

| y = 65 mm | x = 45: Si calibration grid | x = 65: tin balls on carbon | x = 85: Au nanoparticles on carbon | x = 105: silk paper |
|---|---|---|---|---|
| **y = 45 mm (fully 3-D)** | **x = 45: SiO2 spheres** (some Au cores) | **x = 65: MgO / Cu2O cubes** | **x = 85: Al2O3 fracture surface** | **x = 105: pollen-like particles** |

Stage tilt (−4 … 70°) and rotation pivot about the centre of the stub surface. Use the twin to try strategies in an
operator's setting; the challenge is scored on the harness above.

```python
from sem_twin.client import Dispatch          # on the real GeminiSEM PC: win32com.client.Dispatch
sem = Dispatch("CZ.EMApiCtrl.1", port=8300); sem.InitialiseRemoting()
```

| What | Call |
|---|---|
| Read / set a parameter | `sem.Get("AP_MAG", 0)` → `(code, value)`; `sem.Set("AP_WD", "0.005")` (SI units) |
| Specimen stub and position | `sem.MoveStage(x, y, z, tilt, rotation, 0.0)` (m, deg; stubs as in the table above; z at most 41.92 mm), poll `sem.Get("DP_STAGE_IS", 0)` until `Idle`; `sem.GetStagePosition()`. The specimen sits at WD ≈ 47.32 mm − z: set `AP_WD` there before an autofocus, which only searches a narrow range |
| Beam | `AP_MANUALKV` (V), `DP_APERTURE` (index), `AP_IPROBE` (A), `DP_HIGH_CURRENT` |
| Imaging | `AP_MAG`, `AP_WD`, `AP_STIG_X/_Y`, `DP_DETECTOR_TYPE` (InLens, SE2, ESB), `DP_IMAGE_STORE`, `sem.Execute("CMD_SCANRATE5")` |
| Image | `sem.Execute("CMD_FREEZE_ALL")`, then `sem.Grab(0, 0, 1024, 768, 0, "file.tif")`, `CMD_UNFREEZE_ALL` |
| Auto functions | `CMD_AUTO_FOCUS_FINE`, `CMD_AUTO_STIG`, `CMD_FOCUS_STIG`; poll `DP_AUTO_FN_STATUS` |
| Twin only | `sem.TwinTruth()` (true WD and defocus, astigmatism, probe size), `sem.TwinRandomize(seed)` |

MCP server (port 8001 in EDMORE): `microscope_status`, `smartsem_get`, `list_parameters`, `acquire_image`,
`set_beam`, `set_imaging`, `move_stage`, `auto_function`, `align`, `smartsem_set`, `smartsem_execute`, `ground_truth`,
`column_physics`, `new_misalignment`, `go_to_stub`.

**Computation time:** the harness forms a 1024 × 768 image of a flat specimen in 1-2 s; a 3-D field needs one
convolution per depth-of-field slice and takes 5-15 s (2-core cloud machine). The first image of a new high tension
or condenser setting adds about 0.5 s of ray tracing. The SEM twin answers a frame in about a second.
