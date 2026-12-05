# GeminiSEM: in focus everywhere on a 3-D surface, with the height map

ML in Microscopy Hackathon 3 (HU Berlin site) · Christoph Koch, Manish Kumar, Meng Zhao

The specimen is a tilted, undulating silicon surface with tin spheres (0.05-4 µm radius) and small gold islands:
heights vary by several micrometres over a 50 µm field, more than the depth of field. Build a tool that acquires an
image of a given field that is **in focus everywhere** at a target resolution, and **keeps the focus information to
recover the 3-D surface**: a height for every pixel.

Strategies include focus stacking (frames at several working distances, each pixel taken from the frame where it is
sharpest; its WD gives its height), dynamic focus per region, or a smaller aperture for a larger depth of field (less
current, more time). **Optional:** select the ZEISS annular **4-segment backscatter detector** (`set_detector("aBSD")`).
Its four segments see the surface from four directions, so their differences give the surface slopes
(shape-from-shading), but each segment has its own **hidden gain and offset**: calibrate them first (e.g. on a flat
region, or by comparing segment pairs), then combine shading and focus.

| Task | High tension | Field | Pixel | Target resolution |
|---|---|---|---|---|
| S2-a | 15 kV | 50 µm (mag 20 000, 512 × 384) | 98 nm | 100 nm |
| S2-b | 5 kV | 25 µm (mag 40 000, 1024 × 768) | 24.5 nm | 50 nm |

**Deliverable:** the all-in-focus image, the WD (as SmartSEM reports it) at which every pixel was recorded, and a
height map (µm) of the field at the stage position the task gives.

**Score** (`mlm3.sem.score.score_s2(sem, height_um, focus_wd_mm, task)`): in-focus fraction (pixels whose probe d50 at
their WD is within the target) × 1 / (1 + height RMS error / 100 nm) × 1 / (1 + t / 600 s); an overall height offset is
not scored.

**Example notebook:** [example.ipynb](example.ipynb): the 3-D field, depth of field against aperture, a focus stack
with height from focus, the four aBSD segments and their gain calibration, the score; then the SEM twin in EDMORE.

## Setting up

```sh
git clone https://github.com/christophys/MLM3_Challenges && cd MLM3_Challenges
pip install -r requirements.txt
```

Everything runs on **EDMORE** (https://github.com/ben-mengz/EDMORE), the Microscopy Hackathon 3 desktop app:
the harnesses import its emtwin (`vendor/emtwin`), its TEM twin with the hidden column (`vendor/talos-twin`) and
its SEM twin with the emtwin column (`vendor/sem-twin`). Until the emtwin pull request (#3) is merged into EDMORE's
main branch, use the branch `challenge-column-reverse-engineering`:

```sh
git clone -b challenge-column-reverse-engineering https://github.com/ben-mengz/EDMORE
export EDMORE=$PWD/EDMORE                 # or keep EDMORE next to this repository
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
| `move_stage(x_mm, y_mm, z_mm)` | mm | stage; the specimen covers the stub around (65, 65) mm; WD of the stage plane = 1.099 × (47.32 − z) |
| `set_scan(store, mag, scan_rate, line_avg)` | store 0-4, mag 1137-1.76e7, rate 0-15 | stores 1024×768, 512×384, 2048×1536, 3072×2304, 4096×3072; field width = 1003.4 mm / mag; dwell 62 ns … 1.64 ms |
| `set_detector(name)` | `InLens`, `SE2`, `aBSD` | InLens: secondary electrons (material, edges); SE2: Everhart-Thornley (topography); aBSD: annular backscatter detector with four segments A-D (azimuths 45°, 135°, 225°, 315°) |
| `acquire()` | | one frame: `image` (detected electrons per pixel; for aBSD a dict of four images), `pixel_size_nm`, `dwell_s`, `frame_time_s`, `probe_current_A`, `dose_e_per_nm2`, `wd_mm`, `clock_s` |
| `probe_current()` | | probe current (A), as a Faraday cup measures it |
| `scan_info()`, `state()` | | field width, pixel size, dwell, frame time; every setting, instrument clock, dose |
| `truth()` | | practice seeds only: focus offset, residual astigmatism, aBSD gains and offsets, and for the last image the noise-free image, height and defocus of every pixel, probe d50 |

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

## The SEM twin in EDMORE: specimens, stage, auto functions

The same instrument as an operator sees it, scripted through ZEISS's SmartSEM Remote API (EDMORE `vendor/sem-twin`,
EM API on port 8300). It has a three-stub holder: Si calibration grid (x = 45 mm), tin balls on carbon (x = 65 mm),
Au nanoparticles on carbon (x = 85 mm). Use it to try strategies in an operator's setting; the challenge is scored on
the harness above.

```python
from sem_twin.client import Dispatch          # on the real GeminiSEM PC: win32com.client.Dispatch
sem = Dispatch("CZ.EMApiCtrl.1", port=8300); sem.InitialiseRemoting()
```

| What | Call |
|---|---|
| Read / set a parameter | `sem.Get("AP_MAG", 0)` → `(code, value)`; `sem.Set("AP_WD", "0.005")` (SI units) |
| Specimen stub and position | `sem.MoveStage(0.085, 0.065, z, 0.0, 0.0, 0.0)` (m, deg; stubs at x = 45 / 65 / 85 mm: calibration grid, tin balls, Au on carbon; z at most 41.92 mm), poll `sem.Get("DP_STAGE_IS", 0)` until `Idle`; `sem.GetStagePosition()`. The specimen sits at WD ≈ 47.32 mm − z: set `AP_WD` there before an autofocus, which only searches a narrow range |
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
