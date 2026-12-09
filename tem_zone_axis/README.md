# Challenge 3.11: Autonomous nanoparticle search and zone-axis alignment

ML in Microscopy Hackathon 3 (HU Berlin site) · Christoph Koch, Manish Kumar, Meng Zhao

**Task.** Write an autonomous procedure for EDMORE's TEM twin that works only with vendor AutoScript calls and the
images the twin returns. For any of the twin's particle specimens it must:

1. find a particle (or crystal region) suitable for HRTEM;
2. find the eucentric height. The column starts with a hidden eucentric-height error, so the particle walks sideways
   when the stage tilts. Measure the height, or learn it along the way from how the particle walks;
3. tilt to the closest zone axis, in steps small enough that the particle never leaves the field of view. Expect
   mechanical backlash: a reversing tilt loses 0.02-0.08°, and a reversing x/y move 7-17 nm;
4. record HRTEM images of the particle at the zone axis into a folder.

The specimens are all of the twin's particle examples (`za.SAMPLES`):

- `Au_on_holey_carbon`
- `MgO_cubes_on_lacey`
- `MgO_small_cubes` (MgO cubes of at most 20 nm; the demo uses this one)
- `FeOx_core_shell`
- `nanotubes_on_lacey`
- `needles_on_holey`
- `Ag_nanoprisms`
- `MgO_Au_ZnO_powder`

Single crystals, films and polycrystals are not part of this challenge. The mode is TEM; STEM is welcome where its
frames are fast enough.

**Memory.** The twin computes each HRTEM frame at 660 kx with its own multislice, over a window enlarged by the
instrument's image rotation. That takes about 5.5 GB in the twin, more for large particles (Ag prisms of 60 nm, ZnO
needles, Au clusters). Use a machine with 16 GB, and start the twin with `TEM_TWIN_LEAN=1` so that its live page
never computes atoms in parallel. The small MgO cubes of the demo keep the frames fast (10-20 s).

**Interface.** A Python file with

```python
def run(microscope, sample: str, out_dir: str) -> dict:   # returns {"images": [paths of the HRTEM images], ...}
```

The test (`python -m mlm3.zone_axis your_solution.py`) prepares each specimen before calling `run`:
* the holder is in and the vacuum ready;
* the specimen is loaded and the column is misaligned with a hidden, seeded misalignment (`twin.randomize`),
  including the eucentric height;
* the stage starts at a random position within 2 µm of the grid centre, tilted 2-6° in alpha and 1-4° in beta.

**Score** per specimen, from the twin's ground truth:
* the crystalline object nearest the centre of a fresh camera frame must lie within a quarter of the field from the
  centre;
* misorientation θ: the angle between the beam and the nearest zone axis [uvw] with |u|, |v|, |w| ≤ 3 that the
  goniometer can reach;
* at least one HRTEM image must be written;
* `score = found × images × max(0, 1 − θ / 10 mrad) / (1 + wall time / 1800 s)`.

The total is the mean over the specimens. Also reported: the eucentric-height error at the start and at the
end, the tilts, and the zone axis reached.

**Files:**
* [example.ipynb](example.ipynb): the calls, the particle walk under tilt (from which the eucentric height follows),
  HRTEM at 660 000× and the scoring.
* [example_solution.py](example_solution.py): a skeleton that only saves an HRTEM image.
* `mlm3/zone_axis.py`: preparation, ground truth and the test routine.

```sh
python -m mlm3.zone_axis tem_zone_axis/example_solution.py --samples Au_on_holey_carbon   # practice
python -m mlm3.zone_axis my_solution.py --seed 2026                                        # all specimens
```

## Setting up

```sh
git clone https://github.com/christophys/MLM3_Challenges && cd MLM3_Challenges
git clone https://github.com/ben-mengz/EDMORE ../EDMORE      # or set $EDMORE
pip install -r requirements.txt
pip install ../EDMORE/vendor/talos-twin/wheels/*.whl         # AutoScript client for the TEM twin
playwright install chromium                                  # headless twin pages and the GUI bench
```

Everything runs on EDMORE's twins: the TEM twin with its multiscale specimens and free lens control, and the
GeminiSEM twin, all on EDMORE's main branch.
Start the TEM twin in the EDMORE app (TEM card → Open twin; AutoScript on port 7524), or without the app:
`python -m tem_twin3 --headless` in `EDMORE/vendor/talos-twin`. On a machine with 8 GB of memory, start it with
`TEM_TWIN_WAVE_CACHE=1`: an atomic-level frame needs 2-6 GB.

## TEM twin: the calls

All of these are vendor AutoScript calls (``m``: ``TemMicroscopeClient``), except the twin's ``twin.*`` configuration
calls, which stand for what you do at the real microscope's console (loading a specimen).

| Purpose | Call |
|---|---|
| connect | `m = TemMicroscopeClient(); m.connect("127.0.0.1", 7524)` |
| specimen holder in, vacuum, beam | `cfg.get_value("twin.holder=in")`; wait for `m.vacuum.state == "Ready"`; `m.vacuum.column_valves.open()`; `m.optics.unblank()` |
| choose a multiscale specimen | `json.loads(cfg.get_value("twin.mexamples"))` (17 names); `cfg.get_value("twin.msample=Au_on_holey_carbon")` |
| stage | `m.specimen.stage.absolute_move(StagePosition(x=1e-6, y=-2e-6))` (m); `StagePosition(a=math.radians(5))` (tilt alpha; beta `b`); `m.specimen.stage.position` |
| magnification | `mags = list(m.optics.magnification.available_values)`; `m.optics.magnification.value = next(v for v in mags if v.nominal == 660000)` |
| focus | `m.optics.focusing.tem.defocus = -60e-9` (m) |
| beam size | `m.optics.intensity` (C2), `m.optics.beam_diameter` (m) |
| image | `img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 1024, 0.5)`; `img.data`, `img.metadata.binary_result.pixel_size.x` |
| what the twin computed (practice) | `json.loads(cfg.get_value("twin.mtruth"))["last"]`: level of detail (`lod`), pixel, field, centre, objects in view |
| hidden misalignment (practice) | `cfg.get_value("twin.randomize=<seed>")`; `json.loads(cfg.get_value("twin.metrics"))` (eucentricZ_um, defocus_nm, ...) |

Computation time on a 2-core machine: a frame without atoms (meso level) takes 1-5 s. A frame with atoms (atomic
level, from 660 000× at 1024 px) takes 7-45 s and 2-6 GB of memory, depending on the specimen.
