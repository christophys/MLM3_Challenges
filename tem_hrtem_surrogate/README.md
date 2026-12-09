# Challenge 2.5: Fast physics-aware TEM sample simulation

ML in Microscopy Hackathon 3 (HU Berlin site) · Christoph Koch, Manish Kumar, Meng Zhao

**Motivation.** A digital twin is only useful for developing agentic workflows at high resolution if its
high-resolution images arrive quickly. EDMORE's TEM twin computes atoms only when the pixel is small enough. It then
runs multislice through every particle and crystal, which takes 7-45 s and several GB of memory per frame. Below that
it draws the specimen from fast mesoscale models in 1-5 s. A model that turns the fast image into the atomic one, even
if it is not perfect, makes the twin realistic and fast at every magnification.

**Task.** Write a function that computes a resolution-enhanced image from an image taken one magnification step
below the one where the twin starts to compute atoms.

```python
def enhance(image: np.ndarray, meta: dict) -> np.ndarray:
    """image: 1024 x 1024 input; returns the 1024 x 1024 prediction of the atomic-level image."""
```

* **Where the twin switches.** On the Titan 300 profile with 1024 × 1024 px frames (BM-Ceta 4k, binning 4):
  * **530 000×** (field 110.8 nm, pixel 0.108 nm) is the last magnification without atoms;
  * **660 000×** (field 89.5 nm, pixel 0.087 nm) is the first with them, using the twin's atom-based multislice.

  (At 410 000× and 2048 px the pixel is smaller, but the window is too large for the atom budget, so the twin stays
  at meso level.) The twin's own multislice computes these images. abTEM is used only by the twin's full simulation
  (`twin.fullsim`), which images a reference crystal and not the multiscale specimens.
* **Input** `image`: the 530 000× image of the specimen (relative intensity, vacuum = 1), with shot noise at
  200 electrons/Å^2.
* **Input** `meta`: `sample` (one of the 17 example specimens), stage `x_nm`, `y_nm`, `kv` 300, `cs_mm` 1.2,
  `defocus_nm` (Scherzer, −58 nm), `alpha_mrad`, `cc_mm`, `dE_eV`, `dose_e_per_A2`, `px_nm`, `field_nm`, and the target's
  `target_mag`, `target_field_nm`, `target_px_nm`, `target_n`.
* **Output:** the predicted noise-free 660 000× image, 1024 × 1024, centred on the same specimen point (the central
  80.8 % of the input field).
* **Training data:** pre-computed input/target pairs (NeXus NXem files, with the sample type and imaging conditions
  in the metadata) are on NOMAD: [https://nomad.physik.hu-berlin.de/projects/i_n2aBjSSZS7o2lFk0Q63A](https://nomad.physik.hu-berlin.de/projects/i_n2aBjSSZS7o2lFk0Q63A). The upload is still empty; the pairs will be
  there before the hackathon. Until then, or for more, generate them with `make_training_set.ipynb` (below).
* **Specimens:** all 17 example multiscale specimens of the twin (`twin.mexamples`). Particles, nanotubes, needles
  and prisms on holey and lacey carbon; a powder; a Si wedge with dislocations; ion-milled SrTiO3; a glued Si
  bicrystal; amorphous SiN and nanocrystalline carbon; a metallic glass; an HEA film; a Si3N4 ceramic; a steel with
  P segregation. **A model that covers only some of them scores lower:** every specimen counts with the same weight,
  and one that is not handled scores 0. A model can declare its coverage with `SUPPORTED_SAMPLES = [...]`.

**Option A (default) and option B (backup).** The pairs come from an object called `twin` with one call,
`twin.make_pair(sample, x_nm, y_nm, dose, seed)`:

* **option A**, `hrtem.source()` with EDMORE's TEM twin running (AutoScript, port 7524): the twin's camera images at
  530 000× (0.5 s) and 660 000× (10 s, nearly noise-free), at Scherzer focus, normalised to vacuum = 1 where the
  field has vacuum (`meta["normalised"]`). They carry what the real Titan adds: the projector rotation between the
  two magnifications, the BM-Ceta camera and the twin's alignment. The atomic level needs 4-6 GB in the twin.
* **option B**, `hrtem.source(prefer="harness")`, or automatically when no twin answers: the same multiscale engine
  in-process, noise-free target, no camera, no projector rotation.

**Score** (`python -m mlm3.hrtem your_solution.py`, option A by default, `--backend harness` for option B):
* **Resolution.** The Fourier ring correlation (FRC) of the prediction with the noise-free atomic image is
  computed, and the resolution is the first spatial frequency where the FRC (3-ring running mean) falls below 0.5.
* **Improvement.** It is measured against the input upsampled to the target grid (cubic, `hrtem.baseline`), as a
  fraction of what is possible up to the target's information limit (`k_max`, here the Nyquist frequency,
  5.7 nm⁻¹): `(k_solution − k_input) / (k_max − k_input)`, clipped to [−1, 1].
* **Total.** The score is the mean over the 17 specimens of the mean over their test positions; negative
  specimen means count as 0.
* **Test set.** The test routine draws, from a seed, reproducible random positions on every specimen: the centre
  of a random particle (3-80 nm) within 3 µm of the grid centre, or a random point with specimen in the field. The
  final evaluation uses a secret seed. The time of your function per image is reported next to the twin's
  multislice time.

**Files:**
* [example.ipynb](example.ipynb): an input/target pair, the FRC, the scoring, on option A (the TEM twin, default)
  or option B (in-process) with the same calls.
* [make_training_set.ipynb](make_training_set.ipynb) generates a training set of input/target pairs. It covers all
  17 examples, several specimen seeds and positions, defocus, tilt and dose, and writes them as NeXus NXem files with
  the sample type and imaging conditions in the metadata, ready for upload to NOMAD. The pre-computed set goes to
  the NOMAD upload above; `mlm3.hrtem_dataset.read_nxem(path)` reads one file.
* [baseline_solution.py](baseline_solution.py): cubic upsampling, which scores 0.
* `mlm3/hrtem.py`: the data generator (`make_pair`, `image`, `test_set`) and the test routine (`evaluate`, `main`).

```sh
python -m mlm3.hrtem tem_hrtem_surrogate/baseline_solution.py --positions 1 --samples Au_on_holey_carbon   # practice run
python -m mlm3.hrtem my_solution.py --seed 2026 --positions 2 --out result.json                            # all 17
```

**Training data.** `twin.make_pair(sample, x_nm, y_nm, dose, seed)` gives input, metadata and target for any
position, on either option. Option B (`hrtem.make_pair`, `hrtem.image(sample, x, y, mag)` for any magnification) uses
the twin's engine in-process, at 300 kV with Scherzer focus and no projector rotation; a pair takes 6-45 s. Option A
adds what a real session has: the projector rotation between magnifications, the camera and the alignment state. A
model that also handles those is welcome.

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
