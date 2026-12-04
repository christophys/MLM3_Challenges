# MLM3 Challenges: digital-twin microscope challenges

ML in Microscopy Hackathon 3 (HU Berlin site) · Christoph Koch, Manish Kumar, Meng Zhao

These challenges let you control electron microscopes that exist only as software: a Thermo Fisher **Titan 300**
TEM and a ZEISS **GeminiSEM 500**. Each challenge folder has:

- a README describing every function you may call;
- an executed `example.ipynb` that drives the instrument to a chosen state and records an image;
- a scoring function.

## The challenges

| Folder | Instrument | Goal |
|---|---|---|
| [titan_column_L1](titan_column_L1/) | Titan 300 TEM column with hidden as-built geometry | **Level 1:** find the positions, field widths and gains of the diffraction, intermediate and projector lenses and the image deflectors (18 parameters) from camera images |
| [titan_column_L2](titan_column_L2/) | ditto | **Level 2:** adds the objective, C3, mini-condenser and beam deflectors (33 parameters) |
| [titan_column_L3](titan_column_L3/) | ditto | **Level 3:** the whole column, including C1, C2, the C2 aperture, the gun deflector and lens hysteresis (52 parameters); some of these are not identifiable, and saying so is part of the answer |
| [sem_resolution_dose](sem_resolution_dose/) | GeminiSEM 500 | Acquire one image at a target resolution automatically. The tool chooses aperture and condenser (probe current against probe size), focuses and stigmates from images, samples at Nyquist and uses just enough dose |
| [sem_3d_surface](sem_3d_surface/) | GeminiSEM 500 | Acquire an image that is **in focus everywhere** on a 3-D surface and keep the focus information as a **height map**. Optionally use the 4-segment backscatter detector after calibrating its hidden segment gains |

## The software behind them

**EDMORE** ([ben-mengz/EDMORE](https://github.com/ben-mengz/EDMORE)) is the Microscopy Hackathon 3 desktop app. It
connects to real microscopes and to their digital twins through the vendors' own remote APIs. The same script
therefore runs on the twin and, later, on the instrument.

- **TEM twin** (Titan 300, EDMORE `vendor/talos-twin`):
  - Speaks Thermo Fisher **AutoScript** on port 7524: optics, stage, vacuum, cameras.
  - Offers a library of specimens (`twin.mexamples`) and a stage you can drive across them.
  - Images are fast at any magnification: about 1-3 s for 1024 px.
  - On request, a **full simulation** traces rays through the column with emtwin, turns them into a wave and
    propagates it through the specimen with abTEM. It takes about 60-80 s per image.
- **SEM twin** (GeminiSEM 500, EDMORE `vendor/sem-twin`):
  - Speaks the ZEISS **SmartSEM Remote API** (`CZ.EMApiCtrl.1`) on port 8300.
  - The holder carries three stubs: a calibration grid, tin balls and Au on carbon.
  - It has InLens, SE2, ESB/AsB and STEM detectors, autofocus and autostigmation.
  - Its calibration comes from a physical GeminiSEM 500 (3 Dec 2026): field width, probe currents, scan timing,
    stage and detector gain.
- **emtwin** is the Koch group's Runge-Kutta ray tracer for electron-optical columns. It computes the images of the
  Titan challenges and the probe of the SEM challenges.

What the challenges use from each:

- **Titan challenges:** a **column oracle** (`mlm3/column_oracle`). It hides the true lens and deflector geometry,
  accepts free lens and deflector commands, and returns only camera images. These come from emtwin ray tracing
  through the hidden column, about 1 s per new setting. The same kit is in EDMORE as `challenges/column-reverse-engineering`; see
  [EDMORE_patch](EDMORE_patch/).
- **SEM challenges:** a **GeminiSEM harness** (`mlm3/sem`) built on emtwin's model of the Gemini column:
  - The column: condenser, aperture strip, electrostatic booster and the combined magnetic/electrostatic objective.
  - Its parameters are fitted to the calibration in EDMORE's SEM twin: the aperture angle at 20 kV and WD 5 mm, the
    probe-current table against high tension, the probe size, and the objective's Cs and Cc. It gives probe sizes of
    about 1.1 nm at 15 kV and 1.9 nm at 5 kV.
  - On top of the column: wave-optical probes with chromatic and source broadening; procedural specimens with real
    3-D height; SmartSEM scan rates, stores and dose; hidden focus offset, astigmatism, drift and aBSD segment gains.
  - Instrument time is counted as on the real microscope.

Every notebook has two parts:

- **Part A** uses the challenge harness: what your solution calls and what is scored.
- **Part B** does the same on the EDMORE twin through the vendor API (choosing a specimen and stage position, high
  magnification, the TEM full simulation). Part B is skipped when no twin is running.

## Setting up

```sh
git clone https://github.com/christophys/MLM3_Challenges && cd MLM3_Challenges
pip install -r requirements.txt
export EMTWIN_PATH=/path/to/tem-alignment-twin/emtwin_koch      # the folder that contains the emtwin package
python -m pytest tests -q                                       # about 40 s
```

emtwin is found as an installed package, through `EMTWIN_PATH`, or in a folder `emtwin_koch` or `emtwin` next to
this repository. For Part B of the notebooks:

- Start EDMORE and open the twins: the TEM twin listens on port 7524, the SEM twin on 8300.
- Without the app: run `python -m tem_twin3 --headless` in `vendor/talos-twin`, or `python -m sem_twin` in
  `vendor/sem-twin`.
- Set `EDMORE=/path/to/EDMORE` so the notebooks find the SEM twin's client.

## Layout

```
mlm3/column_oracle/   hidden Titan column: oracle, HTTP server and client, scoring, identifiability analysis
mlm3/sem/             GeminiSEM harness: emtwin column model, specimens, microscope, scoring
mlm3/data/            Titan 300 column (= EDMORE's TEM twin) and GeminiSEM 500 column (emtwin YAML)
titan_column_L*/      Titan challenges: README, example notebook
sem_*/                GeminiSEM challenges: README, example notebook
EDMORE_patch/         the challenge 2.4 kit as a patch for EDMORE (also ben-mengz/EDMORE#2)
tools/                generators of the READMEs and notebooks
tests/                pytest
```

## Licence

This repository is BSD-3-Clause (see [LICENSE](LICENSE)). emtwin, which the harnesses import, is GPL-3.0. If you
redistribute the harnesses together with emtwin, the GPL-3.0 terms apply to the combination.
