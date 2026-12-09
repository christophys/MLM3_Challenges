# Training data for challenge 2.5 on a cluster

Generates the training set for the main task of challenge 2.5 (specimen description → atomic-resolution TEM
image) with EDMORE's TEM twin, on any Linux machine or SLURM cluster. Only Python 3.9+ and git are needed; no GPU.

## What it computes

Each job is one frame: 1024 × 1024 px at 660 000× (pixel 0.0874 nm, field 89.5 nm), 300 kV, Cs 1.2 mm, defocus
Scherzer ± 25 nm. The default set is

* all **17 example specimens** of the TEM twin (particles on holey/lacey carbon, core-shell particles, nanotubes,
  needles, prisms, a powder, a Si wedge with dislocations, ion-milled SrTiO3, a glued Si bicrystal, amorphous SiN,
  nanocrystalline carbon, a metallic glass, an HEA film, a Si3N4 ceramic, a steel),
* **20 realisations** of each (seed index 0 is the specimen exactly as in the twin; the others are new random
  specimens of the same type),
* **10 fields** of each, at particle centres where the specimen has particles, else at random points with specimen;

so 17 × 20 × 10 = **3400 frames**. `--kv 300 200` adds the same at 200 kV.

The multislice runs in 256-px patches. Patches of 256 px give the full-frame image (correlation 0.999 or better, no seams:
the twin's optics field is fixed and each window carries its own margin), so the multislice needs only
**1-2.5 GB** instead of 4-6 GB. Smaller patches (128 px) do not: keep 256.

## Files

| File | |
|---|---|
| `setup.sh` | one-time: clones EDMORE, makes a Python venv, writes `env.sh` |
| `slurm_array.sh` | SLURM array job: 100 tasks, 1 CPU and 6 GB each |
| `generate_training.py` | the generator (also runs without SLURM) |
| `read_frame.py` | reads one frame back |
| `make_package.sh` | (in the MLM3 repository) builds this tarball |
| `mlm3_src/mlm3/` | the challenge code it uses (`hrtem_desc.py`, `edmore.py`) |

## Run

```sh
tar xzf hrtem_desc_hpc.tar.gz && cd hrtem_desc_hpc
bash setup.sh                       # or: bash setup.sh /scratch/$USER/hrtem  (EDMORE and the venv go there)
source env.sh
python generate_training.py --out test --samples Au_on_holey_carbon --seeds 1 --fields 1     # about 10 s
# edit the partition / account lines in slurm_array.sh, then
OUT=/scratch/$USER/hrtem_data sbatch slurm_array.sh
```

Without SLURM: `python generate_training.py --out data --task-id K --n-tasks M` runs every M-th job starting at
K, so M processes on one machine (`for k in $(seq 0 15); do python generate_training.py --out data --task-id $k
--n-tasks 16 & done`) share the work. Runs resume: frames already written are skipped, and a frame is only written
when complete (`.tmp`, then renamed). A failed frame is logged and the task goes on. `--list` prints the jobs.

Options: `--seeds 20 --fields 10 --kv 300 --n 1024 --defocus-range 25 --base-seed 2026 --samples ...`.

## Cost

Measured on one CPU core, one frame of each specimen (seconds for the whole frame: the mesoscale image, the maps
and the multislice; peak memory of the process):

| specimens | time per frame | peak memory |
|---|---|---|
| particles on carbon (Au, MgO, FeOx, Ag prisms, powder, needles, nanotubes), amorphous films, metallic glass | 6-25 s | 0.9-2.5 GB |
| Si bicrystal, SrTiO3 ion-milled disc, HEA film | 1-2 min | 2-2.5 GB |
| Si3N4 ceramic, ferritic steel (polycrystals), Si wedge with dislocations | 2-6 min | up to 4.9 GB |

The memory peak of the polycrystals comes from the twin's mesoscale image of the full frame (the input), which the
generator computes in one piece so that it is exactly what the twin shows; the multislice itself stays at or below
2.5 GB. `slurm_array.sh` therefore asks for 6 GB per task.

The 3400 frames take about **60 CPU hours**: with 100 array tasks (34 frames each, mixed over all specimens),
about 40 minutes per task. The output is about **6 MB per frame** (about 20 GB in all).

## Output

`<out>/<sample>/<sample>_s<seed|twin>_f<field>_<kV>kV.h5`, one HDF5 file per frame:

* `atomic` float32 1024 × 1024: the multislice image (relative intensity, vacuum = 1): **the target**
* `meso` float32 1024 × 1024: the twin's fast mesoscale image of the same field
* `maps/cls` (0 vacuum, 1 film, 2 particle, 3 grid, 4 crystal, 5 interface, 6 boundary, 7 defect),
  `maps/instance` (object id), `maps/thickness_nm`: 256 × 256
* attribute `description` (JSON): sample, specimen specification with seed, frame, optics, objects (particles with
  material, shape, size, position, 3-D orientation and beam direction; grains; defects): exactly what
  `generate(description)` receives in the test
* attribute `timing` (JSON): seconds for the mesoscale image and the multislice, peak memory

```python
from read_frame import read_frame
f = read_frame("data/MgO_cubes_on_lacey/MgO_cubes_on_lacey_stwin_f000_300kV.h5")
f["atomic"], f["meso"], f["maps"]["thickness_nm"], f["description"]["objects"]["particles"][0]
```

`index_taskNNNN.jsonl` lists the frames each task wrote, with their times.
