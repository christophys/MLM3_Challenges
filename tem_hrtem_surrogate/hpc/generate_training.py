#!/usr/bin/env python3
"""
Training data for challenge 2.5 (description -> atomic-resolution TEM image), for HPC batch runs.

Every frame is one HDF5 file with
  /atomic          float32 (n, n)   the TEM twin's multislice image (relative intensity, vacuum = 1): the target
  /meso            float32 (n, n)   the twin's fast mesoscale image of the same frame
  /maps/cls        uint8 (n/4)^2    class: 0 vacuum, 1 film, 2 particle, 3 grid, 4 crystal, 5 interface, 6 boundary, 7 defect
  /maps/instance   int32 (n/4)^2    object id (the particles' "id" in the description)
  /maps/thickness_nm float32 (n/4)^2
  attrs["description"]  JSON: sample, specimen specification (with seed), frame (centre, n, pixel), optics (kV, Cs,
                        Cc, dE, alpha, defocus), objects (particles with material, shape, size, 3-D orientation,
                        beam direction, position; grains; defects)
  attrs["timing"]       JSON: seconds of the mesoscale image and of the multislice, peak memory of the process
The multislice is computed patch by patch (256 px, seamless), so the multislice needs 1-2.5 GB (a task up to 5 GB: the full-frame mesoscale image of polycrystals).

Jobs are (sample, specimen seed, field): all 17 example specimens of EDMORE's TEM twin, by default 20 specimen seeds
(other realisations of the same specimen type) x 10 fields each, at random positions (particle centres where the
specimen has particles, else random points with specimen), defocus Scherzer +- 25 nm, 300 kV (and 200 kV with
--kv 300 200). Runs resume: existing files are skipped.

    python generate_training.py --out data --task-id $SLURM_ARRAY_TASK_ID --n-tasks $SLURM_ARRAY_TASK_COUNT
    python generate_training.py --out data --samples Au_on_holey_carbon --seeds 2 --fields 2     # a quick test
    python generate_training.py --list                                                         # the jobs
"""
import argparse
import json
import math
import os
import resource
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
for c in (HERE.parent.parent, HERE / "mlm3_src"):                 # MLM3 repository root, or the packed copy
    if (c / "mlm3" / "hrtem_desc.py").is_file():
        sys.path.insert(0, str(c))
        break

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")

import numpy as np  # noqa: E402


def jobs(samples, seeds, fields, kvs, base_seed):
    out = []
    for s in samples:
        for k in range(seeds):
            for f in range(fields):
                for kv in kvs:
                    # seed 0: the specimen exactly as in the twin; others: further realisations of the same type
                    out.append(dict(sample=s, specimen_seed=None if k == 0 else base_seed + 1000 * k + 1, field=f, kv=kv))
    return out


def run_job(hd, job, out_dir, n, defocus_range, base_seed):
    s, sseed, f, kv = job["sample"], job["specimen_seed"], job["field"], job["kv"]
    path = out_dir / s / ("%s_s%s_f%03d_%dkV.h5" % (s, "twin" if sseed is None else "%05d" % sseed, f, kv))
    if path.is_file():
        return None
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng([base_seed, sseed or 0, f, kv])
    x, y = hd.find_position(s, rng, sseed)
    cs = hd.CS_MM
    df = float(hd.ms.scherzer_nm(kv, cs) + rng.uniform(-defocus_range, defocus_range))
    t0 = time.time()
    desc = hd.describe(s, x, y, n=n, px_nm=hd.FIELD_660KX_NM / 1024, specimen_seed=sseed, kv=kv, cs_mm=cs,
                       defocus_nm=df)
    t1 = time.time()
    atomic = hd.render_truth(desc)
    t2 = time.time()
    import h5py
    tmp = path.with_suffix(".tmp")
    with h5py.File(tmp, "w") as h:
        kw = dict(compression="gzip", compression_opts=4, shuffle=True)
        h.create_dataset("atomic", data=atomic.astype(np.float32), **kw)
        h.create_dataset("meso", data=desc["meso_image"].astype(np.float32), **kw)
        g = h.create_group("maps")
        for k, v in desc["maps"].items():
            g.create_dataset(k, data=v, **kw)
        d = {k: v for k, v in desc.items() if k not in ("maps", "meso_image")}
        h.attrs["description"] = json.dumps(hd._jsonable(d))
        h.attrs["timing"] = json.dumps(dict(describe_s=round(t1 - t0, 2), multislice_s=round(t2 - t1, 2),
                                            peak_rss_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6))
        h.attrs["generator"] = "MLM3 tem_hrtem_surrogate/hpc/generate_training.py (EDMORE TEM twin multiscale engine)"
    os.replace(tmp, path)
    return dict(path=str(path), sample=s, specimen_seed=sseed, field=f, kv=kv, x_nm=x, y_nm=y, defocus_nm=df,
                describe_s=round(t1 - t0, 2), multislice_s=round(t2 - t1, 2))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default="hrtem_desc_data")
    ap.add_argument("--samples", nargs="*", help="example specimens (default: all 17)")
    ap.add_argument("--seeds", type=int, default=20, help="specimen seeds per sample")
    ap.add_argument("--fields", type=int, default=10, help="frames per specimen seed")
    ap.add_argument("--kv", type=int, nargs="*", default=[300])
    ap.add_argument("--n", type=int, default=1024, help="frame size in px (pixel 0.0874 nm)")
    ap.add_argument("--defocus-range", type=float, default=25.0, help="nm around Scherzer")
    ap.add_argument("--base-seed", type=int, default=2026)
    ap.add_argument("--task-id", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)))
    ap.add_argument("--n-tasks", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_COUNT", 1)))
    ap.add_argument("--list", action="store_true", help="print the jobs and exit")
    a = ap.parse_args(argv)
    from mlm3 import hrtem_desc as hd
    samples = a.samples or hd.SAMPLES
    js = jobs(samples, a.seeds, a.fields, a.kv, a.base_seed)
    mine = js[a.task_id::a.n_tasks]
    if a.list:
        print(len(js), "jobs;", len(mine), "for task %d of %d" % (a.task_id, a.n_tasks))
        for j in mine[:20]:
            print(j)
        return
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    log = out / ("index_task%04d.jsonl" % a.task_id)
    for k, j in enumerate(mine):
        t0 = time.time()
        try:
            r = run_job(hd, j, out, a.n, a.defocus_range, a.base_seed)
        except Exception as ex:                                    # log and go on with the next frame
            r = dict(j, error=repr(ex))
        if r is not None:
            with open(log, "a") as fh:
                fh.write(json.dumps(r) + "\n")
            print("[%d/%d] %s  %.0f s" % (k + 1, len(mine), r.get("path", r.get("error")), time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
