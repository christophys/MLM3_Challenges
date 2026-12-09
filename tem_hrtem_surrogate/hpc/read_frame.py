"""Read one frame of the training set: atomic and meso images, maps, description (dict)."""
import json
import sys

import h5py
import numpy as np


def read_frame(path):
    with h5py.File(path, "r") as h:
        out = {"atomic": np.asarray(h["atomic"]), "meso": np.asarray(h["meso"]),
               "maps": {k: np.asarray(v) for k, v in h["maps"].items()},
               "description": json.loads(h.attrs["description"]), "timing": json.loads(h.attrs["timing"])}
    return out


if __name__ == "__main__":
    f = read_frame(sys.argv[1])
    d = f["description"]
    print(d["sample"], d["frame"], d["optics"], {k: len(v) for k, v in d["objects"].items() if isinstance(v, list)})
    print("atomic", f["atomic"].shape, "meso", f["meso"].shape, "timing", f["timing"])
