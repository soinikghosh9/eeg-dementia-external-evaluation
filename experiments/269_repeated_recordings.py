"""Recordings that were released twice under different identifiers, in CAUEEG and P-ADIC.

CAUEEG: files with identical content among the harmonised recordings of 126_harmonise_corpus.py.
P-ADIC: identical signals in the released .mat files. The harmonised files miss one pair, because the MCI recordings were
resampled once more before cleaning, so that one signal gave two slightly different files.
Exact copies only: a copy that was shifted, cut, or filtered is not found.

    python experiments/269_repeated_recordings.py [caueeg] [padic]      default: both
Prints the groups of identical recordings. Reads $ALZ_ROOT/harmonised and $ALZ_ROOT/datasets/P-ADIC.
"""
import hashlib
import os
import sys
from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
ALZ = Path(os.environ.get("ALZ_ROOT", "data"))
PADIC = {"AD": "p-adic alz/alz_c1_new.mat", "CN": "p-adic ctrl/controls_c1_new.mat", "MCI": "p-adic mci/mci_c1_new.mat"}


def digest(f):
    with open(f, "rb") as h:
        return hashlib.file_digest(h, "blake2b").hexdigest()


def caueeg():
    files, by_size, same = sorted((ALZ / "harmonised").glob("CAUEEG_*.npy")), defaultdict(list), defaultdict(list)
    for f in files:
        by_size[f.stat().st_size].append(f)
    for group in by_size.values():
        if len(group) > 1:                              # identical files have the same size, so the others need no reading
            for f in group:
                same[digest(f)].append(f.stem)
    return len(files), same.values()


def padic():
    from src.data.padic_group_loader import PADICGroupDataset
    n, seen = 0, defaultdict(list)
    for group, name in PADIC.items():
        ds = PADICGroupDataset(ALZ / "datasets" / "P-ADIC" / name, group, f"PADIC_{group}")
        for sid, i in ds.info_map.items():
            def signal(part=slice(None), ds=ds, i=i):
                """[samples, 19], or a part of the samples."""
                with h5py.File(ds.mat_path, "r") as h:
                    d = ds._deref(h, h[ds.struct]["G"][i["row"], i["col"]])
                    return d[:, part].T if d.shape[0] == 19 else d[part]
            n += 1
            seen[i["n_samples"], signal(slice(4000, 5000)).tobytes()].append((sid, signal))
    same = []
    for group in seen.values():                         # equal length and equal samples 4000 to 5000: compare the whole signals
        while len(group) > 1:
            (sid, first), *rest = group
            equal = [r for r in rest if np.array_equal(first(), r[1]())]
            same.append([sid, *(s for s, _ in equal)])
            group = [r for r in rest if r not in equal]
    return n, same


if __name__ == "__main__":
    for cohort in sys.argv[1:] or ("caueeg", "padic"):
        n, same = globals()[cohort]()
        same = [g for g in same if len(g) > 1]
        print(f"{cohort}: {n} recordings, {len(same)} released more than once", *(" = ".join(g) for g in same), sep="\n  ")
