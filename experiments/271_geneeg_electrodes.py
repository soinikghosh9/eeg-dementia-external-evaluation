"""GENEEG did not record T5 and T6. What this changes in the marker analysis and in cohort recognition.

    recorded    electrodes per cohort that carry no signal or copy another electrode in every window
    markers     264_marker_validation.py with all 19 electrodes at GENEEG, against its saved result with the 17 recorded ones
    cohort      AUC for telling GENEEG's controls from CAUEEG's (229_site_shift.py, logistic, 123 features) without T5 and T6.
                Whole-head alpha peak and spectral entropy were averaged over electrodes before saving and cannot be computed
                again without them, so they are left out there, and once with 19 electrodes for comparison.

    python experiments/271_geneeg_electrodes.py [recorded] [markers] [cohort]      default: all three
Out: outputs/results/canonical/marker_validation_geneeg19.json (markers); the rest is printed.
"""
import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CAN, FEAT = ROOT / "outputs" / "results" / "canonical", ROOT / "outputs" / "harmonised_features"
CH = "Fp1 Fp2 F3 F4 C3 C4 P3 P4 O1 O2 F7 F8 T3 T4 T5 T6 Fz Cz Pz".split()
KEEP = [i for i, c in enumerate(CH) if c not in ("T5", "T6")]


def _load(name, file):
    s = importlib.util.spec_from_file_location(name, ROOT / "experiments" / file)
    m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


def subjects(tag):
    """(cohort, label, [windows, 123] features) per subject."""
    m = np.load(FEAT / tag / "meta.npz", allow_pickle=False)
    g, coh, lab = (m[k].astype(str) for k in ("groups", "cohort", "labels"))
    x = np.load(FEAT / tag / "spectral.npy", mmap_mode="r")
    for s in np.unique(g):
        i = np.flatnonzero(g == s)
        yield coh[i[0]], lab[i[0]], np.asarray(x[i], float)


def recorded():
    for tag in ("channel_clean", "padic_channel_clean", "brainlat_channel_clean", "misp_all"):
        found = Counter()
        for coh, _, x in subjects(tag):
            p = x[:, :95].reshape(len(x), 19, 5).transpose(1, 0, 2).reshape(19, -1)        # relative band powers per electrode
            none = [CH[a] for a in range(19) if not p[a].any()]
            copy = [f"{CH[a]}={CH[b]}" for a in range(19) for b in range(a + 1, 19) if p[a].any() and np.allclose(p[a], p[b], rtol=1e-4, atol=1e-7)]
            found[coh, "no signal " + " ".join(none) if none else "copy " + " ".join(copy) if copy else "all 19 recorded"] += 1
        for (coh, what), n in sorted(found.items()):
            print(f"{coh}: {what}, {n} recordings")


def markers():
    m = _load("m264", "264_marker_validation.py")
    new = json.loads(m.OUT.read_text())
    m.OUT, m.GENEEG_MISSING = CAN / "marker_validation_geneeg19.json", ()
    m.main()
    old = json.loads(m.OUT.read_text())
    print("predictions with another outcome when all 19 are used:", [k for k, v in old["predictions"].items() if v["held"] != new["predictions"][k]["held"]] or "none")
    for part in ("control_shift", "disease_MCI"):
        for n in m.NAMES:
            print(f"GENEEG {part}, {n}: g {old[part]['GENEEG'][n]['g']:+.2f} with 19, {new[part]['GENEEG'][n]['g']:+.2f} with 17")


def without_t5_t6(x):
    p, r = x[:, :95].reshape(-1, 19, 5), x[:, 95:120].reshape(-1, 5, 5).copy()
    j, = [k for k in range(5) if np.allclose(r[:, k], p[:, 12:16].mean(1), atol=1e-5)]     # the temporal region
    r[:, j], q = p[:, 12:14].mean(1), p[:, KEEP]
    return np.c_[q.reshape(len(x), -1), r.reshape(len(x), -1), q[:, :, 1].mean(1) / (q[:, :, 2].mean(1) + 1e-8)]


def cohort():
    s229 = _load("s229", "229_site_shift.py")
    ctrl = [(c, x) for c, l, x in subjects("channel_clean") if l in s229.CONTROL_LABELS]
    rows = [x for c, x in ctrl if c == "CAUEEG"] + [x for c, x in ctrl if c == "GENEEG"]
    y = np.repeat([0, 1], [sum(c == k for c, _ in ctrl) for k in ("CAUEEG", "GENEEG")])
    X = np.array([np.nanmedian(x, 0) for x in rows])
    for name, Z in (("19 electrodes, 123 features", X), ("19 electrodes, 121 features", np.delete(X, (121, 122), 1)),
                    ("17 electrodes, 111 features", np.array([np.nanmedian(without_t5_t6(x), 0) for x in rows]))):
        print(name, "AUC {:.4f}, 95% CI {}".format(*s229.cv_auc(Z, y, "logistic", ci=True)))


if __name__ == "__main__":
    for part in sys.argv[1:] or ("recorded", "markers", "cohort"):
        globals()[part]()
