"""The P-ADIC and marker results without the repeated recordings (269_repeated_recordings.py). Made after the results were known.

Left out at evaluation: P-ADIC CN_col_85 and MCI_DEM64_0 (one signal, two labels, so both), MCI_DEM99_11 (= MCI_DEM98_10), and
CAUEEG 01135 (= 01119). No model is retrained. With 45 instead of 46 P-ADIC controls the random calibration splits differ too,
so results of the local thresholds also move by chance.

    python experiments/270_without_repeats.py STEP all        the analysis as published; must equal its saved result file
    python experiments/270_without_repeats.py STEP without    the same without the four recordings
STEP: 248, 250, 255, 264, 265, or 257:SECTION (for example 257:crosssite, 257:sweep).
Out: outputs/results/canonical/without_repeats/<STEP>_<all|without>.json
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CAN = ROOT / "outputs" / "results" / "canonical"
LEFT_OUT = ("PADIC_CN_col_85", "PADIC_MCI_DEM64_0", "PADIC_MCI_DEM99_11", "CAUEEG_CN_01135")
STEPS = {"248": ("248_age_confound_all_sites.py", "age_confound_all_sites.json"), "250": ("250_clinical_metrics.py", "clinical_metrics.json"),
         "255": ("255_age_adjusted_and_net_benefit.py", "age_adjusted_net_benefit.json"), "257": ("257_review_revision.py", "review_revision.json"),
         "264": ("264_marker_validation.py", "marker_validation.json"), "265": ("265_artifact_sensitivity.py", "artifact_sensitivity.json")}
PER_SUBJECT = {"train": ("train_y", "oof_score", "fold_of_subject"), "ext": ("ext_y", "ext_score"), "padic": ("padic_y", "padic_score"),
               "padic_all": ("padic_all_y", "padic_all_score"), "brainlat": ("brainlat_y", "brainlat_score")}
np_load = np.load


class Shard(dict):
    """A score file without the four recordings: identifiers, labels, scores, and folds are cut together."""

    def __init__(self, z):
        super().__init__({k: z[k] for k in z.files})
        self.files = z.files
        for p, keys in PER_SUBJECT.items():
            if f"{p}_subjects" in self:
                keep = ~np.isin(self[f"{p}_subjects"].astype(str), LEFT_OUT)
                for k in (f"{p}_subjects", *keys):
                    if k in self:
                        self[k] = self[k][keep]


def load_cut(f, *a, **k):
    z = np_load(f, *a, **k)
    return Shard(z) if hasattr(z, "files") and {"train_subjects", "padic_subjects"} & set(z.files) else z


def difference(a, b):
    """Largest difference between two nested results; run times are not compared."""
    if isinstance(a, dict):
        return max((difference(a[k], b[k]) for k in a if k != "seconds"), default=0)
    if isinstance(a, list):
        return max(map(difference, a, b), default=0) if len(a) == len(b) else np.inf
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return 0 if a == b or (a != a and b != b) else abs(a - b)
    return 0 if a == b else np.inf


def main():
    step, mode = sys.argv[1:]
    assert mode in ("all", "without")
    number, _, section = step.partition(":")
    script, saved = STEPS[number]
    if mode == "without":
        np.load = load_cut
    spec = importlib.util.spec_from_file_location("step", ROOT / "experiments" / script)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    m.OUT = CAN / "without_repeats" / f"{step.replace(':', '_')}_{mode}.json"
    m.OUT.parent.mkdir(exist_ok=True); m.OUT.unlink(missing_ok=True)
    sys.argv = [script]
    getattr(m, f"sec_{section}")() if section else m.main()
    new = json.loads(m.OUT.read_text())
    if mode == "all":
        d = difference(new, json.loads((CAN / saved).read_text()))
        print("largest difference from the saved result file:", d)
        assert d < 1e-9
    if number == "250":
        for task, t in new["tasks"].items():
            print("SpectraLite AUC at P-ADIC,", task, round(t["P-ADIC"]["spectral75k"]["auc"], 4))
    if section == "sweep":
        for task, t in new["sweep"]["results"].items():
            for site in ("P-ADIC", "BrainLat"):
                print("highest sensitivity,", task, site, {k: round(max(r["sensitivity"] for r in v), 4) for k, v in t.get(site, {}).items()})


if __name__ == "__main__":
    main()
