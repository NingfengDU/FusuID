"""Paths, image tables, prepared network inputs, scores and bootstrap intervals shared by the paper scripts.

Folders (environment variables):
  FUSUID_LIBRARY  the library crops, in genus subfolders as in the column `file` of data/*.csv (not distributed)
  FUSUID_OFM      the image folder of the OFM dataset (folder OFM/ of https://github.com/xiaoyantxx/MFCF)
  FUSUID_WORK     where prepared inputs, models, predictions and results are written (default: work/ in the repository)
The pretrained DINOv2 backbone is loaded as in the tool (FUSUID_DINOV2_REPO, FUSUID_DINOV2_WEIGHTS; see the main README).
"""
import csv
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))                       # the fusuid package of this repository
from fusuid import preprocess as pp                 # noqa: E402
from fusuid.stages import INDEX                     # noqa: E402

DATA = REPO / "data"
LIBRARY = Path(os.environ.get("FUSUID_LIBRARY", REPO / "library"))
OFM = Path(os.environ.get("FUSUID_OFM", REPO / "ofm"))
WORK = Path(os.environ.get("FUSUID_WORK", REPO / "work"))
WEIGHTS = Path(os.environ.get("FUSUID_WEIGHTS", REPO / "weights"))
FOLDS = [1, 2, 3, 4, 5]
NB = 2000                                           # bootstrap resamples


def rd(path):
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def wcsv(path, header, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def dump(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=1, ensure_ascii=False), encoding="utf-8")


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


# ---------------------------------------------------------------- image tables
def library(mode="main"):
    """Library images with genus, species, plate (anonymous) and fold (1-5). mode "extended" adds the 378 images of the
    37 additional genera. Rows are sorted by file name; this order defines the bootstrap resamples."""
    rows = [dict(r, set="library") for r in rd(DATA / "library_main_mode_folds.csv")]
    if mode == "extended":
        rows += [dict(r, set="library") for r in rd(DATA / "extended_mode_additional_images.csv")]
    for r in rows:
        r["fold"] = int(r["fold"])
        r["path"] = LIBRARY / r["file"]
    return sorted(rows, key=lambda r: r["file"])


def ofm_training(mode="main"):
    """OFM images used for training in every fold (779 in the main mode, 745 in the extended mode)."""
    col = "main_mode" if mode == "main" else "extended_mode"
    return [{"file": "OFM/" + r["OFM_file"], "genus": r["genus"], "species": r["species"], "plate_id": "",
             "fold": 0, "set": "ofm", "path": OFM / r["OFM_file"]} for r in rd(DATA / "ofm_training_images.csv") if r[col] == "1"]


def external(name):
    """External test sets. ofm_test: the 1920 OFM images of 23 library genera with the two duplicate checks;
    turkey: the 78 crops of the Turkish plates (cut by external.py crops into WORK/turkey)."""
    if name == "ofm_test":
        return [{**r, "file": "OFM/" + r["OFM_file"], "set": name, "path": OFM / r["OFM_file"], "corr": float(r["corr"]), "ncc": float(r["ncc"])}
                for r in rd(DATA / "ofm_duplicate_check.csv")]
    return [{**r, "species": "", "set": name, "path": WORK / "turkey" / r["file"]} for r in rd(DATA / "turkey_crops.csv")]


def plate(r):
    return r["plate_id"]


def horizons():
    """Library file -> (first stage, last stage, bed) for the specimens with a reported bed."""
    return {r["file"]: (INDEX[r["stage_from"]], INDEX[r["stage_to"]], r["bed_id"]) for r in rd(DATA / "specimen_horizons.csv")}


# ---------------------------------------------------------------- prepared inputs (prepare.py)
_INPUTS = {}


def inputs(name, key):
    """Prepared 448 px inputs of an image set (prepare.py): file -> row, and the array `key` (white, plain or mask)."""
    if (name, key) not in _INPUTS:
        z = np.load(WORK / "inputs" / f"{name}.npz")
        _INPUTS[name, key] = {str(f): i for i, f in enumerate(z["files"])}, z[key]   # each array is read once
    return _INPUTS[name, key]


def images(rows, white=True):
    """PIL grey inputs and fossil regions (PIL 'L', 255 = fossil) for rows of a table.
    white=False gives the image without the background set to white (used only in the ablation)."""
    ims, mks = [], []
    for r in rows:
        ix, a = inputs(r["set"], "white" if white else "plain")
        _, m = inputs(r["set"], "mask")
        i = ix[r["file"]]
        ims.append(Image.fromarray(a[i]))
        mks.append(Image.fromarray(np.unpackbits(m[i], axis=-1)[:, :pp.SIZE] * 255))
    return ims, mks


def tokens(mk):
    """Bool 32 x 32 grid of the patches that contain part of the fossil region; all patches if it is empty."""
    t = (np.asarray(mk) > 127).reshape(pp.GRID, pp.PATCH, pp.GRID, pp.PATCH).any((1, 3))
    return t if t.any() else np.ones_like(t)


# ---------------------------------------------------------------- scores
def macro_f1(y, p, k):
    """Mean F1 over the genera present among the true labels."""
    f = []
    for c in range(k):
        tp = ((p == c) & (y == c)).sum()
        fp = ((p == c) & (y != c)).sum()
        fn = ((p != c) & (y == c)).sum()
        if tp + fn:
            f.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f))


def top3(y, P):
    return (np.argsort(-P, 1, kind="stable")[:, :3] == y[:, None]).any(1)


def scores(y, P):
    p = P.argmax(1)
    return {"accuracy": float((p == y).mean()), "top3": float(top3(y, P).mean()), "macro_f1": macro_f1(y, p, P.shape[1]), "n": int(len(y))}


def draws(units, nb=NB, seed=0):
    """Bootstrap resamples (index arrays) that draw whole units (plates, species, beds or images) with replacement.
    The same resamples are used for every model, so that differences are paired."""
    d = defaultdict(list)
    for i, u in enumerate(units):
        d[u].append(i)
    d = [np.array(v) for v in d.values()]
    rng = np.random.default_rng(seed)
    return [np.concatenate([d[j] for j in rng.integers(0, len(d), len(d))]) for _ in range(nb)]


def boot(y, P, B):
    p = P.argmax(1)
    t = top3(y, P)
    return np.array([((p[s] == y[s]).mean(), t[s].mean(), macro_f1(y[s], p[s], P.shape[1])) for s in B])


def with_ci(y, P, B):
    """Scores with 95 % percentile intervals over the resamples B."""
    r = scores(y, P)
    q = np.percentile(boot(y, P, B), [2.5, 97.5], axis=0)
    for i, k in enumerate(("accuracy", "top3", "macro_f1")):
        r[f"{k}_ci"] = q[:, i].tolist()
    return r


def paired(y, P, P0, B):
    """Difference of model P from model P0 on the same images and resamples: value, 2.5 % and 97.5 % points."""
    a, b = scores(y, P), scores(y, P0)
    d = boot(y, P, B) - boot(y, P0, B)
    q = np.percentile(d, [2.5, 97.5], axis=0)
    return {k: [a[k] - b[k], *q[:, i].tolist()] for i, k in enumerate(("accuracy", "top3", "macro_f1"))}


def pooled(run, rows, genera):
    """Out-of-fold probabilities of a cross-validation run (WORK/runs/<run>/fold_k/test_probs.npz), in the order of rows."""
    ix = {r["file"]: i for i, r in enumerate(rows)}
    P = np.full((len(rows), len(genera)), np.nan)
    for k in FOLDS:
        z = np.load(WORK / "runs" / run / f"fold_{k}" / "test_probs.npz")
        assert list(z["genera"]) == list(genera)
        P[[ix[str(f)] for f in z["files"]]] = z["P"]
    assert not np.isnan(P).any(), f"{run}: not every image has a prediction"
    return P
