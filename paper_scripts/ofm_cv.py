"""Comparison with Zhang et al. (2024) on the OFM images (Section 4.6, Supplementary Note 1).

2219 OFM images of the 36 genera with at least three images, with their published labels, divided at random within
each genus into five folds (data/ofm_cv_images.csv; seed 20261214). For test fold t, the next fold (t mod 5 + 1) is left
unused in place of the validation set of the 6:2:2 division of the original study, and the other three folds train.
  ofm   OFM images only
  lib   the same plus the library images of the 36 genera, without those that resemble a test image of fold t
        (correlation 0.70 or more, or 0.60 or more with the same genus; data/ofm_cv_library_excluded.csv)
Recipe of train.py with all patch tokens and the background not set to white, 16 epochs, images only (no text).

python ofm_cv.py run ARM FOLD     one model (prepare.py ofm_cv first)  -> WORK/runs/ofm_cv_<arm>/fold_<t>/
python ofm_cv.py score ARM        pooled accuracy over the 2219 images with a 95 % interval over images
"""
import argparse
import sys

import numpy as np

import common as C

SEED = 20261214


def images():
    return [{**r, "file": "OFM/" + r["OFM_file"], "set": "ofm_cv", "path": C.OFM / r["OFM_file"], "fold": int(r["fold"])} for r in C.rd(C.DATA / "ofm_cv_images.csv")]


def folds_from_seed(rows):
    """The division as made: within each genus (sorted), the images in a random order are dealt into folds 1-5."""
    rng = np.random.default_rng(SEED)
    fold, k = {}, 0
    for g in sorted({r["genus"] for r in rows}):
        R = [r["file"] for r in rows if r["genus"] == g]
        for i in rng.permutation(len(R)):
            fold[R[i]] = k % 5 + 1
            k += 1
    return fold


def tables(arm, t):
    rows = images()
    assert folds_from_seed(rows) == {r["file"]: r["fold"] for r in rows}
    genera = sorted({r["genus"] for r in rows})
    unused = t % 5 + 1
    tr = [r for r in rows if r["fold"] not in (t, unused)]
    te = [r for r in rows if r["fold"] == t]
    if arm == "lib":
        out = {r["file"] for r in C.rd(C.DATA / "ofm_cv_library_excluded.csv") if int(r["test_fold"]) == t}
        tr += [r for r in C.library("main") if r["genus"] in genera and r["file"] not in out]
    g = {x: i for i, x in enumerate(genera)}
    for r in tr + te:
        r["y"] = g[r["genus"]]
    return tr, te, genera


def run(arm, t):
    import train
    o = argparse.Namespace(run=f"ofm_cv_{arm}", fold=str(t), split=None, mode="main", variant="no_white", no_ofm=True, no_style=False,
                           epochs=train.EPOCHS, seed=1, workers=4)
    tr, te, genera = tables(arm, t)
    train.train(o, tr, te, genera, C.WORK / "runs" / o.run / f"fold_{t}")


def score(arm):
    rows = sorted(images(), key=lambda r: r["fold"])           # pooled in fold order; within a fold in table order
    genera = sorted({r["genus"] for r in rows})
    P = C.pooled(f"ofm_cv_{arm}", rows, genera)
    y = np.array([genera.index(r["genus"]) for r in rows])
    ok = (P.argmax(1) == y).astype(float)
    t3 = C.top3(y, P).astype(float)
    B = np.random.default_rng(0).integers(0, len(y), (C.NB, len(y)))
    q = lambda v: [float(v.mean()), *np.percentile(v[B].mean(1), [2.5, 97.5]).tolist()]
    f = np.array([r["fold"] for r in rows])
    out = {"n": len(y), "accuracy": q(ok), "top3": q(t3), "macro_f1": C.macro_f1(y, P.argmax(1), len(genera)),
           "folds": [float(ok[f == k].mean()) for k in C.FOLDS]}
    C.dump(out, C.WORK / "results" / f"ofm_cv_{arm}.json")
    print(arm, out)


if __name__ == "__main__":
    run(sys.argv[2], int(sys.argv[3])) if sys.argv[1] == "run" else score(sys.argv[2])
