"""From genus probabilities to stage probabilities, age intervals and joint dating of a bed.

Method (Section 3.3 of the paper):

1. Calibration: q(g) is proportional to p(g) ** (1 / T); the order of the genera is unchanged.
2. Weights: w(s | g) is proportional to n(g, s) + c for the stages s inside the range of genus g and 0 outside,
   where n(g, s) is the number of occurrences of g in stage s in the Paleobiology Database.
3. Stage probability: P(s) = sum over g of q(g) * w(s | g).
4. Output: the shortest run of adjacent stages whose summed probability reaches 0.8 (the 80 % interval)
   and the median stage of the distribution.
5. Bed: for m images of one bed, P_bed(s) is proportional to
   exp(m ** -beta * sum_i log((1 - eta) * P_i(s) + eta / 16)).
"""
import csv
import json
from pathlib import Path

import numpy as np

from .stages import CODES, INDEX, N_STAGES

LEVEL = 0.8  # probability that the interval must cover


def read_ranges(path):
    """Range table: genus -> (index of first stage, index of last stage, occurrences per stage as an array of 16)."""
    out = {}
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            n = np.array([float(r[f"n_{c}"]) for c in CODES])  # occurrences of the genus per stage in the Paleobiology Database
            out[r["genus"]] = (INDEX[r["first_stage"]], INDEX[r["last_stage"]], n)
    return out


def read_parameters(path):
    """Dating parameters T, c, beta and eta."""
    p = json.loads(Path(path).read_text(encoding="utf-8"))
    return {k: float(p[k]) for k in ("T", "c", "beta", "eta")}


def stage_weights(genera, ranges, c):
    """Matrix (genera x 16) of w(s | g); every row sums to 1."""
    M = np.zeros((len(genera), N_STAGES))
    for i, g in enumerate(genera):
        a, b, n = ranges[g]
        M[i, a:b + 1] = n[a:b + 1] + c
    return M / M.sum(1, keepdims=True)


def sharpen(P, T):
    """Temperature scaling of probabilities; zero stays zero."""
    Q = np.where(P > 0, np.maximum(P, 1e-12), 0) ** (1 / T)
    return Q / Q.sum(-1, keepdims=True)


def interval(s, level=LEVEL):
    """First and last stage index of the shortest run of adjacent stages with probability >= level.
    Among runs of equal length the one with more probability wins."""
    c = np.concatenate([[0], np.cumsum(s)])  # cumulative sum, to get the summed probability of any run quickly
    for w in range(1, len(s) + 1):           # lengthen the run step by step from length 1
        m = c[w:] - c[:-w]                   # summed probability of every run of length w
        if m.max() >= level - 1e-9:
            a = int(m.argmax())
            return a, a + w - 1
    return 0, len(s) - 1


def median_stage(s):
    """Index of the median stage of a stage distribution."""
    return int(np.searchsorted(np.cumsum(s), 0.5 * s.sum()))


def pool(S, beta, eta):
    """Joint stage distribution of the images of one bed; S has one row of 16 stage probabilities per image."""
    L = np.log((1 - eta) * S + eta / S.shape[1]).sum(0) * len(S) ** -beta
    q = np.exp(L - L.max())  # subtract the maximum to avoid overflow
    return q / q.sum()
