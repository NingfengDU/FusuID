# tests of image preparation on a synthetic spindle (no model weights needed)
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from fusuid import preprocess as pp

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
from make_synthetic import in_matrix, spindle  # noqa: E402


def test_square_is_white_448():
    # the square is 448 x 448 with white top and bottom edges
    a = np.asarray(pp.square(spindle()))
    assert a.shape == (448, 448) and a[0].min() == 255 and a[-1].min() == 255


def test_fossil_mask_covers_the_spindle_only():
    # the fossil region covers the spindle and not the paper around it
    a = np.asarray(pp.square(spindle()))
    m = pp.fossil_mask(a)
    assert m.shape == a.shape
    assert m[224, 224] and not m[0, 0] and not m[5, 220]
    assert (a[m] < 250).mean() > 0.5                     # the region is mostly the drawn spindle
    assert (a[~m] >= 240).mean() > 0.99                  # little but paper outside it


def test_network_input_keeps_fossil_pixels():
    # in the network input fossil pixels are unchanged and everything outside is white
    sq = np.asarray(pp.square(spindle()))
    x = np.asarray(pp.network_input(spindle()))
    m = pp.fossil_mask(sq)
    assert np.array_equal(x[m], sq[m]) and (x[~m] == 255).all()


def test_token_mask():
    # 32 x 32 patch grid, only part of the patches kept; all kept for a blank image
    t = pp.token_mask(np.asarray(pp.network_input(spindle())))
    assert t.shape == (32, 32) and 0.1 < t.mean() < 0.9
    assert pp.token_mask(np.full((448, 448), 255, np.uint8)).all()      # empty region -> every patch


def test_white_border_and_cut():
    # border mostly white on white images and low in matrix; after cropping to an outline the edge is white and the centre kept
    assert pp.white_border(spindle()) > 0.95
    assert pp.white_border(in_matrix(spindle())) < pp.MATRIX
    c = np.asarray(pp.cut(in_matrix(spindle()), [(0.1, 0.1), (0.9, 0.1), (0.9, 0.9), (0.1, 0.9)]))
    assert c[0].min() == 255 and c[c.shape[0] // 2, c.shape[1] // 2] < 255


def test_components_counts_two_blobs():
    # counting connected regions
    m = np.zeros((20, 20), bool)
    m[2:5, 2:5] = True
    m[10:15, 12:18] = True
    _, n = pp.components(m)
    assert n == 2


def test_remove_marks_keeps_image_when_nothing_found():
    # without a specimen, mark removal leaves the image unchanged
    im = Image.new("L", (100, 60), 255)
    out = pp.remove_marks(im, np.zeros((448, 448), np.float32))
    assert np.array_equal(np.asarray(out), np.asarray(im))
