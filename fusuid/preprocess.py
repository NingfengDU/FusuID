"""Image preparation: loading, removal of printed plate marks, the outline step for fossils in rock matrix,
the white square input of the network and the region of the fossil.

No pixel of the fossil is changed: marks, matrix and background outside the fossil are set to white.
"""
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

SIZE = 448        # side of the network input
WORK = 384        # working size for mark removal and for the fossil region
PATCH = 14        # patch size of DINOv2 ViT-B/14
GRID = SIZE // PATCH  # side of the patch grid: 448 / 14 = 32
WHITE = 235       # grey value counted as white in the image border
MARGIN = 0.03     # white margin added around an outlined fossil
MATRIX = 0.7      # below this share of white border the image is taken for a photograph in rock matrix
                  # a border less than 70% white marks a photograph in rock matrix, whose fossil is outlined


def grey(path):
    """Greyscale copy of an image file; the file itself is not changed."""
    with Image.open(path) as im:
        return im.convert("L")


def square(im, size=SIZE):
    """Grey image reduced (aspect kept) and centred on a white square."""
    im = im.copy()
    im.thumbnail((size, size), Image.Resampling.LANCZOS)
    c = Image.new("L", (size, size), 255)
    c.paste(im.convert("L"), ((size - im.width) // 2, (size - im.height) // 2))
    return c


# ---------------------------------------------------------------- basic operations (numpy and PIL only)
def components(m):
    """8-connected components of a boolean mask by run merging; returns the label image and the number of labels."""
    h, w = m.shape
    lab = np.zeros((h, w), np.int32)
    par = [0]

    def find(a):  # union-find: root with path compression
        while par[a] != a:
            par[a] = par[par[a]]
            a = par[a]
        return a

    prev = []                     # runs of the previous row (start, end, label)
    for y in range(h):
        d = np.flatnonzero(np.diff(np.r_[0, m[y].astype(np.int8), 0]))  # start and end of the runs of this row
        cur = []
        for a, b in zip(d[::2], d[1::2]):
            l = 0
            for p, q, k in prev:
                if p <= b and q >= a:  # touches a run of the previous row (diagonals included): same region
                    k = find(k)
                    if not l:
                        l = k
                    elif k != l:
                        par[max(k, l)] = min(k, l)
                        l = min(k, l)
            if not l:              # new region
                par.append(len(par))
                l = len(par) - 1
            lab[y, a:b] = l
            cur.append((a, b, l))
        prev = cur
    r = np.array([find(i) for i in range(len(par))])  # roots after merging, renumbered 1..n
    u, inv = np.unique(r, return_inverse=True)
    return inv.reshape(-1)[lab], len(u) - 1


def otsu(a):
    """Otsu threshold of a uint8 image."""
    p = np.bincount(a.ravel(), minlength=256) / a.size
    om = np.cumsum(p)
    mu = np.cumsum(p * np.arange(256))
    return int(np.argmax((mu[-1] * om - mu) ** 2 / (om * (1 - om) + 1e-12)))


def dilate(m, r):
    """Dilation of a boolean mask by a square of side 2r + 1."""
    return np.asarray(Image.fromarray(m.astype(np.uint8) * 255).filter(ImageFilter.MaxFilter(2 * r + 1))) > 0


def hull(m, grow=0.0):
    """Filled convex hull of a mask, enlarged about its centre, joined with the mask."""
    y, x = np.nonzero(m)
    P = []
    for v in np.unique(y):        # only the leftmost and rightmost point of each row are needed
        q = x[y == v]
        P += [(int(q.min()), int(v)), (int(q.max()), int(v))]
    P = sorted(set(P))

    def chain(L):                 # monotone chain: one half of the convex hull
        o = []
        for p in L:
            while len(o) > 1 and (o[-1][0] - o[-2][0]) * (p[1] - o[-2][1]) - (o[-1][1] - o[-2][1]) * (p[0] - o[-2][0]) <= 0:
                o.pop()
            o.append(p)
        return o[:-1]

    H = np.array(chain(P) + chain(P[::-1]), float) if len(P) > 2 else np.array(P, float)
    c = H.mean(0)
    H = c + (H - c) * (1 + grow)
    q = Image.new("1", (m.shape[1], m.shape[0]))
    if len(H) > 2:
        ImageDraw.Draw(q).polygon([tuple(p) for p in H], fill=1, outline=1)
    return np.array(q) | m


def stats(lab, n, a):
    """Per component: size, bounding box (y0, y1, x0, x1), mean grey value, whether it touches the border."""
    h, w = lab.shape
    y, x = np.nonzero(lab)
    l = lab[y, x]
    sz = np.bincount(l, minlength=n + 1)
    B = np.zeros((n + 1, 4), int)
    B[:, 0] = h
    B[:, 2] = w
    np.minimum.at(B[:, 0], l, y)
    np.maximum.at(B[:, 1], l, y)
    np.minimum.at(B[:, 2], l, x)
    np.maximum.at(B[:, 3], l, x)
    g = np.bincount(l, weights=a[y, x], minlength=n + 1) / np.maximum(sz, 1)
    e = (B[:, 0] <= 1) | (B[:, 1] >= h - 2) | (B[:, 2] <= 1) | (B[:, 3] >= w - 2)
    return sz, B, g, e


# ---------------------------------------------------------------- printed plate marks
# Which pixels belong to figure numbers, scale bars or neighbouring specimens:
# 1. specimen = dark region with the largest area x fossil probability, plus other large regions that the outline module takes for fossil;
# 2. outside the convex hull of the specimen: isolated solid characters and bars are marks, and so are characters on the same line and of the same height;
#    other regions are marks unless the outline module takes them for fossil;
# 3. all pixels darker than the paper are checked again: pale walls are kept, specks removed.
def _decide(a, q):
    """Boolean map (working size) of the pixels to whiten, or None if no specimen is found.
    a: grey image; q: fossil probability from the outline module, same size.

    1. The specimen is the dark component with the largest size x probability, plus large components that the
       outline module takes for fossil.
    2. Outside the convex hull of the specimen, isolated solid characters and bars are marks, as are characters
       beside them on the same line; any other component is a mark if the module does not take it for fossil.
    3. The same question is then asked for everything darker than the paper, so that pale walls are kept and
       dirt is removed."""
    h, w = a.shape
    L = max(h, w)
    t = otsu(a)                                   # threshold for dark
    r = np.asarray(Image.fromarray((q * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(11))) / 255  # fossil probability, slightly widened
    pale = max(t, float(np.percentile(a, 97)) - 22)  # threshold for darker than the paper (pale walls included)
    lab, n = components(a < t)
    if n == 0:
        return None
    sz, B, g, e = stats(lab, n, a)

    def mean(lab, n, sz, q=q):                    # mean fossil probability of each region
        return np.bincount(lab.ravel(), weights=q.ravel(), minlength=n + 1) / np.maximum(sz, 1)

    sz[0] = 0
    p = mean(lab, n, sz)
    pr = mean(lab, n, sz, r)
    k = int((sz * (p + .05)).argmax())            # main specimen: largest area x fossil probability
    if sz[k] < .01 * a.size:                      # main specimen too small: nothing to do
        return None
    own = (sz >= .1 * sz[k]) & (p >= .5)          # other large regions that belong to the specimen
    own[k] = True
    H = hull(own[lab], .02)                       # convex hull of the specimen (enlarged by 2%)
    ins = np.bincount(lab[H], minlength=n + 1) / np.maximum(sz, 1)  # share of each region inside the hull
    bh, bw = B[:, 1] - B[:, 0] + 1, B[:, 3] - B[:, 2] + 1
    long, short = np.maximum(bh, bw), np.minimum(bh, bw)
    cand = np.flatnonzero((sz >= 12) & ~own & (ins <= .5))  # candidate marks: outside the hull, not part of the specimen
    marks = np.zeros(n + 1, bool)
    dark = a < pale
    C = np.isin(lab, cand)
    for i in cand:
        y0, y1, x0, x1 = max(B[i, 0] - 5, 0), B[i, 1] + 6, max(B[i, 2] - 5, 0), B[i, 3] + 6
        c = lab[y0:y1, x0:x1] == i
        ring = dilate(c, 4) & ~dilate(c, 2) & ~dilate(C[y0:y1, x0:x1] & ~c, 2)
        near = float((dark[y0:y1, x0:x1] & ring).sum() / max(ring.sum(), 1))      # share of the surroundings that is not paper
        # near: share of the surrounding ring that is not paper (isolated characters are surrounded by paper)
        solid = g[i] < g[k] + 25                                  # solid: as dark as the specimen
        bar = sz[i] > .8 * bh[i] * bw[i] and long[i] > 4 * short[i]  # bar: scale bar
        blob = long[i] < .22 * L and short[i] > .012 * L and sz[i] > .3 * bh[i] * bw[i]  # blob of character size
        marks[i] = p[i] < .9 if bar or blob and solid and near < .12 else p[i] < .5 if blob and near < .4 else pr[i] < .5
    for _ in range(2):                    # a character beside a removed one, on the same line and of the same height
        # characters on the same line, of the same height and next to a removed one go too (e.g. the rest of "12a")
        for j in np.flatnonzero(marks & (bh < .25 * L) & (bh > .03 * L) & (bw < 1.2 * bh)):
            o = np.minimum(B[:, 1], B[j, 1]) - np.maximum(B[:, 0], B[j, 0]) + 1
            gap = np.maximum(B[:, 2], B[j, 2]) - np.minimum(B[:, 3], B[j, 3])
            marks |= (sz >= 12) & ~own & (o > .8 * bh[j]) & (o > .8 * bh) & (gap < .5 * bh[j]) & (gap >= 0) & (bw < 1.2 * bh) & (abs(g - g[j]) < 30)
    M = marks[lab]                                # mark pixels of the first pass
    f = dark & ~dilate(M, 2)                      # second pass: all pixels darker than the paper that are not marks
    lab, n = components(f)
    sz, B, g, e = stats(lab, n, a)
    sz[0] = 0
    p = mean(lab, n, sz, r)
    ins = np.bincount(lab[H], minlength=n + 1) / np.maximum(sz, 1)
    keep = (sz > 0) & ((p >= .5) | (ins > .5) & (p >= .1))  # kept: fossil-like, or mostly inside the hull with some fossil probability
    K = keep[lab]
    return (dilate(M, 2) | dilate((lab > 0) & ~K, 2)) & ~K  # pixels to whiten (kept parts untouched)


def remove_marks(im, prob):
    """Whiten printed figure numbers, scale bars and parts of neighbouring specimens.
    prob: fossil probability of the image padded to a centred white square (see segment.prob_square)."""
    im = im.convert("L")
    w, h = im.size
    s = WORK / max(w, h)
    z = (max(1, round(w * s)), max(1, round(h * s)))   # width and height at working size
    a = np.asarray(im.resize(z, Image.Resampling.BOX if s < 1 else Image.Resampling.BILINEAR))
    v = Image.fromarray(np.asarray(prob, np.float32)).resize((WORK, WORK), Image.Resampling.BILINEAR)
    ox, oy = (WORK - z[0]) // 2, (WORK - z[1]) // 2   # remove the offset of the square padding
    m = _decide(a, np.asarray(v)[oy:oy + z[1], ox:ox + z[0]])
    if m is None or not m.any():                       # no marks found: return the image unchanged
        return im
    b = np.array(im)
    b[np.asarray(Image.fromarray(m.astype(np.uint8) * 255).resize((w, h), Image.Resampling.BILINEAR)) > 100] = 255
    return Image.fromarray(b)


# ---------------------------------------------------------------- rock matrix
def white_border(im):
    """Share of near-white pixels in the outer 3 % frame: about 1 for a cut-out on white, low for a photograph in matrix."""
    a = np.asarray(im)
    d = max(1, round(0.03 * min(a.shape)))
    m = np.ones(a.shape, bool)
    m[d:-d, d:-d] = False
    return float((a[m] >= WHITE).mean())


def cut(im, poly):
    """Whiten everything outside an outline (fractions of width and height) and crop to it with a white margin."""
    w, h = im.size
    m = Image.new("L", im.size, 0)
    ImageDraw.Draw(m).polygon([(x * w, y * h) for x, y in poly], fill=255)
    c = Image.composite(im, Image.new("L", im.size, 255), m).crop(m.getbbox())
    d = round(MARGIN * max(c.size))
    o = Image.new("L", (c.width + 2 * d, c.height + 2 * d), 255)
    o.paste(c, (d, d))
    return o


# ---------------------------------------------------------------- the fossil on white
def fossil_mask(a):
    """Boolean fossil region of a square grey image (uint8 array): pixels darker than max(Otsu, 97th percentile - 22)
    at 384 px, dilated by 4 px; everything not connected to the image border belongs to the fossil."""
    s = np.asarray(Image.fromarray(a).resize((WORK, WORK), Image.Resampling.BOX))
    d = np.pad(dilate(s < max(otsu(s), float(np.percentile(s, 97)) - 22), 4), 1)  # pad by one pixel so that the outer background is connected
    lab, _ = components(~d)
    m = (lab != lab[0, 0])[1:-1, 1:-1]   # everything not connected to the top-left corner (outer background) is fossil
    return np.asarray(Image.fromarray(m.astype(np.uint8) * 255).resize(a.shape[::-1], Image.Resampling.NEAREST)) > 127


def network_input(im):
    """The 448 x 448 grey input: the image on a white square with everything outside the fossil set to white."""
    a = np.asarray(square(im)).copy()
    a[~fossil_mask(a)] = 255
    return Image.fromarray(a)


def token_mask(a):
    """Boolean 32 x 32 grid of the patches that contain part of the fossil region of a 448 px grey array;
    all patches if the region is empty."""
    t = fossil_mask(a).reshape(GRID, PATCH, GRID, PATCH).any((1, 3))
    return t if t.any() else np.ones_like(t)
