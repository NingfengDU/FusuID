"""Outline module: training on composites and the outline tests of Supplementary Note 2 (Fig. 4, Supplementary Table 2).

No outlines were drawn for training. The specimens of the library were separated from their white background
automatically (largest dark component, bays closed), and these masks are the true outlines. Each training image is a new
composite: a specimen set into a matrix panel or synthetic texture, with neighbouring specimens, calcite veins, uneven
light, stitching borders and scale bars. Specimens: data/outline_specimens.csv (1722 for training; the 241 of three
publications withheld, column role). Matrix panels: 24 microfacies photographs from one of the source publications
(17 for training, t01.png ... t17.png; 7 withheld, w01.png ... w07.png) in the folder FUSUID_MATRIX_PANELS (not
distributed). The publication whose plates show real matrix (column real_matrix of data/library_main_mode_folds.csv)
is not used for training.

python outline.py sheet            24 training composites -> WORK/outline/composites.png (Fig. 4a)
python outline.py train            2500 steps of 12 composites -> WORK/outline/outline_head.pt
python outline.py evaluate [HEAD]  mean IoU on 400 composites of withheld specimens and panels, and on ten plate images
                                   with real matrix against reference outlines -> WORK/results/outline_iou.json
"""
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as Fn
from PIL import Image, ImageDraw, ImageFilter

import common as C
from fusuid import segment
from fusuid.model import MEAN, STD, load_backbone

S = 448
PANELS = Path(os.environ.get("FUSUID_MATRIX_PANELS", C.REPO / "matrix_panels"))
VAL_PANELS = ("w",)
OD = C.WORK / "outline"
# reference outlines of ten plate images with real matrix (per cent of width and height), drawn by a multimodal
# language model; not drawn or checked by a person
REFERENCE = {
    "Darvasites/Darvasites_0044.png": "2,60 6,42 14,28 26,14 42,6 60,6 76,12 88,24 96,40 98,52 92,66 84,78 72,88 56,93 36,92 20,84 8,72",
    "Darvasites/Darvasites_0018.png": "3,45 8,28 18,14 34,7 60,7 80,14 92,28 96,45 94,62 86,76 72,85 50,88 28,86 12,76 5,62",
    "Darvasites/Darvasites_0011.png": "3,48 12,30 26,16 44,8 62,10 80,18 92,32 97,48 94,62 84,76 66,86 44,87 24,80 10,66",
    "Darvasites/Darvasites_0019.png": "2,52 8,30 20,14 36,6 56,5 74,12 88,26 96,46 96,62 86,80 68,92 46,95 26,90 10,74",
    "Darvasites/Darvasites_0034.png": "5,50 12,30 26,16 42,8 60,9 78,17 90,32 95,50 88,66 76,78 58,84 38,82 20,73 9,62",
    "Darvasites/Darvasites_0043.png": "3,45 9,25 22,10 40,6 62,7 82,15 94,30 97,48 93,68 82,84 62,92 38,93 18,84 6,65",
    "Darvasites/Darvasites_0016.png": "9,62 15,45 24,25 38,10 55,6 72,12 84,28 92,48 97,60 90,74 76,84 58,90 38,90 20,84 11,76",
    "Darvasites/Darvasites_0020.png": "5,45 12,25 26,11 45,6 65,8 82,20 92,38 95,52 88,70 74,81 52,85 30,82 14,68",
    "Zellia/Zellia_0009.png": "5,52 10,32 22,15 40,6 60,7 78,18 90,38 94,58 88,75 74,86 56,93 38,92 20,82 9,68",
    "Darvasites/Darvasites_0009.png": "3,45 12,25 28,10 48,5 66,8 82,25 92,42 97,55 88,68 72,80 52,90 36,88 20,72 8,58"}


# ---------------------------------------------------------------- specimens on white and their masks
def _flood(d, starts):
    """4-connected flood fill of the True cells of d from the given cells."""
    H, W = d.shape
    seen = np.zeros_like(d)
    st = [(y, x) for y, x in starts if d[y, x]]
    for y, x in st:
        seen[y, x] = True
    while st:
        y, x = st.pop()
        for yy, xx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
            if 0 <= yy < H and 0 <= xx < W and d[yy, xx] and not seen[yy, xx]:
                seen[yy, xx] = True
                st.append((yy, xx))
    return seen


def specimen_mask(im):
    """Specimen on white at 160 px: Otsu threshold, dilated by one pixel; components of at least 15 % of the largest
    (which must cover 2 % of the image), dilated three times; everything not connected to the border. None if too small."""
    sm = im.copy()
    sm.thumbnail((160, 160))
    a = np.asarray(sm, np.float32)
    hist = np.bincount(a.astype(np.uint8).ravel(), minlength=256).astype(np.float64)
    p = hist / hist.sum()
    om, mu = np.cumsum(p), np.cumsum(p * np.arange(256))
    fg = a < int(np.argmax((mu[-1] * om - mu) ** 2 / (om * (1 - om) + 1e-12)))
    d = fg.copy()
    d[1:] |= fg[:-1]
    d[:-1] |= fg[1:]
    d[:, 1:] |= fg[:, :-1]
    d[:, :-1] |= fg[:, 1:]
    H, W = d.shape
    lab = np.zeros((H, W), np.int32)
    sizes = [0]
    for y0 in range(H):
        for x0 in range(W):
            if d[y0, x0] and not lab[y0, x0]:
                c = _flood(d & (lab == 0), [(y0, x0)])
                lab[c] = len(sizes)
                sizes.append(int(c.sum()))
    best = max(sizes)
    if best < 0.02 * H * W:
        return None
    keep = np.isin(lab, [i for i, n in enumerate(sizes) if i and n >= 0.15 * best])
    for _ in range(3):
        k2 = keep.copy()
        k2[1:] |= keep[:-1]
        k2[:-1] |= keep[1:]
        k2[:, 1:] |= keep[:, :-1]
        k2[:, :-1] |= keep[:, 1:]
        keep = k2
    border = [(y, x) for y in range(H) for x in (0, W - 1)] + [(y, x) for x in range(W) for y in (0, H - 1)]
    bg = _flood(~keep, border)
    m = Image.fromarray(((~bg) * 255).astype(np.uint8)).resize(im.size, Image.Resampling.NEAREST)
    return np.asarray(m) > 127


def morph(m, r):
    """Binary dilation (r > 0) or erosion (r < 0) with a square of radius |r|."""
    k = 2 * abs(r) + 1
    a = np.pad(m if r > 0 else ~m, abs(r) + 1, constant_values=r < 0).astype(np.int32)
    for ax in (0, 1):                                  # running sums, one axis after the other
        c = np.cumsum(a, ax)
        c = np.concatenate([np.zeros_like(np.take(c, [0], ax)), c], ax)
        n = c.shape[ax]
        a = (np.take(c, range(k, n), ax) - np.take(c, range(n - k), ax) > 0).astype(np.int32)
    a = a[1:-1, 1:-1] > 0
    return a if r > 0 else ~a


def specimen(r):
    """Specimen on white (448 px canvas) and its tight mask (bays closed), or None."""
    im = C.pp.grey(C.LIBRARY / r["file"])
    im.thumbnail((S, S), Image.Resampling.LANCZOS)
    m = specimen_mask(im)
    if m is None or m.mean() < .04:
        return None
    u = max(1, round(3 * max(im.size) / 160))
    t = morph(morph(np.pad(m, 20), 8), -8 - u)[20:-20, 20:-20]    # close bays, undo the dilation of specimen_mask
    a = np.asarray(im).copy()
    a[~m] = 255
    A, B = np.full((S, S), 255, np.uint8), np.zeros((S, S), bool)
    A[:a.shape[0], :a.shape[1]] = a
    B[:a.shape[0], :a.shape[1]] = t
    return A, B


def specimens():
    """(role, specimen, mask) cropped to the specimen, in the order of data/outline_specimens.csv; cached."""
    f = OD / "specimens.npz"
    rows = C.rd(C.DATA / "outline_specimens.csv")
    if not f.exists():
        OD.mkdir(parents=True, exist_ok=True)
        with ProcessPoolExecutor(4) as ex:
            I, M, Q = zip(*[(*x, r["role"]) for x, r in zip(ex.map(specimen, rows, chunksize=16), rows) if x])
        np.savez_compressed(f, I=np.stack(I), M=np.packbits(np.stack(M), -1), Q=np.array(Q))
    z = np.load(f)
    out = []
    for a, m, q in zip(z["I"], np.unpackbits(z["M"], -1).astype(bool), z["Q"]):
        ys, xs = np.where(m | (a < 250))
        b = (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)
        out.append((str(q), Image.fromarray(a).crop(b), Image.fromarray(m.astype(np.uint8) * 255).crop(b)))
    return out


def split():
    """Training specimens, training panels, withheld specimens, withheld panels."""
    L = specimens()
    P = sorted(PANELS.glob("*.png"))
    panels = lambda v: [Image.open(p).convert("L") for p in P if p.name.startswith(VAL_PANELS) == v]
    return [x for x in L if x[0] != "validation"], panels(False), [x for x in L if x[0] == "validation"], panels(True)


# ---------------------------------------------------------------- composites
def noise(rng, w, h, base, octaves=4):
    """Smooth random field, mean 0, sd 1."""
    o = np.zeros((h, w), np.float32)
    for i in range(octaves):
        k = base * 2 ** i
        g = rng.normal(size=(max(2, round(k * h / w)), max(2, k))).astype(np.float32)
        o += np.asarray(Image.fromarray(g).resize((w, h), Image.Resampling.BICUBIC)) / 1.6 ** i
    return (o - o.mean()) / (o.std() + 1e-6)


def background(rng, B, w, h):
    """Matrix: a random part of a panel, synthetic texture, or a mixture; sometimes sparry cement."""
    def panel():
        q = B[rng.integers(len(B))]
        s = rng.uniform(.45, 1)
        cw, ch = max(8, int(q.width * s)), max(8, int(q.height * s))
        x, y = rng.integers(q.width - cw + 1), rng.integers(q.height - ch + 1)
        q = q.crop((x, y, x + cw, y + ch))
        if rng.random() < .5:
            q = q.transpose(Image.Transpose.ROTATE_90)
        if rng.random() < .5:
            q = q.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        return np.asarray(q.resize((w, h), Image.Resampling.BICUBIC), np.float32)

    def texture():
        return rng.uniform(90, 170) + rng.uniform(15, 45) * noise(rng, w, h, int(rng.integers(4, 60)), 5) + rng.uniform(5, 30) * rng.normal(size=(h, w))

    u = rng.random()
    a = panel() if u < .55 else texture() if u < .75 else np.where(noise(rng, w, h, int(rng.integers(2, 6)), 2) > rng.normal(0, .5), panel(), panel() if rng.random() < .6 else texture())
    if rng.random() < .4:                              # sparry cement or open space
        a = np.where(noise(rng, w, h, int(rng.integers(2, 12)), 3) > rng.uniform(.7, 1.6), rng.uniform(215, 255) + 6 * rng.normal(size=(h, w)), a)
    return a + rng.uniform(0, 18) * rng.normal(size=(h, w)) + rng.uniform(-25, 25)


def put(a, m, fo, ms, rng, size, cx, cy, ang):
    """Set a specimen into the array a (in place): multiplied outside its mask (no white halo), replaced inside, chambers
    partly filled with sediment in 30 % of cases. m (cells still free) is updated; returns the mask of the specimen."""
    H, W = a.shape
    k = size / max(fo.size)
    n = (max(4, round(fo.width * k)), max(4, round(fo.height * k)))
    f, s = fo.resize(n, Image.Resampling.BILINEAR), ms.resize(n, Image.Resampling.BILINEAR)
    if rng.random() < .5:
        f, s = f.transpose(Image.Transpose.FLIP_LEFT_RIGHT), s.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    if rng.random() < .5:
        f, s = f.transpose(Image.Transpose.FLIP_TOP_BOTTOM), s.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
    f, s = f.rotate(ang, Image.Resampling.BILINEAR, True, fillcolor=255), s.rotate(ang, Image.Resampling.BILINEAR, True, fillcolor=0)
    x, y = round(cx * W - f.width / 2), round(cy * H - f.height / 2)
    Fi, Ma = Image.new("L", (W, H), 255), Image.new("L", (W, H), 0)
    Fi.paste(f, (x, y))
    Ma.paste(s, (x, y))
    Fi = np.asarray(Fi, np.float32)
    Ma = np.asarray(Ma, np.float32) / 255
    Fi = 255 * (Fi / 255) ** rng.uniform(.6, 1.6)
    t = np.minimum(Fi, rng.uniform(200, 255) + 8 * rng.normal(size=(H, W)))
    if rng.random() < .3:                              # chambers partly filled with sediment
        t = np.where((Fi > 170) & (noise(rng, W, H, 8, 3) > rng.uniform(0, 1.2)), a, t)
    a[:] = Ma * t + (1 - Ma) * a * (Fi / 255)
    m &= Ma < .5
    return Ma >= .5


def compose(rng, L, B):
    """One photograph-like composite (448 x 448, padded white) and the mask of its main specimen."""
    w = S
    h = int(min(S, w / rng.uniform(1.0, 2.9)))
    a = background(rng, B, w, h).astype(np.float32)
    free = np.ones((h, w), bool)
    _, f, s = L[rng.integers(len(L))]
    ang = rng.normal(0, 8) if rng.random() < .85 else rng.uniform(0, 180)
    c, d = abs(math.cos(math.radians(ang))), abs(math.sin(math.radians(ang)))
    q = f.height / f.width
    big = min(w * rng.uniform(.5, 1.08), h * rng.uniform(.55, 1.12) / (q * c + d + 1e-6) if f.width >= f.height else h * rng.uniform(.6, 1.1))
    for _ in range(rng.choice([0, 1, 2, 3, 5], p=[.25, .25, .25, .15, .1])):   # other specimens, mostly cut by the frame
        _, f2, s2 = L[rng.integers(len(L))]
        e = rng.integers(4)
        p, o = rng.random(), rng.uniform(-.05, .12)
        cx, cy = [(p, o), (p, 1 - o), (o, p), (1 - o, p)][e]
        put(a, free, f2, s2, rng, big * rng.uniform(.2, .8), cx, cy, rng.uniform(0, 360))
    m = put(a, free, f, s, rng, big, rng.normal(.5, .05), rng.normal(.5, .06), ang)
    v = Image.new("L", (w, h), 0)
    D = ImageDraw.Draw(v)
    for _ in range(rng.choice([0, 1, 2, 4], p=[.45, .25, .2, .1])):            # calcite veins cut everything
        x, y, t = rng.random() * w, rng.random() * h, rng.random() * math.pi
        P = [(x + r * math.cos(t) + rng.normal(0, 5), y + r * math.sin(t) + rng.normal(0, 5)) for r in range(-500, 501, 40)]
        D.line(P, fill=255, width=int(rng.integers(1, 12)), joint="curve")
    v = np.asarray(v.filter(ImageFilter.GaussianBlur(1)), np.float32) / 255
    a = a * (1 - v) + v * rng.uniform(220, 255)
    if rng.random() < .25:                                                      # uneven light
        a += rng.uniform(20, 70) * noise(rng, w, h, 2, 1)
    if rng.random() < .05:                                                      # a cut-out on white stays possible
        a = np.where(morph(m, 2), a, 255)
    lo, hi = rng.uniform(0, 80), rng.uniform(215, 255)
    a = lo + np.clip(a, 0, 255) / 255 * (hi - lo) if rng.random() < .6 else a
    im = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    D = ImageDraw.Draw(im)
    if rng.random() < .3:
        im = im.filter(ImageFilter.GaussianBlur(rng.uniform(.3, 1.6)))
        D = ImageDraw.Draw(im)
    if rng.random() < .35:                                                      # stitching border
        c = int(rng.choice([70, 85, 255]))
        t, u = int(rng.integers(3, 25)), int(rng.integers(0, 15))
        e = [[(0, 0), (w, 0), (w, u), (0, t)], [(0, h), (w, h), (w, h - t), (0, h - u)], [(0, 0), (0, h), (u, h), (t, 0)], [(w, 0), (w, h), (w - t, h), (w - u, 0)]][rng.integers(4)]
        D.polygon(e, fill=c)
        z = Image.new("L", (w, h), 0)
        ImageDraw.Draw(z).polygon(e, fill=255)
        m &= np.asarray(z) == 0
    if rng.random() < .6:                                                       # scale bar
        bw = int(rng.integers(40, 110))
        D.rectangle((w - bw - 2, h - 12, w - 2, h - 2), fill=255)
        D.line((w - bw, h - 3, w - 4, h - 3), fill=0)
        D.text((w - bw // 2 - 12, h - 13), "500 um", fill=0)
    X, Y = Image.new("L", (S, S), 255), np.zeros((S, S), bool)
    o = (S - h) // 2
    X.paste(im, (0, o))
    Y[o:o + h] = m
    return np.asarray(X), Y


# ---------------------------------------------------------------- training and evaluation
def to_batch(X, dev):
    x = torch.from_numpy(np.stack(X)).to(dev).float()[:, None].expand(-1, 3, -1, -1) / 255
    return (x - torch.tensor(MEAN, device=dev)[:, None, None]) / torch.tensor(STD, device=dev)[:, None, None]


def iou(a, b):
    return float((a & b).sum() / max(1, (a | b).sum()))


def raster(poly, w=S, h=S):
    m = Image.new("L", (w, h), 0)
    ImageDraw.Draw(m).polygon([(x * w, y * h) for x, y in poly], fill=255)
    return np.asarray(m) > 127


def sheet():
    tl, tb, _, _ = split()
    W = Image.new("L", (6 * 300, 4 * 300), 255)
    for i in range(24):
        x, y = compose(np.random.default_rng([3, i]), tl, tb)
        x = x.copy()
        x[morph(y, 2) & ~y] = 255
        x[morph(y, 4) & ~morph(y, 2)] = 0
        W.paste(Image.fromarray(x).resize((295, 295)), (i % 6 * 300, i // 6 * 300))
    OD.mkdir(parents=True, exist_ok=True)
    W.save(OD / "composites.png")


def train(steps=2500, bs=12):
    torch.manual_seed(0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tl, tb, _, _ = split()
    print("training specimens", len(tl), "matrix panels", len(tb), flush=True)
    b = load_backbone().to(dev).eval()
    h = segment.SegHead().to(dev)
    opt = torch.optim.AdamW(h.parameters(), 1e-3, weight_decay=.01)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, steps, pct_start=.1)
    sc = torch.amp.GradScaler(enabled=dev == "cuda")
    t0, run = time.time(), []
    with ThreadPoolExecutor(4) as ex:
        job = lambda i: [ex.submit(compose, np.random.default_rng([7, i, j]), tl, tb) for j in range(bs)]
        Q = [job(i) for i in range(3)]
        for i in range(steps):
            R = [f.result() for f in Q.pop(0)]
            Q.append(job(i + 3))
            x = to_batch([r[0] for r in R], dev)
            y = Fn.adaptive_avg_pool2d(torch.from_numpy(np.stack([r[1] for r in R])).to(dev).float()[:, None], 128)
            with torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"):
                z = h(segment._feats(b, x))
            z = z.float()
            p = z.sigmoid()
            dice = 1 - (2 * (p * y).sum((1, 2, 3)) + 1) / (p.sum((1, 2, 3)) + y.sum((1, 2, 3)) + 1)
            loss = Fn.binary_cross_entropy_with_logits(z, y) + dice.mean()
            opt.zero_grad()
            sc.scale(loss).backward()
            sc.step(opt)
            sc.update()
            sch.step()
            run.append(loss.item())
            if (i + 1) % 250 == 0:
                print(i + 1, round(float(np.mean(run[-250:])), 4), round(time.time() - t0), "s", flush=True)
    OD.mkdir(parents=True, exist_ok=True)
    torch.save({"state": h.state_dict()}, OD / "outline_head.pt")


def evaluate(head=None):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    b = load_backbone().to(dev).eval()
    h = segment.load_head(head or OD / "outline_head.pt", dev)
    _, _, vl, vb = split()
    r = {"withheld_specimens": len(vl), "withheld_panels": len(vb)}
    J = []
    for i in range(400):
        x, y = compose(np.random.default_rng([11, i]), vl, vb)
        if y.mean() < .01:
            continue
        p = segment._polygon(segment._pick(segment.prob_map(b, h, Image.fromarray(x))))
        J.append(iou(raster(p), y) if p else 0.)
    J = np.array(J)
    r["composites"] = {"n": len(J), "mean_iou": float(J.mean()), "median_iou": float(np.median(J)), "share_over_0.8": float((J > .8).mean())}
    J, K = [], []
    for f, o in REFERENCE.items():
        im = C.pp.grey(C.LIBRARY / f)
        w, hh = im.size
        s = max(w, hh)
        c = Image.new("L", (s, s), 255)
        ox, oy = (s - w) // 2, (s - hh) // 2
        c.paste(im, (ox, oy))
        g = [((float(u.split(",")[0]) / 100 * w + ox) / s, (float(u.split(",")[1]) / 100 * hh + oy) / s) for u in o.split()]
        y = raster(g)
        p = segment._polygon(segment._pick(segment.prob_map(b, h, c)))
        J.append(iou(raster(p), y) if p else 0.)
        e = np.zeros((S, S), bool)
        e[round(oy / s * S):round((oy + hh) / s * S), round(ox / s * S):round((ox + w) / s * S)] = True
        K.append(iou(e, y))                            # the whole image taken as the fossil
    r["real_matrix_10"] = {"mean_iou": float(np.mean(J)), "min_iou": float(np.min(J)), "whole_image_iou": float(np.mean(K))}
    C.dump(r, C.WORK / "results" / "outline_iou.json")
    print(json.dumps(r, indent=1))


if __name__ == "__main__":
    c = sys.argv[1]
    sheet() if c == "sheet" else train() if c == "train" else evaluate(sys.argv[2] if len(sys.argv) > 2 else None)
