"""Effect of rock matrix and of the automatic outline (Section 4.4, Fig. 9d, Supplementary Note 2, Supplementary Table 2),
with the five fold models, each on the test images of its fold. The images of the publication whose plates show real
matrix (column real_matrix of data/library_main_mode_folds.csv) are left out.

python matrix_test.py outline     plate images on white, unchanged and outlined automatically (1954); the 241 specimens
                                  of the publications withheld from the outline head, on white, set into withheld matrix
                                  panels (outline.py), in matrix with the automatic outline and with the true outline
python matrix_test.py rim         specimens pasted unchanged on matrix reaching a little beyond the fossil, on white
                                  and on plain grey (1940); matrix patches from the folder FUSUID_MATRIX_PATCHES
python matrix_test.py stats       accuracies with 95 % intervals over plates and paired differences
Writes WORK/results/matrix_<test>_probs.npz, matrix_stats.json, table_s2_outline.csv.
"""
import os
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

import common as C
import outline as O
from explain import fossil_region, wiper
from fusuid import preprocess as pp, segment
from fusuid.model import load_backbone
from fusuid.predictor import FLIPS
from train import NORM, load

PATCHES = Path(os.environ.get("FUSUID_MATRIX_PATCHES", C.REPO / "matrix_patches"))
R = C.WORK / "results"


@torch.no_grad()
def run_fold(net, genera, ims, dev):
    """Genus probabilities as in the tool: mean over four flips, the patch tokens recomputed for each flipped view."""
    out = []
    for i in range(0, len(ims), 16):
        arr = [np.asarray(im.convert("L")) for im in ims[i:i + 16]]
        p = 0
        for f in FLIPS:
            x = torch.stack([NORM(Image.fromarray(np.ascontiguousarray(f(a))).convert("RGB")) for a in arr]).to(dev)
            m = torch.stack([torch.from_numpy(pp.token_mask(np.ascontiguousarray(f(a)))) for a in arr]).to(dev)
            with torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"):
                p = p + net(x, m).float().softmax(-1)
        out.append((p / 4).cpu().numpy())
    return np.concatenate(out)


def outline_test():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    b = load_backbone().to(dev).eval()
    head = segment.load_head(C.WEIGHTS / "outline_head.pt", dev)
    wipe = lambda im: pp.remove_marks(im, segment.prob_square(b, head, im))
    val = {r["file"] for r in C.rd(C.DATA / "outline_specimens.csv") if r["role"] == "validation"}
    _, _, _, panels = O.split()

    def auto(im):                                       # automatic outline, otherwise mark removal only
        p = segment.outline(b, head, im)
        return (pp.square(pp.cut(im, p)), p) if p else (pp.network_input(wipe(im)), None)

    keys = ("white, as is", "white, auto", "matrix, on white", "matrix, as is", "matrix, auto", "matrix, true outline")
    A = {k: [] for k in keys}
    YW, YM, FW, FM, J, lost = [], [], [], [], [], 0
    rows = C.library()
    for k in C.FOLDS:
        net, genera, _ = load(C.WORK / "runs" / "main" / f"fold_{k}" / "model.pt", dev)
        I = {x: [] for x in keys}
        rng = np.random.default_rng(k)
        for r in [r for r in rows if r["fold"] == k and r["real_matrix"] == "0"]:
            im = pp.grey(r["path"])
            white = pp.network_input(wipe(im))
            I["white, as is"].append(white)
            q, p = auto(im)
            lost += p is None
            I["white, auto"].append(q)
            YW.append(genera.index(r["genus"]))
            FW.append(r["file"])
            x = O.specimen(r) if r["file"] in val else None
            if x is None:
                continue
            a, m = x
            ys, xs = np.where(m | (a < 250))
            bx = (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)
            fo, ms = Image.fromarray(a).crop(bx), Image.fromarray(m.astype(np.uint8) * 255).crop(bx)
            W = 896
            H = int(min(W, W * max(.4, 1.5 * fo.height / fo.width)))
            g = np.clip(O.background(rng, panels, W, H), 0, 255).astype(np.float32)
            t = O.put(g, np.ones((H, W), bool), fo, ms, rng, min(.8 * W, .8 * H * max(1, fo.width / fo.height)), .5, .5, rng.normal(0, 5))
            ph = Image.fromarray(np.clip(g, 0, 255).astype(np.uint8))
            q, p = auto(ph)
            I["matrix, on white"].append(white)
            I["matrix, as is"].append(pp.square(wipe(ph)))
            I["matrix, auto"].append(q)
            J.append(O.iou(O.raster(p, W, H), t) if p else 0.)
            w = np.asarray(ph).copy()
            w[~t] = 255
            ys, xs = np.where(t)
            I["matrix, true outline"].append(pp.square(Image.fromarray(w).crop((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))))
            YM.append(genera.index(r["genus"]))
            FM.append(r["file"])
        for x in keys:
            A[x].append(run_fold(net, genera, I[x], dev))
        print("fold", k, flush=True)
        del net
        torch.cuda.empty_cache()
    np.savez_compressed(R / "matrix_outline_probs.npz", files_white=np.array(FW), files_matrix=np.array(FM), y_white=np.array(YW), y_matrix=np.array(YM),
                        iou=np.array(J), no_outline_on_white=lost, **{x.replace(", ", "|"): np.concatenate(v).astype(np.float32) for x, v in A.items()})


def tiled(B, rng):
    """448 px matrix: one random patch at 112 px, tiled 4 x 4 with mirroring."""
    t = 112
    c = Image.new("L", (448, 448))
    q = B[rng.integers(len(B))].resize((t, t), Image.Resampling.LANCZOS)
    for j in range(4):
        for i in range(4):
            z = q
            if i % 2:
                z = ImageOps.mirror(z)
            if j % 2:
                z = ImageOps.flip(z)
            c.paste(z, (i * t, j * t))
    return np.asarray(c)


def paste(canvas, spec, bg):
    """Fossil at 85 % scale on bg inside its bounding box widened by 15 % (8 % sideways); bg None = white."""
    if spec.mean() < .02:
        return None
    f = lambda a, r, v: np.asarray(ImageOps.expand(Image.fromarray(a).resize((380, 380), r), 34, v))
    c, s = f(canvas, Image.Resampling.LANCZOS, 255), f(spec.astype(np.uint8) * 255, Image.Resampling.NEAREST, 0) > 127
    o = np.full((448, 448), 255, np.uint8)
    if bg is not None:
        ys, xs = np.where(s)
        dy, dx = int(.15 * np.ptp(ys)), int(.08 * np.ptp(xs))
        sl = (slice(max(0, ys.min() - dy), ys.max() + dy), slice(max(0, xs.min() - dx), xs.max() + dx))
        o[sl] = bg[sl] if isinstance(bg, np.ndarray) else bg
    o[s] = c[s]
    return Image.fromarray(o)


def rim():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    B = [Image.open(p).convert("L") for p in sorted(PATCHES.glob("*.png"))]
    wipe = wiper()
    rows = C.library()
    acc, used, Y = {}, [], []
    for k in C.FOLDS:
        net, genera, _ = load(C.WORK / "runs" / "main" / f"fold_{k}" / "model.pt", dev)
        rng = np.random.default_rng(k)
        te = [r for r in rows if r["fold"] == k and r["real_matrix"] == "0"]
        regions = [fossil_region(r["path"], wipe(pp.grey(r["path"]))) for r in te]
        S = {"tool input": C.images(te)[0]}
        keep = np.ones(len(te), bool)
        for x in ("white", "matrix", "grey"):
            S[x] = [paste(c, s, None if x == "white" else 150 if x == "grey" else tiled(B, rng)) for c, s in regions]
            keep &= np.array([v is not None for v in S[x]])
        Y += [genera.index(r["genus"]) for r, q in zip(te, keep) if q]
        used += [r["file"] for r, q in zip(te, keep) if q]
        for x, v in S.items():
            acc.setdefault(x, []).append(run_fold(net, genera, [i for i, q in zip(v, keep) if q], dev))
        print("fold", k, flush=True)
        del net
        torch.cuda.empty_cache()
    np.savez_compressed(R / "matrix_rim_probs.npz", files=np.array(used), y=np.array(Y), **{x.replace(" ", "_"): np.concatenate(v).astype(np.float32) for x, v in acc.items()})


def stats():
    plate = {r["file"]: C.plate(r) for r in C.library()}

    def block(z, keys, y, files, pairs):
        B = C.draws([plate[str(f)] for f in files])
        H = {k: {"top1": (z[k].argmax(1) == y).astype(float), "top3": C.top3(y, z[k]).astype(float)} for k in keys}
        ci = lambda v: [float(v.mean()), *map(float, np.percentile([v[s].mean() for s in B], [2.5, 97.5]))]
        out = {"n": len(y)}
        for k in keys:
            out[k] = {m: ci(v) for m, v in H[k].items()}
        for a, b in pairs:
            out[f"{a} minus {b}"] = {m: ci(H[a][m] - H[b][m]) for m in ("top1", "top3")}
        return out

    z = np.load(R / "matrix_outline_probs.npz")
    out = {"white": block(z, ["white|as is", "white|auto"], z["y_white"], z["files_white"], [("white|auto", "white|as is")])}
    k = ["matrix|on white", "matrix|as is", "matrix|auto", "matrix|true outline"]
    out["matrix"] = block(z, k, z["y_matrix"], z["files_matrix"], [(k[1], k[0]), (k[2], k[1]), (k[3], k[1]), (k[2], k[3])])
    out["matrix"]["iou_mean"] = float(z["iou"].mean())
    q = np.load(R / "matrix_rim_probs.npz")
    out["rim"] = block(q, ["tool_input", "white", "matrix", "grey"], q["y"], q["files"], [("matrix", "white"), ("grey", "white")])
    C.dump(out, R / "matrix_stats.json")
    f = lambda d: f"{d['top1'][0]:.3f} ({d['top1'][1]:.3f}-{d['top1'][2]:.3f}) / {d['top3'][0]:.3f}"
    T = [[f"Plate images on white, {l}", out["white"]["n"], f(out["white"][x])] for x, l in (("white|as is", "unchanged"), ("white|auto", "automatic outline"))]
    T += [[f"Specimens of withheld publications, {l}", out["matrix"]["n"], f(out["matrix"][x])] for x, l in
          (("matrix|on white", "on white"), ("matrix|as is", "in matrix without outline"), ("matrix|auto", "in matrix, automatic outline"), ("matrix|true outline", "in matrix, true outline"))]
    T += [[f"Specimens pasted on a narrow rim, {l}", out["rim"]["n"], f(out["rim"][x])] for x, l in (("white", "on white"), ("matrix", "on matrix"), ("grey", "on grey"))]
    C.wcsv(R / "table_s2_outline.csv", ["test", "images", "accuracy (95% CI) / top-3"], T)
    for r in T:
        print(*r, sep="\t")
    for s in ("white", "matrix", "rim"):
        print(s, {x: v for x, v in out[s].items() if "minus" in x})
    print("IoU", out["matrix"]["iou_mean"])


if __name__ == "__main__":
    {"outline": outline_test, "rim": rim, "stats": stats}[sys.argv[1]]()
