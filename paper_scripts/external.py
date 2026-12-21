"""External image sets (Section 4.6, Supplementary Note 1, Supplementary Table 1).

python external.py crops                  cut the 78 Turkish crops from the figures of Akbas and Okuyucu (2022)
                                          (figN.png in the folder FUSUID_TURKEY) -> WORK/turkey/
python external.py duplicates             the two duplicate checks of every OFM image against the library
                                          -> WORK/results/ofm_duplicate_check.csv (the values used are in data/)
python external.py score RUN SET          genus probabilities of the model WORK/runs/RUN/all on SET (ofm_test or turkey;
                                          prepare.py SET first) -> WORK/runs/RUN/all/SET_probs.npz
python external.py report                 Supplementary Table 1 -> WORK/results/external.json, table_s1_external.csv

Models: OFM was scored with a model trained on the library alone, before OFM images entered training:
  python train.py library_only --fold all --variant no_white --no-ofm
(all patch tokens, background not set to white, no OFM). The Turkish plates were scored with the released model
(train.py main --fold all), with the same network fed all patch tokens (--variant all_patches), with the model
trained on the library alone, and with all patch tokens and the background not set to white (--variant no_white).
"""
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as Fn
from PIL import Image

import common as C

LIMIT = 0.75                      # an OFM image is left out if either check reaches this correlation with a library image
TURKEY = Path(os.environ.get("FUSUID_TURKEY", C.REPO / "turkey"))
TABLE = [("OFM, strict rule (the images used for training in the released model)", "library_only", "ofm_test", "strict"),
         ("OFM, main result (possible duplicates left out, correlation limit 0.75)", "library_only", "ofm_test", "used"),
         ("OFM, species not in the library", "library_only", "ofm_test", "new_species"),
         ("OFM, correlation limit 0.70", "library_only", "ofm_test", "limit_0.70"),
         ("OFM, nothing left out", "library_only", "ofm_test", "all"),
         ("Plates from Turkey, released model", "main", "turkey", "all"),
         ("Plates from Turkey, all patch tokens", "all_patches", "turkey", "all"),
         ("Plates from Turkey, model trained without OFM images", "library_only", "turkey", "all"),
         ("Plates from Turkey, all patch tokens, without the white background", "no_white", "turkey", "all")]


def crops():
    out = C.WORK / "turkey"
    out.mkdir(parents=True, exist_ok=True)
    for r in C.rd(C.DATA / "turkey_crops.csv"):
        im = Image.open(TURKEY / f"fig{r['figure']}.png").convert("L")
        x0, y0, x1, y1 = map(int, r["box"].split())
        p = 24                                                  # margin around the box of the specimen
        im.crop((max(0, x0 - p), max(0, y0 - p), min(im.width, x1 + p), min(im.height, y1 + p))).save(out / r["file"])
    print("written", out)


# ---------------------------------------------------------------- duplicate checks
W, H, K = 160, 80, 20             # canonical size; candidates per image
SCALES = (.92, .96, 1., 1.04, 1.08)


def rank(g):
    """Fossil-sized crop, long axis horizontal, 160 x 80, grey values replaced by their rank (contrast-free)."""
    if g.shape[0] > g.shape[1]:
        g = g.T
    a = np.asarray(Image.fromarray(g.astype(np.uint8)).resize((W, H), Image.Resampling.BILINEAR), np.float32).ravel()
    r = np.empty_like(a)
    r[a.argsort(kind="stable")] = np.arange(a.size)
    return (r / a.size - .5).reshape(H, W)


def canon_input(im):
    """Check 1: prepared input (figure numbers removed), cropped between the 0.2 and 99.8 % points of the dark pixels."""
    g = np.asarray(im.convert("L"), np.float32)
    ys, xs = np.nonzero(g < 235)
    if not len(ys):
        return np.zeros((H, W), np.float32)
    y0, y1 = np.percentile(ys, [.2, 99.8]).astype(int)
    x0, x1 = np.percentile(xs, [.2, 99.8]).astype(int)
    return rank(g[y0:y1 + 1, x0:x1 + 1])


def canon_file(path):
    """Check 2: original file, cropped to its dark pixels."""
    g = np.asarray(Image.open(path).convert("L"), np.float32)
    m = g < 200
    if m.sum() < 50:
        m = g < 250
    ys, xs = np.nonzero(m)
    return rank(g[ys.min():ys.max() + 1, xs.min():xs.max() + 1])


@torch.no_grad()
def embed(net, ims, dev):
    """Normalised [CLS | mean patch token] features of the pretrained DINOv2 at 224 px (to choose candidates)."""
    from fusuid.model import MEAN, STD
    m, s = (torch.tensor(v, device=dev).view(1, 3, 1, 1) for v in (MEAN, STD))
    E = []
    for i in range(0, len(ims), 64):
        b = torch.stack([torch.from_numpy(np.array(_square224(im))) for im in ims[i:i + 64]]).to(dev).permute(0, 3, 1, 2).float() / 255
        with torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"):
            t = net.forward_features((b - m) / s)
        E.append(Fn.normalize(torch.cat([t["x_norm_clstoken"], t["x_norm_patchtokens"].mean(1)], 1).float(), dim=1))
    return torch.cat(E)


def _square224(im):
    im = im.convert("L")
    im.thumbnail((224, 224), Image.Resampling.LANCZOS)
    c = Image.new("L", (224, 224), 255)
    c.paste(im, ((224 - im.width) // 2, (224 - im.height) // 2))
    return c.convert("RGB")


@torch.no_grad()
def best_shifted(a, B):
    """Check 1: highest correlation of a with each candidate in B over four flips, 5 x 5 scales (+-8 %) and shifts up to 10 px."""
    V = []
    for f in ([], [2], [1], [1, 2]):
        v = torch.flip(a[None], f) if f else a[None]
        for sy in SCALES:
            for sx in SCALES:
                g = Fn.affine_grid(torch.tensor([[[sx, 0, 0], [0, sy, 0]]], device=a.device, dtype=torch.float32), (1, 1, H, W), align_corners=False)
                V.append(Fn.grid_sample(v[None], g, padding_mode="border", align_corners=False)[0, 0])
    V = torch.stack(V)
    n = lambda t: (t - t.mean((1, 2), keepdim=True)) / ((t - t.mean((1, 2), keepdim=True)).flatten(1).norm(dim=1)[:, None, None] + 1e-6)
    Cc = torch.fft.irfft2(torch.fft.rfft2(n(V))[:, None] * torch.fft.rfft2(n(B))[None].conj(), s=(H, W))
    z = torch.cat([Cc[..., :11], Cc[..., -10:]], -1)
    z = torch.cat([z[..., :11, :], z[..., -10:, :]], -2)
    return z.amax((0, 2, 3))


def ncc4(a, b):
    """Check 2: highest normalised cross-correlation over four flips, without shifts."""
    def ncc(u, v):
        u, v = u - u.mean(), v - v.mean()
        return float((u * v).sum() / (np.sqrt((u * u).sum() * (v * v).sum()) + 1e-9))
    return max(ncc(a, b), ncc(a, b[:, ::-1]), ncc(a, b[::-1]), ncc(a, b[::-1, ::-1]))


def duplicates():
    from fusuid.model import load_backbone
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = load_backbone().to(dev).eval()
    lib = C.library("extended")
    ofm = C.external("ofm_test")
    li, _ = C.images(lib)                                      # prepared library inputs
    oi, _ = C.images(ofm)                                      # prepared OFM inputs (prepare.py ofm_test)
    S1 = embed(net, oi, dev) @ embed(net, li, dev).T
    L1 = torch.from_numpy(np.stack([canon_input(i) for i in li])).to(dev)
    S2 = embed(net, [Image.open(r["path"]) for r in ofm], dev) @ embed(net, [Image.open(r["path"]) for r in lib], dev).T
    L2 = {}
    out = []
    for i, r in enumerate(ofm):
        J = S1[i].topk(K).indices
        v = best_shifted(torch.from_numpy(canon_input(oi[i])).to(dev), L1[J])
        j1 = int(J[int(v.argmax())])
        a = canon_file(r["path"])
        c2 = []
        for j in S2[i].topk(K).indices.tolist():
            if j not in L2:
                L2[j] = canon_file(lib[j]["path"])
            c2.append((ncc4(a, L2[j]), j))
        v2, j2 = max(c2)
        out.append([r["OFM_file"], r["genus"], r["species"], round(float(v.max()), 4), lib[j1]["genus"], round(v2, 4), lib[j2]["genus"]])
        if i % 200 == 0:
            print(i, len(ofm), flush=True)
    C.wcsv(C.WORK / "results" / "ofm_duplicate_check.csv", ["OFM_file", "genus", "species", "corr", "corr_library_genus", "ncc", "ncc_library_genus"], out)


# ---------------------------------------------------------------- scores
def score(run, name):
    from train import load, predict
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    d = C.WORK / "runs" / run / "all"
    net, genera, white = load(d / "model.pt", dev)
    rows = [r for r in C.external(name) if r["genus"] in genera]
    ims, mks = C.images(rows, white)
    P, _ = predict(net, ims, mks, dev)
    np.savez_compressed(d / f"{name}_probs.npz", P=P.astype(np.float32), files=np.array([r["file"] for r in rows]), genera=np.array(genera))
    print(run, name, C.scores(np.array([genera.index(r["genus"]) for r in rows]), P))


def subsets(rows):
    lib = C.library("main")
    known = {r["genus"] for r in lib}
    species = {r["species"].lower().split(" cf")[0].strip() for r in lib}
    strict = {r["OFM_file"] for r in C.rd(C.DATA / "ofm_training_images.csv") if r["main_mode"] == "1"}
    corr = np.array([r.get("corr", 0) for r in rows], float)
    ncc = np.array([r.get("ncc", 0) for r in rows], float)
    used = (corr < LIMIT) & (ncc < LIMIT)
    return {"all": np.ones(len(rows), bool), "used": used, "limit_0.70": used & (corr < 0.70),
            "new_species": used & np.array([r.get("species", "").lower() not in species for r in rows]),
            "strict": np.array([r.get("OFM_file") in strict and r["genus"] in known for r in rows])}


def report():
    out, table = {}, []
    for label, run, name, part in TABLE:
        f = C.WORK / "runs" / run / "all" / f"{name}_probs.npz"
        if not f.exists():
            print("missing", f)
            continue
        z = np.load(f)
        G = [str(g) for g in z["genera"]]
        rows = {r["file"]: r for r in C.external(name)}
        rows = [rows[str(x)] for x in z["files"]]
        m = subsets(rows)[part]
        y = np.array([G.index(r["genus"]) for r in rows])[m]
        P = z["P"][m]
        units = [r["species"] or r["file"] for r, k in zip(rows, m) if k] if name == "ofm_test" else [r["file"] for r, k in zip(rows, m) if k]
        s = C.with_ci(y, P, C.draws(units))
        s["genera"] = len(set(y))
        p = P.argmax(1)
        s["recall"] = {G[g]: [int((p[y == g] == g).sum()), int(C.top3(y[y == g], P[y == g]).sum()), int((y == g).sum())] for g in sorted(set(y))}
        s["confusions"] = Counter(f"{G[a]}->{G[b]}" for a, b in zip(y, p) if a != b).most_common(10)
        out[label] = s
        table.append([label, s["n"], s["genera"], f"{s['macro_f1']:.3f} ({s['macro_f1_ci'][0]:.3f}-{s['macro_f1_ci'][1]:.3f})",
                      f"{s['accuracy']:.3f} ({s['accuracy_ci'][0]:.3f}-{s['accuracy_ci'][1]:.3f})", f"{s['top3']:.3f}"])
    C.dump(out, C.WORK / "results" / "external.json")
    C.wcsv(C.WORK / "results" / "table_s1_external.csv", ["set", "images", "genera", "macro_f1 (95% CI)", "accuracy (95% CI)", "top3"], table)
    for r in table:
        print(*r, sep="\t")


if __name__ == "__main__":
    {"crops": crops, "duplicates": duplicates, "report": report, "score": lambda: score(sys.argv[2], sys.argv[3])}[sys.argv[1]]()
