"""What the model uses (Section 4.4, Fig. 9a-c), on the test images of the five folds; one orientation, no flips.

Relevance: Grad-CAM (Selvaraju et al., 2017) at the input of the last block for the predicted genus, gradient times
activation, positive part, over the patch tokens that enter the network; share of relevance on the fossil patches (at
least half of the patch inside the fossil region) against their share of the image area.
Interventions: top-1 accuracy with the tool input, with the printed marks left in (the image as printed), and with the
fossil set to white (marks left in).

python explain.py [RUN]     default main; RUN=all_patches for the network fed all patch tokens
                            -> WORK/results/explain_<run>.json, WORK/results/explain_<run>_maps.npz
"""
import sys

import numpy as np
import torch
from PIL import Image

import common as C
from fusuid import preprocess as pp
from fusuid.model import _block
from train import NORM, load

GRID, PATCH = pp.GRID, pp.PATCH


def fossil_region(path, wiped):
    """The image as printed on a white 448 px square, and the fossil region on it (what the mark removal keeps,
    joined over gaps of a few pixels and filled), as in fusuid.preprocess.fossil_mask but on the unsquared image."""
    im = pp.grey(path)
    w, h = im.size
    s = pp.WORK / max(w, h)
    z = (max(1, round(w * s)), max(1, round(h * s)))
    a = np.asarray(wiped.resize(z, Image.Resampling.BOX if s < 1 else Image.Resampling.BILINEAR))
    d = np.pad(pp.dilate(a < max(pp.otsu(a), float(np.percentile(a, 97)) - 22), 4), 1)
    lab, _ = pp.components(~d)
    m = (lab != lab[0, 0])[1:-1, 1:-1]
    t = im.copy()
    t.thumbnail((pp.SIZE, pp.SIZE), Image.Resampling.LANCZOS)
    ox, oy = (pp.SIZE - t.width) // 2, (pp.SIZE - t.height) // 2
    canvas = np.full((pp.SIZE, pp.SIZE), 255, np.uint8)
    canvas[oy:oy + t.height, ox:ox + t.width] = np.asarray(t)
    spec = np.zeros((pp.SIZE, pp.SIZE), bool)
    spec[oy:oy + t.height, ox:ox + t.width] = np.asarray(Image.fromarray(m.astype(np.uint8) * 255).resize(t.size, Image.Resampling.NEAREST)) > 127
    return canvas, spec


def wiper():
    """remove_marks of the tool, with the outline head on the pretrained backbone."""
    from fusuid import segment
    from fusuid.model import load_backbone
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    b = load_backbone().to(dev).eval()
    head = segment.load_head(C.WEIGHTS / "outline_head.pt", dev)
    return lambda im: pp.remove_marks(im, segment.prob_square(b, head, im))


def token_masks(ims, dev):
    return torch.stack([torch.from_numpy(pp.token_mask(np.asarray(im))) for im in ims]).to(dev)


@torch.no_grad()
def top1(net, ims, fossil_tokens, dev):
    out = []
    for i in range(0, len(ims), 16):
        x = torch.stack([NORM(im.convert("RGB")) for im in ims[i:i + 16]]).to(dev)
        m = token_masks(ims[i:i + 16], dev) if fossil_tokens else None
        with torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"):
            out.append(net(x, m).float().argmax(1).cpu().numpy())
    return np.concatenate(out)


def gradcam(net, x, m, k):
    """Relevance per patch (32 x 32, sums to 1) for class k; m is None when every patch enters the network."""
    b = net.b
    B = len(x)
    keep = m.flatten(1).bool() if m is not None else torch.ones(B, GRID * GRID, dtype=torch.bool, device=x.device)
    L = keep.sum(1)
    n = int(L.max())
    order = torch.argsort((~keep).to(torch.uint8), dim=1, stable=True)[:, :n]
    valid = torch.arange(n, device=x.device)[None] < L[:, None]
    am = torch.cat([torch.ones_like(valid[:, :1]), valid], 1)[:, None, None, :]
    with torch.no_grad():
        t = b.prepare_tokens_with_masks(x)
        s = torch.cat([t[:, :1], t[:, 1:].gather(1, order[..., None].expand(-1, -1, t.shape[-1]))], 1)
        for blk in b.blocks[:-1]:
            s = _block(blk, s, am)
    s = s.detach().float().requires_grad_(True)       # tokens at the input of the last block
    u = b.norm(_block(b.blocks[-1], s, am))
    w = valid[..., None].float()
    f = torch.cat([u[:, 0], (u[:, 1:] * w).sum(1) / L[:, None].float()], 1)
    net.head(f[:, :net.head.in_features]).gather(1, k[:, None]).sum().backward()
    r = ((s.grad * s).sum(-1)[:, 1:].clamp(min=0) * valid).detach()
    full = torch.zeros(B, GRID * GRID, device=x.device)
    full.scatter_(1, order, r)
    full = full / (full.sum(1, keepdim=True) + 1e-12)
    return full.reshape(-1, GRID, GRID).cpu().numpy()


def main(run="main"):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    wipe = wiper()
    rows = C.library()
    out, maps = {}, {}
    for k in C.FOLDS:
        net, genera, _ = load(C.WORK / "runs" / run / f"fold_{k}" / "model.pt", dev)
        fossil_tokens = not net.all_patches
        te = [r for r in rows if r["fold"] == k]
        y = np.array([genera.index(r["genus"]) for r in te])
        tool, _ = C.images(te)
        plain, removed, fossil = [], [], []
        for r in te:
            canvas, spec = fossil_region(r["path"], wipe(pp.grey(r["path"])))
            plain.append(Image.fromarray(canvas))
            d = canvas.copy()
            d[spec] = 255
            removed.append(Image.fromarray(d))
            fossil.append(spec.reshape(GRID, PATCH, GRID, PATCH).mean((1, 3)) >= .5)
        pred = top1(net, tool, fossil_tokens, dev)
        acc = {"tool input": pred, "marks left in": top1(net, plain, fossil_tokens, dev), "fossil removed": top1(net, removed, fossil_tokens, dev)}
        M = []
        for i in range(0, len(te), 8):
            x = torch.stack([NORM(im.convert("RGB")) for im in tool[i:i + 8]]).to(dev)
            M.append(gradcam(net, x, token_masks(tool[i:i + 8], dev) if fossil_tokens else None, torch.as_tensor(pred[i:i + 8], device=dev)))
        M, F = np.concatenate(M), np.stack(fossil)
        out[f"fold_{k}"] = {"n": len(te), "relevance_on_fossil": float((M * F).sum((1, 2)).mean()), "fossil_area": float(F.mean()),
                            "top1": {a: float((v == y).mean()) for a, v in acc.items()}}
        maps[f"maps_{k}"], maps[f"fossil_{k}"], maps[f"files_{k}"] = M.astype(np.float32), F, np.array([r["file"] for r in te])
        print(run, k, out[f"fold_{k}"], flush=True)
        del net
        torch.cuda.empty_cache()
    f = out.values()
    out["mean"] = {"relevance_on_fossil": float(np.mean([v["relevance_on_fossil"] for v in f])), "fossil_area": float(np.mean([v["fossil_area"] for v in f])),
                   **{a: float(np.mean([v["top1"][a] for v in f])) for a in ("tool input", "marks left in", "fossil removed")},
                   "most_frequent_genus_share": max(np.unique([r["genus"] for r in rows], return_counts=True)[1]) / len(rows)}
    C.dump(out, C.WORK / "results" / f"explain_{run}.json")
    np.savez_compressed(C.WORK / "results" / f"explain_{run}_maps.npz", **maps)
    print(out["mean"])


if __name__ == "__main__":
    main(*sys.argv[1:])
