"""Outline module: a small convolutional head on the frozen patch tokens of DINOv2 blocks 3, 5 and 8 predicts the
probability that a pixel belongs to the fossil. The same blocks are frozen in the classifier, so one backbone serves
outlining, removal of plate marks and identification.

outline(backbone, head, image) -> polygon in fractions of image width and height, or None if no fossil is found.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from .model import MEAN, STD

S, G = 448, 32         # input side and side of the patch grid
LAYERS = (2, 4, 7)     # zero-based indices of blocks 3, 5 and 8


class SegHead(nn.Module):
    """Convolutional head (2.2 M parameters): 1 x 1 input projection, four dilated residual convolutions,
    a 1 x 1 mixing layer and two upsampling steps to a 128 x 128 logit map."""

    def __init__(self, n=len(LAYERS), d=192):
        super().__init__()

        def c(i, o, k=3, q=1):  # convolution + GroupNorm + GELU; q is the dilation
            return nn.Sequential(nn.Conv2d(i, o, k, padding=q * (k // 2), dilation=q), nn.GroupNorm(8, o), nn.GELU())

        self.inp = c(768 * n, d, 1)                                      # concatenated features of three blocks projected to d channels
        self.ctx = nn.ModuleList([c(d, d, 3, q) for q in (1, 2, 4, 8)])  # growing receptive field
        self.mix = c(5 * d, d, 1)                                        # fuse the scales
        self.up1 = c(d, d // 2)
        self.up2 = c(d // 2, d // 4)
        self.out = nn.Conv2d(d // 4, 1, 1)                               # fossil logit
        self.drop = nn.Dropout2d(.1)

    def forward(self, t):
        x = self.drop(self.inp(t))
        L = [x]
        for m in self.ctx:
            x = x + m(x)          # residual connection
            L.append(x)
        x = self.mix(torch.cat(L, 1))

        def u(v):                 # bilinear upsampling by 2
            return F.interpolate(v, scale_factor=2, mode="bilinear", align_corners=False)

        return self.out(self.up2(u(self.up1(u(x)))))


def load_head(path, device):
    # load the weights of the outline head
    h = SegHead().to(device).eval()
    h.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["state"])
    return h


@torch.no_grad()
def _feats(b, x):
    # patch tokens (CLS dropped) after blocks 3, 5 and 8, layer-normalised, arranged as 32 x 32 maps and concatenated
    t = b.prepare_tokens_with_masks(x)
    o = []
    for i, blk in enumerate(b.blocks[:max(LAYERS) + 1]):
        t = blk(t)
        if i in LAYERS:
            v = t[:, 1 + b.num_register_tokens:]
            o.append(F.layer_norm(v, v.shape[-1:]).transpose(1, 2).reshape(len(x), -1, G, G))
    return torch.cat(o, 1)


@torch.no_grad()
def prob_map(b, head, sq):
    """Fossil probability (448 x 448) of a square grey image: mean over the image and its three flips."""
    d = next(head.parameters()).device
    a = np.asarray(sq.convert("L").resize((S, S), Image.Resampling.LANCZOS), np.float32) / 255
    x = torch.from_numpy(a).to(d)[None, None].expand(1, 3, -1, -1)       # grey to three channels
    x = (x - torch.tensor(MEAN, device=d)[:, None, None]) / torch.tensor(STD, device=d)[:, None, None]  # ImageNet normalisation
    x = torch.cat([x, x.flip(3), x.flip(2), x.flip((2, 3))])            # original, left-right flip, up-down flip, both
    with torch.autocast(d.type, dtype=torch.float16, enabled=d.type == "cuda"):  # half precision on the GPU
        z = head(_feats(b, x))
    z = z.float().sigmoid()
    z = (z[0] + z[1].flip(2) + z[2].flip(1) + z[3].flip((1, 2))) / 4    # flip back and average
    return F.interpolate(z[None], size=(S, S), mode="bilinear", align_corners=False)[0, 0].cpu().numpy()


def _pad_square(im):
    # pad the image to a white square around its centre; returns the square, its side and the offset
    w, h = im.size
    s = max(w, h)
    c = Image.new("L", (s, s), 255)
    ox, oy = (s - w) // 2, (s - h) // 2
    c.paste(im.convert("L"), (ox, oy))
    return c, s, ox, oy


def prob_square(b, head, im):
    """Fossil probability of an image padded to a centred white square (used for the removal of plate marks)."""
    return prob_map(b, head, _pad_square(im)[0])


def _pick(p, th=.5, n=112):
    """Main component of the probability map at 112 x 112: the largest, with less weight away from the centre."""
    q = np.asarray(Image.fromarray(p).resize((n, n), Image.Resampling.BILINEAR)) > th
    lab = np.zeros((n, n), np.int32)
    best, top, c = None, 0, 0
    for y0, x0 in zip(*np.where(q)):
        if lab[y0, x0]:
            continue
        c += 1
        st = [(y0, x0)]           # 4-connected flood fill with a stack
        lab[y0, x0] = c
        pts = []
        while st:
            y, x = st.pop()
            pts.append((y, x))
            for yy, xx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                if 0 <= yy < n and 0 <= xx < n and q[yy, xx] and not lab[yy, xx]:
                    lab[yy, xx] = c
                    st.append((yy, xx))
        a = np.array(pts)
        s = len(a) * np.exp(-((a.mean(0) / n - .5) ** 2).sum() / .18)   # area x Gaussian weight of the distance from the centre
        if s > top:
            best, top = c, s
    return lab == best if best and (lab == best).sum() >= .005 * n * n else None  # too small (< 0.5%): no fossil


def _polygon(m, k=48):
    """Outer boundary of a mask as k points (fractions of the square mask): cell edges, longest loop, smoothed."""
    if m is None:
        return None
    n = len(m)
    p = np.pad(m, 1)
    E = {}
    for y, x in zip(*np.where(p)):                    # directed edges with the mask on the right-hand side
        # directed boundary edges with the mask on their right, so that they join into closed loops
        for a, b, o in (((x, y), (x + 1, y), p[y - 1, x]), ((x + 1, y), (x + 1, y + 1), p[y, x + 1]),
                        ((x + 1, y + 1), (x, y + 1), p[y + 1, x]), ((x, y + 1), (x, y), p[y, x - 1])):
            if not o:
                E.setdefault(a, []).append(b)
    loops = []
    while E:                                          # chain the edges into loops
        s = next(iter(E))
        L = [s]
        c = s
        while c in E:
            b = E[c].pop()
            if not E[c]:
                del E[c]
            L.append(b)
            c = b
            if c == s:
                break
        loops.append(L)
    L = np.array(max(loops, key=len)[:-1], float) - 1  # the longest loop is the outer outline (padding removed)
    w = 5
    L = np.mean([np.roll(L, i, 0) for i in range(-w, w + 1)], 0)            # smooth the steps of the grid
    d = np.r_[0, np.cumsum(np.hypot(*(np.roll(L, -1, 0) - L).T))]          # cumulative arc length along the outline
    t = np.linspace(0, d[-1], k, endpoint=False)                           # k points at equal arc length
    C = np.vstack([L, L[:1]])
    return [(float(min(max(np.interp(v, d, C[:, 0]) / n, 0), 1)), float(min(max(np.interp(v, d, C[:, 1]) / n, 0), 1))) for v in t]


def outline(b, head, im):
    """Automatic outline of the main fossil, as fractions of the width and height of the image itself."""
    w, h = im.size
    c, s, ox, oy = _pad_square(im)
    p = _polygon(_pick(prob_map(b, head, c)))
    return p and [(min(max((x * s - ox) / w, 0), 1), min(max((y * s - oy) / h, 0), 1)) for x, y in p]
