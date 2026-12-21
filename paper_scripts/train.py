"""Train FusuID on one fold (or on all images) and predict the test images of that fold (Section 3.2 of the paper).

Recipe: DINOv2 ViT-B/14, last four blocks and the final layer norm fine-tuned; only the patch tokens of the fossil enter
the network; feature [CLS | mean of the kept patch tokens], dropout 0.2, linear layer. Cross-entropy weighted inversely
to genus frequency, label smoothing 0.1. AdamW (weight decay 0.05), learning rate 1e-3 for the head and 5e-5 for the
backbone with layer-wise decay 0.8, two warm-up epochs and cosine decay planned over 20 epochs, of which 16 are run;
batch 8 with two steps accumulated (effective 16), mixed precision, gradient clipping at 1. Augmentation: with
probability 0.5 one of six print-style transforms, then flips, rotation (+-10 degrees), translation, scaling, brightness
and contrast jitter and blur; the fossil region is transformed with the image. Test: mean over four flips.

Examples
  python train.py main --fold 1                      one fold of the main result (repeat for folds 1-5)
  python train.py main --fold all                    the released model (all library and OFM images)
  python train.py all_patches --fold 1 --variant all_patches          ablation variants: all_patches, no_white, cls,
  python train.py no_ofm --fold 1 --no-ofm                             frozen, r50, --no-ofm, --no-style
  python train.py extended --fold 1 --mode extended  extended mode (72 genera)
  python train.py epochs --split split_1 --variant no_white --no-ofm --epochs 20     validation curve (number of epochs)
Writes WORK/runs/<run>/<fold_k | all | split_k>/{model.pt, test_probs.npz, log.json}.
"""
import argparse
import concurrent.futures as cf
import math
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn
import torchvision
import torchvision.transforms.functional as TF
from torchvision import transforms

import common as C
from fusuid.model import MEAN, STD, FossilNet, load_backbone

HEAD_LR, BACKBONE_LR, LAYER_DECAY, WEIGHT_DECAY = 1e-3, 5e-5, 0.8, 0.05
PLANNED, EPOCHS, WARMUP, BATCH, ACCUM = 20, 16, 2, 8, 2
FILL = 20                                         # extended mode: genera with fewer training images are repeated up to 20
NORM = transforms.Compose([transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
AFFINE = dict(degrees=[-10.0, 10.0], translate=[0.05, 0.05], scale_ranges=[0.85, 1.1], shears=None)
JITTER = transforms.ColorJitter(0.2, 0.2)
BLUR = transforms.RandomApply([transforms.GaussianBlur(5, (0.1, 1.5))], p=0.3)


def _jpeg(im, q):
    import io
    from PIL import Image
    b = io.BytesIO()
    im.save(b, "JPEG", quality=q)
    b.seek(0)
    return Image.open(b).convert("L")


def _noise(im):
    from PIL import Image
    a = np.asarray(im, np.float32) + np.random.default_rng(0).normal(0, 18, (im.height, im.width))
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def _styles():
    from PIL import ImageFilter, ImageOps
    return [
        lambda im: ImageOps.autocontrast(im, cutoff=2),                                                      # contrast stretching
        lambda im: im.point(lambda v: int(255 * (v / 255) ** 1.6)).filter(ImageFilter.GaussianBlur(1.5)),   # darkening with blur
        lambda im: im.point(lambda v: int(255 * (v / 255) ** 0.6)),                                          # brightening
        lambda im: _jpeg(im.resize((max(1, im.width // 3), max(1, im.height // 3))).resize(im.size), 25),   # downscaling, JPEG
        lambda im: ImageOps.equalize(im).filter(ImageFilter.UnsharpMask(2, 150, 3)),                         # histogram equalisation
        _noise,                                                                                              # noise
    ]


STYLES = _styles()


def augment(im, mk, style):
    """Print-style transform with probability `style`, then flips and an affine transform applied to image and fossil region."""
    im = (STYLES[random.randrange(len(STYLES))](im) if random.random() < style else im).convert("RGB")
    if torch.rand(1) < 0.5:
        im, mk = TF.hflip(im), TF.hflip(mk)
    if torch.rand(1) < 0.5:
        im, mk = TF.vflip(im), TF.vflip(mk)
    a, t, s, h = transforms.RandomAffine.get_params(img_size=list(im.size), **AFFINE)
    im = TF.affine(im, a, list(t), s, h, fill=255)
    mk = TF.affine(mk, a, list(t), s, h, fill=0)
    return BLUR(JITTER(im)), mk


# ---------------------------------------------------------------- networks
class Net(FossilNet):
    """FusuID network and the DINOv2 variants of the ablation."""

    def __init__(self, k, variant):
        super().__init__(k, load_backbone(), 0 if variant == "frozen" else 4)
        self.cls_only = variant == "cls"
        self.all_patches = variant in ("all_patches", "no_white")
        if self.cls_only:
            self.head = nn.Linear(768, k)
        for p in self.b.parameters():
            p.requires_grad = False
        for blk in self.b.blocks[self.nf:]:
            for p in blk.parameters():
                p.requires_grad = True
        if variant != "frozen":
            for p in self.b.norm.parameters():
                p.requires_grad = True

    def features(self, x, m=None):
        f = super().features(x, None if self.all_patches else m)
        return f[:, :768] if self.cls_only else f

    def groups(self):
        nb = len(self.b.blocks)
        g = [{"params": self.head.parameters(), "lr": HEAD_LR}]
        if self.nf < nb:
            g.append({"params": self.b.norm.parameters(), "lr": BACKBONE_LR})
        g += [{"params": self.b.blocks[i].parameters(), "lr": BACKBONE_LR * LAYER_DECAY ** (nb - 1 - i)} for i in range(self.nf, nb)]
        return g


class R50(nn.Module):
    """ResNet50 pretrained on ImageNet, all layers fine-tuned (convolutional baseline of the ablation)."""

    def __init__(self, k):
        super().__init__()
        m = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V2)
        m.fc = nn.Identity()
        self.b, self.drop, self.head = m, nn.Dropout(0.2), nn.Linear(2048, k)

    def forward(self, x, m=None):
        return self.head(self.drop(self.b(x)))

    def groups(self):
        return [{"params": self.head.parameters(), "lr": HEAD_LR}, {"params": self.b.parameters(), "lr": 1e-4}]


# ---------------------------------------------------------------- data
def tables(o):
    """Training and test rows (each with a genus index y) and the list of genera."""
    lib = C.library(o.mode)
    if o.split:                                     # validation run on one of the three random splits
        s = {r["file"]: r[o.split] for r in C.rd(C.DATA / "epoch_splits.csv")}
        tr = [r for r in lib if s.get(r["file"]) == "train"]
        te = [r for r in lib if s.get(r["file"]) == "val"]
    else:
        k = 0 if o.fold == "all" else int(o.fold)
        tr = [r for r in lib if r["fold"] != k]
        te = [r for r in lib if r["fold"] == k]
    if not o.no_ofm:
        tr = tr + C.ofm_training(o.mode)
    genera = sorted({r["genus"] for r in lib})
    if o.mode == "extended":                        # repeat the training images of rare genera (after the division)
        by = {}
        for r in tr:
            by.setdefault(r["genus"], []).append(r)
        tr = tr + [L[i % len(L)] for L in by.values() for i in range(len(L), FILL)]
    g = {x: i for i, x in enumerate(genera)}
    for r in tr + te:
        r["y"] = g[r["genus"]]
    return tr, te, genera


@torch.no_grad()
def predict(net, ims, mks, dev):
    """Genus probabilities: mean over four flips (P) and the image as it is (P_single)."""
    net.eval()
    P, P1 = [], []
    for i in range(0, len(ims), 16):
        x = torch.stack([NORM(im.convert("RGB")) for im in ims[i:i + 16]]).to(dev)
        m = torch.stack([torch.from_numpy(C.tokens(k)) for k in mks[i:i + 16]]).to(dev)
        views = ((x, m), (x.flip(3), m.flip(2)), (x.flip(2), m.flip(1)), (x.flip(2).flip(3), m.flip(1).flip(2)))
        with torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"):
            q = [net(a, b).float().softmax(-1) for a, b in views]
        P.append((sum(q) / 4).cpu().numpy())
        P1.append(q[0].cpu().numpy())
    return np.concatenate(P), np.concatenate(P1)


def load(path, dev):
    """A model saved by train(): network, genera, and whether it takes images with the background set to white."""
    s = torch.load(path, map_location="cpu")
    k = len(s["genera"])
    v = s.get("variant", "fossil")                    # the released checkpoints hold the FusuID network
    net = R50(k) if v == "r50" else Net(k, v)
    missing, unexpected = net.load_state_dict(s["state"], strict=False)
    assert not unexpected and all(not n.startswith("head") for n in missing)
    return net.to(dev).eval(), list(s["genera"]), v != "no_white"


def train(o, tr=None, te=None, genera=None, od=None):
    """Train with the options o on the tables of tables(o), or on the given training and test rows (ofm_cv.py)."""
    random.seed(o.seed)
    np.random.seed(o.seed)
    torch.manual_seed(o.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if tr is None:
        tr, te, genera = tables(o)
    k = len(genera)
    white = o.variant != "no_white"
    ti, tm = C.images(tr, white)
    ytr = torch.tensor([r["y"] for r in tr])
    net = (R50(k) if o.variant == "r50" else Net(k, o.variant)).to(dev)
    bs, accum = (16, 1) if o.variant == "r50" else (BATCH, ACCUM)
    groups = net.groups()
    for g in groups:
        g["base"] = g["lr"]
    opt = torch.optim.AdamW(groups, weight_decay=WEIGHT_DECAY)
    scaler = torch.amp.GradScaler(enabled=dev == "cuda")
    cnt = torch.bincount(ytr, minlength=k).float()
    cw = (len(ytr) / (k * cnt.clamp(min=1)) * (cnt > 0)).to(dev)          # inverse genus frequency
    steps_per_epoch = math.ceil(len(tr) / (bs * accum))
    total, warm = PLANNED * steps_per_epoch, WARMUP * steps_per_epoch
    style = 0.0 if o.no_style else 0.5
    pool, pre = cf.ThreadPoolExecutor(o.workers), cf.ThreadPoolExecutor(1)

    def prep(i):
        im, mk = augment(ti[i], tm[i], style)
        return NORM(im), torch.from_numpy(C.tokens(mk))

    def batch(idx):
        r = list(pool.map(prep, idx))
        return torch.stack([a for a, _ in r]), torch.stack([b for _, b in r])

    vi, vm = C.images(te, white) if o.split else ([], [])
    yv = np.array([r["y"] for r in te])
    hist, step, t0, kept = [], 0, time.time(), []
    for ep in range(1, o.epochs + 1):
        net.train()
        perm = torch.randperm(len(tr)).tolist()
        tl = nbt = 0
        nxt = pre.submit(batch, perm[:bs])
        for bi in range(0, len(perm), bs):
            x, m = nxt.result()
            idx = perm[bi:bi + bs]
            if bi + bs < len(perm):
                nxt = pre.submit(batch, perm[bi + bs:bi + 2 * bs])
            kept.append(float(m.float().mean()))
            x, m, y = x.to(dev, non_blocking=True), m.to(dev), ytr[idx].to(dev)
            with torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"):
                out = net(x, m)
            loss = Fn.cross_entropy(out.float(), y, weight=cw, label_smoothing=0.1)
            scaler.scale(loss / accum).backward()
            tl += loss.item()
            nbt += 1
            if nbt % accum == 0 or bi + bs >= len(perm):
                f = step / warm if step < warm else 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))
                for g in opt.param_groups:
                    g["lr"] = g["base"] * f
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_([p for p in net.parameters() if p.requires_grad], 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                step += 1
        h = {"epoch": ep, "train_loss": tl / nbt, "sec": round(time.time() - t0), "share_of_tokens_kept": round(float(np.mean(kept)), 4)}
        if o.split:
            P, _ = predict(net, vi, vm, dev)
            h["val_macro_f1"] = C.macro_f1(yv, P.argmax(1), k)
            h["val_accuracy"] = float((P.argmax(1) == yv).mean())
        hist.append(h)
        print(o.run, h, flush=True)
    od = od or C.WORK / "runs" / o.run / (o.split or ("all" if o.fold == "all" else f"fold_{o.fold}"))
    od.mkdir(parents=True, exist_ok=True)
    state = {n: p.detach().cpu() for n, p in net.named_parameters() if p.requires_grad}
    torch.save({"state": state, "genera": genera, "epochs": o.epochs, "variant": o.variant}, od / "model.pt")
    if te and not o.split:
        ei, em = C.images(te, white)
        n = np.bincount(ytr.numpy(), minlength=k)
        P, P1 = predict(net, ei, em, dev)
        P, P1 = [q * (n > 0) / (q * (n > 0)).sum(1, keepdims=True) for q in (P, P1)]  # genera without training images get 0
        np.savez_compressed(od / "test_probs.npz", P=P.astype(np.float32), P_single=P1.astype(np.float32), y=np.array([r["y"] for r in te]),
                            files=np.array([r["file"] for r in te]), genera=np.array(genera), n_train=n)
    C.dump({"run": o.run, "options": vars(o), "n_train": len(tr), "n_test": len(te), "history": hist, "torch": torch.__version__,
            "max_memory_gb": torch.cuda.max_memory_allocated() / 1e9 if dev == "cuda" else None}, od / "log.json")


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("run")
    a.add_argument("--fold", default="1", help="1-5, or all for the released model")
    a.add_argument("--split", choices=["split_1", "split_2", "split_3"], help="validation run on a random split instead of a fold")
    a.add_argument("--mode", choices=["main", "extended"], default="main")
    a.add_argument("--variant", choices=["fossil", "all_patches", "no_white", "cls", "frozen", "r50"], default="fossil")
    a.add_argument("--no-ofm", action="store_true")
    a.add_argument("--no-style", action="store_true")
    a.add_argument("--epochs", type=int, default=EPOCHS)
    a.add_argument("--seed", type=int, default=1)
    a.add_argument("--workers", type=int, default=4, help="threads that prepare the training images")
    train(a.parse_args())
