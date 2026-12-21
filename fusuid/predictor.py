"""FusuID: three candidate genera and an age interval for axial thin-section images of fusulinids."""
import csv
import os
from importlib import resources
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from torchvision import transforms

from . import dating, preprocess as pp, segment
from .model import MEAN, STD, load_backbone, load_classifier
from .outlines import outlines
from .stages import NAMES

# two modes: main (35 genera) and extended (72 genera); both use only the fossil patches
MODES = {
    "main": {"weights": "fusuid_main.pt", "ranges": "ranges_main.csv", "dating": "dating_main.json", "fossil_tokens": True},
    "extended": {"weights": "fusuid_extended.pt", "ranges": "ranges_extended.csv", "dating": "dating_extended.json", "fossil_tokens": True},
}
OUTLINE_HEAD = "outline_head.pt"   # weights of the outline module
NORM = transforms.Compose([transforms.ToTensor(), transforms.Normalize(MEAN, STD)])  # to tensor with ImageNet normalisation
FLIPS = (lambda a: a, lambda a: a[:, ::-1], lambda a: a[::-1], lambda a: a[::-1, ::-1])  # original, left-right flip, up-down flip, both


def default_weights():
    # weights folder: environment variable FUSUID_WEIGHTS, otherwise weights/ in the repository
    return Path(os.environ.get("FUSUID_WEIGHTS", Path(__file__).resolve().parents[1] / "weights"))


def _data(name):
    # data files of the package (range table, dating parameters)
    return resources.files("fusuid").joinpath("data", name)


def span(a, b):
    # stage interval as text, e.g. "Kasimovian–Gzhelian"; one name if first and last are the same
    return "–".join(dict.fromkeys((NAMES[a], NAMES[b])))


class FusuID:
    """mode "main": 35 genera, only the patch tokens of the fossil enter the network.
    mode "extended": 72 genera (37 of them with 4 to 19 images), also only the patch tokens of the fossil; recognises the rare genera less well."""

    def __init__(self, mode="main", weights=None, device=None, dinov2_repo=None, dinov2_weights=None):
        cfg = MODES[mode]
        self.mode = mode
        self.fossil_tokens = cfg["fossil_tokens"]
        w = Path(weights) if weights else default_weights()
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))  # GPU if available
        backbone = load_backbone(dinov2_repo, dinov2_weights)                    # pretrained backbone (first 8 blocks frozen; also used for outlining)
        self.net, self.genera = load_classifier(w / cfg["weights"], backbone, self.device)
        self.head = segment.load_head(w / OUTLINE_HEAD, self.device)
        with resources.as_file(_data(cfg["ranges"])) as p:
            self.ranges = dating.read_ranges(p)                                  # genus ranges and occurrences per stage
        with resources.as_file(_data(cfg["dating"])) as p:
            self.par = dating.read_parameters(p)                                 # T, c, beta, eta
        with resources.as_file(_data(MODES["main"]["ranges"])) as p:
            self.rare = set(self.ranges) - set(dating.read_ranges(p))      # genera of the extended mode only (marked * in the report)
        self.W = dating.stage_weights(self.genera, self.ranges, self.par["c"])  # genus x stage weight matrix

    # ------------------------------------------------------------ preparation
    def _wipe(self, im):
        # remove plate marks
        return pp.remove_marks(im, segment.prob_square(self.net.b, self.head, im))

    def _rock(self, im):
        # border still less than 70% white after mark removal: a photograph in rock matrix
        return pp.white_border(self._wipe(im)) < pp.MATRIX

    def prepare(self, files, ask=False, store=None, redo=False):
        """Network inputs, a note per image and the outline used (or None). Plate marks are removed; images whose border
        is not white (photographs in rock matrix) are outlined and the matrix outside the outline is whitened."""
        def auto(im):  # automatic outline: always as a starting point in the window, otherwise only for photographs in matrix
            return segment.outline(self.net.b, self.head, im) if ask or self._rock(im) else None

        ims, notes, used = [], [], []
        for f, (o, how) in zip(files, outlines(files, pp.grey, store, redo, ask, auto)):
            im = pp.grey(f)
            if o:                                     # with an outline: whiten outside it and crop
                im = pp.cut(im, o)
                notes.append("Rock matrix removed with the outline checked by hand" if how == "hand" else
                             "Fossil outlined automatically and rock matrix removed; use --outline to correct the outline")
            else:                                     # no outline: only remove marks; warn if the image looks like a photograph in matrix
                notes.append("WARNING: the fossil seems to lie in rock matrix but was not outlined, so the result is unreliable; "
                             "use --outline" if self._rock(im) else "")
                im = self._wipe(im)
            ims.append(pp.network_input(im))          # 448 px white square, white outside the fossil
            used.append(o)
        return ims, notes, used

    # ------------------------------------------------------------ prediction
    @torch.no_grad()
    def genus_probabilities(self, ims, batch=16):
        """Uncalibrated genus probabilities (n x genera), the mean over four flips of each 448 px input."""
        cuda = self.device.type == "cuda"
        out = []
        for i in range(0, len(ims), batch):
            arr = [np.asarray(im.convert("L")) for im in ims[i:i + batch]]
            p = 0
            for f in FLIPS:
                x = torch.stack([NORM(Image.fromarray(np.ascontiguousarray(f(a))).convert("RGB")) for a in arr]).to(self.device)
                m = torch.stack([torch.from_numpy(pp.token_mask(np.ascontiguousarray(f(a)))) for a in arr]).to(self.device) if self.fossil_tokens else None
                with torch.autocast("cuda", dtype=torch.float16, enabled=cuda):   # half precision on the GPU
                    p = p + self.net(x, m).float().softmax(-1)
            out.append((p / 4).cpu().numpy())
        return np.concatenate(out)

    def predict(self, files, bed=False, ask=False, store=None, redo=False):
        """Result per image (top-3 genera, calibrated genus and stage probabilities, interval, median stage) and,
        with bed=True and more than one image, the joint result for the bed."""
        ims, notes, used = self.prepare(files, ask, store, redo)
        P = dating.sharpen(self.genus_probabilities(ims), self.par["T"])   # temperature scaling
        S = P @ self.W                                                      # stage probabilities
        res = []
        for f, p, s, n, o in zip(files, P, S, notes, used):
            top = np.argsort(-p)[:3]
            a, b = dating.interval(s)
            res.append({"file": str(f), "genera": [(self.genera[k], float(p[k])) for k in top], "genus_probabilities": p,
                        "stage_probabilities": s, "interval": (a, b), "interval_probability": float(s[a:b + 1].sum()),
                        "median_stage": dating.median_stage(s), "note": n, "outline": o})
        joint = None
        if bed and len(S) > 1:                                              # joint dating of a bed
            s = dating.pool(S, self.par["beta"], self.par["eta"])
            a, b = dating.interval(s)
            joint = {"n_images": len(S), "stage_probabilities": s, "interval": (a, b), "interval_probability": float(s[a:b + 1].sum()),
                     "median_stage": dating.median_stage(s)}
        return res, joint

    # ------------------------------------------------------------ output
    def _range(self, g):
        # range of a genus as text
        a, b, _ = self.ranges[g]
        return span(a, b)

    def _age(self, r):
        # age line of the report: 80% interval, its probability and the median stage
        a, b = r["interval"]
        return f"- **80 % interval**: {span(a, b)} (probability {r['interval_probability']:.2f}); median stage: {NAMES[r['median_stage']]}"

    def report(self, res, joint=None):
        # Markdown report
        L = ["# FusuID prediction", "", "A first-pass identification for a specialist to check, not a determination.", ""]
        if self.mode == "extended":
            L += ["**Extended mode (72 genera).** Genera marked * had only 4 to 19 training images; the first candidate was right "
                  "for about seven in ten of their test images, so look at all three candidates.", ""]
        if joint:
            L += [f"## Joint dating of {joint['n_images']} images from one bed", self._age(joint),
                  "- Assumes that all specimens come from the same bed. If the genera are wrong for many images, the joint interval "
                  "becomes too narrow and wrong; compare with the single images below.", ""]
        for i, r in enumerate(res, 1):
            L += [f"## {i}. {os.path.basename(r['file'])}"]
            L += [f"- {g}{'*' if g in self.rare else ''}  {p:.2f}  range: {self._range(g)}" for g, p in r["genera"]]
            L += [self._age(r)] + ([f"- {r['note']}"] if r["note"] else []) + [""]
        return "\n".join(L)

    def write_csv(self, res, path):
        # CSV with one row per image: three genera with probabilities, first and last stage of the interval, its probability, median stage, note
        with open(path, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["file", "genus_1", "p_1", "genus_2", "p_2", "genus_3", "p_3", "interval_first", "interval_last",
                        "interval_probability", "median_stage", "note"])
            for r in res:
                a, b = r["interval"]
                w.writerow([r["file"], *[v for g, p in r["genera"] for v in (g, round(p, 4))], NAMES[a], NAMES[b],
                            round(r["interval_probability"], 4), NAMES[r["median_stage"]], r["note"]])

    @staticmethod
    def outline_sheet(res, path, n=6, w=330, h=270):
        """Overview of the outlined images, if any."""
        L = [(i, r) for i, r in enumerate(res, 1) if r["outline"]]
        if not L:
            return False
        W = Image.new("RGB", (min(n, len(L)) * w, -(-len(L) // n) * h), "white")
        d = ImageDraw.Draw(W)
        for j, (i, r) in enumerate(L):
            v = pp.grey(r["file"]).convert("RGB")
            v.thumbnail((w - 8, h - 22))
            x, y = j % n * w, j // n * h
            W.paste(v, (x, y + 16))
            z = [(x + a * v.width, y + 16 + b * v.height) for a, b in r["outline"]]
            d.line(z + z[:1], fill=(255, 40, 40), width=2)
            d.text((x, y + 2), str(i), fill="black")
        W.save(path)
        return True
