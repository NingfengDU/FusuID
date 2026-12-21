"""Prepare the 448 px network inputs of an image set once, with the image preparation of the tool (fusuid.preprocess).

For every image: printed marks are whitened with the help of the outline module, the image is placed on a white
448 x 448 square ("plain"), and everything outside the fossil region is set to white ("white", the network input).
The fossil region is stored as well; it decides which patch tokens enter the network. For the external sets the
rule of the tool applies in addition: an image whose border is less than 70 % white after mark removal (fossil in
rock matrix) is outlined automatically, and the matrix outside the outline is whitened before the steps above.

python prepare.py library      2514 library images (main and extended mode)
python prepare.py ofm          OFM images used for training (859: 779 main mode, 745 extended mode)
python prepare.py ofm_test     1920 OFM images of the external test (data/ofm_duplicate_check.csv)
python prepare.py turkey       78 crops of the Turkish plates (run external.py crops first)
python prepare.py ofm_cv       2219 OFM images of the comparison with Zhang et al. (2024) (ofm_cv.py)
Writes WORK/inputs/<set>.npz. The outline head (weights/outline_head.pt or --head) must exist; train it with
outline.py train or use the released file.
"""
import argparse
import time

import numpy as np
import torch

import common as C
from fusuid import preprocess as pp, segment
from fusuid.model import load_backbone


def prepare(rows, name, head_path, tool_rule=False):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    b = load_backbone().to(dev).eval()
    head = segment.load_head(head_path, dev)
    n = len(rows)
    white = np.zeros((n, pp.SIZE, pp.SIZE), np.uint8)
    plain = np.zeros_like(white)
    mask = np.zeros((n, pp.SIZE, pp.SIZE // 8), np.uint8)
    outlined = np.zeros(n, bool)
    t0 = time.time()
    for i, r in enumerate(rows):
        im = pp.grey(r["path"])
        with torch.no_grad():
            w = pp.remove_marks(im, segment.prob_square(b, head, im))   # printed marks whitened
            if tool_rule and pp.white_border(w) < pp.MATRIX:            # fossil in rock matrix: outline, whiten outside, crop
                w = pp.cut(im, segment.outline(b, head, im))
                outlined[i] = True
        a = np.asarray(pp.square(w)).copy()                            # on the white square, background not yet white
        m = pp.fossil_mask(a)                                          # fossil region
        plain[i] = a
        a[~m] = 255
        white[i] = a                                                   # network input
        mask[i] = np.packbits(m, axis=-1)
        if i % 200 == 0:
            print(name, i, n, f"{time.time() - t0:.0f} s", flush=True)
    out = C.WORK / "inputs" / f"{name}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, files=np.array([r["file"] for r in rows]), white=white, plain=plain, mask=mask, outlined=outlined)
    print("written", out, n, "outlined", int(outlined.sum()))


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("set", choices=["library", "ofm", "ofm_test", "turkey", "ofm_cv"])
    a.add_argument("--head", default=str(C.WEIGHTS / "outline_head.pt"))
    o = a.parse_args()
    if o.set == "library":
        rows = C.library("extended")
    elif o.set == "ofm":
        rows = list({r["file"]: r for r in C.ofm_training("main") + C.ofm_training("extended")}.values())
    elif o.set == "ofm_cv":
        from ofm_cv import images
        rows = images()
    else:
        rows = C.external(o.set)
    prepare(rows, o.set, o.head, tool_rule=o.set != "library" and o.set != "ofm")
