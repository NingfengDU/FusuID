"""Command line of FusuID.

    fusuid IMAGE [IMAGE ...]                    every image on its own
    fusuid --bed IMAGE [IMAGE ...]              also one joint age for all images (only for specimens from one bed)
    fusuid --outline IMAGE [IMAGE ...]          check and correct the outline of each fossil in a window first
    fusuid --extended IMAGE ...                 72 genera instead of 35
    fusuid --out report.md --csv results.csv IMAGE ...

Without IMAGE a file dialog opens. If the border of an image is not white (a photograph in rock matrix), the fossil is
outlined automatically and the matrix is whitened; an outline checked by hand is stored and used instead.
"""
import argparse
import os

from .predictor import FusuID


def choose():
    # file dialog to choose one or more images
    import tkinter as tk
    from tkinter import filedialog
    r = tk.Tk()
    r.withdraw()
    f = filedialog.askopenfilenames(title="Choose axial thin-section images of fusulinids",
                                    filetypes=[("Images", "*.png *.jpg *.jpeg *.tif *.tiff *.bmp"), ("All files", "*.*")])
    r.destroy()
    return list(f)


def main(argv=None):
    # command-line arguments
    ap = argparse.ArgumentParser(prog="fusuid", description="Genus identification and age interval for axial thin-section images of fusulinids.",
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("images", nargs="*", help="image files (PNG, JPEG, TIFF, BMP)")                                     # image files
    ap.add_argument("--bed", action="store_true", help="date all images jointly as specimens from one bed")             # date the images of one bed jointly
    ap.add_argument("--outline", action="store_true", help="check or draw the outline of every fossil in a window")     # outline the fossil in a window
    ap.add_argument("--redo", action="store_true", help="with --outline: also images whose outline was already checked")  # also redraw outlines that were saved before
    ap.add_argument("--outlines", default="fusuid_outlines.json", help="file in which outlines checked by hand are stored")  # file of saved outlines
    ap.add_argument("--extended", action="store_true", help="72 genera instead of 35")                                  # extended mode
    ap.add_argument("--out", default="", help="write the report (Markdown) to this file, and an overview of outlines next to it")  # report file
    ap.add_argument("--csv", default="", help="write one line per image to this CSV file")                              # result CSV
    ap.add_argument("--weights", default=None, help="folder with fusuid_main.pt, fusuid_extended.pt and outline_head.pt")  # weights folder
    ap.add_argument("--device", default=None, help="cuda or cpu (default: cuda if available)")                          # computing device
    a = ap.parse_args(argv)
    a.images = a.images or choose()
    if not a.images:
        raise SystemExit("No image chosen.")
    tool = FusuID("extended" if a.extended else "main", a.weights, a.device)
    res, joint = tool.predict(a.images, bed=a.bed, ask=a.outline or a.redo, store=a.outlines, redo=a.redo)
    text = tool.report(res, joint)
    print(text)
    if a.out:                                     # write the report and, next to it, an overview of the outlines
        with open(a.out, "w", encoding="utf-8") as f:
            f.write(text)
        tool.outline_sheet(res, os.path.splitext(a.out)[0] + "_outlines.png")
    if a.csv:
        tool.write_csv(res, a.csv)


if __name__ == "__main__":
    main()
