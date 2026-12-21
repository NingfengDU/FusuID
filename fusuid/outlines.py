"""Outlines checked or drawn by the user, stored by the SHA-256 of the image file so that an image is traced only once,
and the window in which they are drawn or corrected. The image file itself is never changed."""
import hashlib
import json
import os

import numpy as np
from PIL import Image

MIN_AREA = 0.005  # smallest outline area (fraction of the image); smaller counts as unfinished


def file_key(path):
    # SHA-256 of the image file, the key of its outline
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def read_store(store):
    # read saved outlines (JSON); empty dict if the file does not exist
    return json.load(open(store, encoding="utf-8")) if store and os.path.exists(store) else {}


def write_store(store, D):
    # save outlines via a temporary file, so that an error cannot damage the saved ones
    os.makedirs(os.path.dirname(os.path.abspath(store)), exist_ok=True)
    with open(store + ".tmp", "w", encoding="utf-8") as f:
        json.dump(D, f)
    os.replace(store + ".tmp", store)


def area(poly):
    # polygon area (shoelace formula); coordinates are fractions, so the area is a fraction of the image
    p = np.asarray(poly, float).reshape(-1, 2)
    x, y = p[:, 0], p[:, 1]
    return abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))) / 2


def _sharp():
    """Ask Windows for real pixels; otherwise the window is blurred on a scaled display."""
    try:
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except (AttributeError, OSError):
        pass


class Tracer:
    """Window for one image. Without an outline: a click adds a point, dragging traces. With one (automatic or stored):
    drag its edge to correct it. result = the outline, or None if the user chose not to outline."""
    HELP = ("Click point by point along the outer edge of the fossil, or hold the left button and trace.   "
            "Enter: done   Backspace: undo   Delete: start again   Esc: no outline, use the whole image",
            "The red line is the current outline. Press Enter if it fits; otherwise drag the red line.   "
            "Backspace: undo   Delete: clear and draw again   Esc: no outline, use the whole image")

    def __init__(self, im, title, start=None):
        import tkinter as tk
        from PIL import ImageTk
        self.result, self.closed = None, False
        self.P = [tuple(p) for p in start or []]   # current outline points (fractions of width and height)
        self.hist = []                             # undo history
        self.edit = bool(self.P)                   # True: edit an existing outline; False: draw a new one
        self.grab = 0                              # point being dragged
        _sharp()
        r = self.root = tk.Tk()
        r.title(title)
        k = r.winfo_fpixels("1i") / 96                                          # display scaling
        s = min((r.winfo_screenwidth() - 80 * k) / im.width, (r.winfo_screenheight() - 240 * k) / im.height, 3 * k)  # image scale: fits on the screen, at most 3x
        self.w, self.h = max(1, round(im.width * s)), max(1, round(im.height * s))
        self.tip = tk.StringVar(master=r)
        tk.Label(r, textvariable=self.tip, font=("Segoe UI", 10), pady=6, wraplength=max(400, self.w)).pack()
        self.c = tk.Canvas(r, width=self.w, height=self.h, highlightthickness=0, cursor="crosshair")
        self.c.pack()
        self.img = ImageTk.PhotoImage(im.convert("L").resize((self.w, self.h), Image.Resampling.LANCZOS), master=r)
        self.c.create_image(0, 0, image=self.img, anchor="nw")
        b = tk.Frame(r, pady=6)
        b.pack()
        self.msg = tk.StringVar(master=r)
        for t, f in (("Done", self.done), ("Undo", self.undo), ("Clear", self.clear), ("No outline", self.skip)):
            tk.Button(b, text=t, width=10, command=f, takefocus=0).pack(side="left", padx=4)
        tk.Label(b, textvariable=self.msg, fg="#b00020", font=("Segoe UI", 10)).pack(side="left", padx=10)
        # mouse and keys: click/drag to draw, Enter to finish, Backspace to undo, Delete to clear, Esc to skip
        self.c.bind("<Button-1>", self.press)
        self.c.bind("<B1-Motion>", self.move)
        r.bind("<Return>", lambda e: self.done())
        r.bind("<BackSpace>", lambda e: self.undo())
        r.bind("<Delete>", lambda e: self.clear())
        r.bind("<Escape>", lambda e: self.skip())
        r.protocol("WM_DELETE_WINDOW", self.close)
        r.update_idletasks()
        r.geometry(f"+{max(0, (r.winfo_screenwidth() - r.winfo_reqwidth()) // 2)}+0")  # window centred horizontally at the top of the screen
        r.lift()
        r.focus_force()
        self.show()

    def at(self, e):
        # mouse position as fractions (clipped to 0-1)
        return (min(max(e.x / self.w, 0), 1), min(max(e.y / self.h, 0), 1))

    def press(self, e):
        self.hist.append((list(self.P), self.edit))                  # one step = one click or one drag
        if self.edit:                                                # take the nearest point, or add one on the nearest edge
            # edit mode: grab the nearest point; more than 12 px from every point, insert a point on the nearest edge
            q = np.array(self.P) * (self.w, self.h)
            c = np.array((e.x, e.y), float)
            d = np.hypot(*(q - c).T)
            self.grab = int(d.argmin())
            if d.min() > 12:
                v = np.roll(q, -1, 0) - q
                s = np.clip(((c - q) * v).sum(1) / ((v ** 2).sum(1) + 1e-9), 0, 1)
                self.grab = int(np.hypot(*(q + s[:, None] * v - c).T).argmin()) + 1
                self.P.insert(self.grab, self.at(e))
            self.P[self.grab] = self.at(e)
        else:                                                        # draw mode: add a point
            self.P.append(self.at(e))
        self.show()

    def move(self, e):
        if self.edit:                                                # drag the grabbed point
            self.P[self.grab] = self.at(e)
            self.show()
        elif abs(e.x - self.P[-1][0] * self.w) + abs(e.y - self.P[-1][1] * self.h) >= 6:  # tracing: add a point every 6 px
            self.P.append(self.at(e))
            self.show()

    def undo(self):
        # undo one step
        if self.hist:
            self.P, self.edit = self.hist.pop()
            self.show()

    def clear(self):
        # clear the outline and return to draw mode
        if self.P:
            self.hist.append((list(self.P), self.edit))
        self.P, self.edit = [], False
        self.show()

    def show(self):
        # redraw: outline in red, closing segment dashed while drawing, yellow vertices if fewer than 80 points
        self.c.delete("o")
        self.msg.set("")
        self.tip.set(self.HELP[self.edit])
        q = [(x * self.w, y * self.h) for x, y in self.P]
        if len(q) > 1:
            self.c.create_line(*q, fill="#ff2d2d", width=2, tags="o")
        if len(q) > 2:
            self.c.create_line(q[-1], q[0], fill="#ff2d2d", tags="o", **({"width": 2} if self.edit else {"width": 1, "dash": (5, 4)}))
        if len(q) < 80:
            for x, y in q:
                self.c.create_oval(x - 3, y - 3, x + 3, y + 3, fill="#ffd400", outline="", tags="o")

    def done(self):
        # finish: accepted only with at least 3 points and a large enough area
        if len(self.P) < 3 or area(self.P) < MIN_AREA:
            self.msg.set("The outline is too small or not closed; please continue.")
            return
        self.result = self.P
        self.root.destroy()

    def skip(self):
        # skip: use the whole image
        self.result = None
        self.root.destroy()

    def close(self):
        # window closed: stop the whole run
        self.closed = True
        self.root.destroy()


def outlines(files, load, store, redo=False, ask=True, auto=None):
    """One (outline, origin) per file; origin is "hand", "auto" or None. Stored outlines come first, and every new one
    is saved at once.

    ask   open the window, starting from the stored or the automatic outline; otherwise the automatic outline is used
    auto  function image -> outline or None"""
    D = read_store(store)
    out = []
    for i, f in enumerate(files):
        k = file_key(f)
        o = D.get(k)
        if o and not redo:                       # a manual outline exists and no redraw was asked for
            out.append((o, "hand"))
            continue
        im = load(f)
        a = auto(im) if auto and not o else None
        if not ask:                              # no window: use the automatic outline
            out.append((a, "auto" if a else None))
            continue
        t = Tracer(im, f"FusuID outline {i + 1}/{len(files)}: {os.path.basename(f)}", o or a)
        t.root.mainloop()
        if t.closed:
            raise SystemExit("Cancelled. Outlines drawn so far have been saved.")
        if t.result is None:                     # the user chose not to outline: delete the saved outline
            if D.pop(k, None) is not None:
                write_store(store, D)
        else:
            D[k] = [[round(x, 5), round(y, 5)] for x, y in t.result]
            write_store(store, D)
        out.append((D.get(k), "hand" if k in D else None))
    return out
