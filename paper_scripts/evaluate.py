"""Scores of the cross-validation runs (Sections 4.1-4.3, Tables 3 and 4, Figs 6-8).

python evaluate.py main          main result: accuracy, top-3, macro-F1 with 95 % intervals over plates, per fold and per
                                 genus, confusions, errors within similar genera and errors whose ranges do not overlap
python evaluate.py ablation      Table 3: every variant against FusuID on the same images and resamples (Fig. 7 data)
python evaluate.py extended      Table 4: extended mode (72 genera) against the main mode
python evaluate.py epochs        number of epochs (Fig. 5b): best epoch by validation macro-F1 on the three random
                                 splits of data/epoch_splits.csv, trained with
                                 train.py epochs --split split_K --seed K --variant no_white --no-ofm --epochs 20
Reads WORK/runs/<run>/fold_k/test_probs.npz; writes WORK/results/<task>.json and CSV tables.
"""
import sys
from collections import Counter

import numpy as np

import common as C
from fusuid import dating

SIMILAR = [{"Triticites", "Rauserites", "Montiparus", "Schwageriniformis", "Protriticites"},
           {"Schwagerina", "Pseudofusulina", "Rugosofusulina", "Parafusulina", "Chusenella"}]
VARIANTS = [("All patches", "all_patches"), ("All patches, no white", "no_white"), ("Class token only", "cls"), ("Frozen backbone", "frozen"),
            ("Without OFM", "no_ofm"), ("Without print style", "no_style"), ("Without flips", "main:single"), ("ResNet50", "r50")]
R = C.WORK / "results"


def run_probs(name, rows, genera):
    """Pooled out-of-fold probabilities; 'run:single' takes the predictions without the four flips."""
    run, _, which = name.partition(":")
    if not which:
        return C.pooled(run, rows, genera)
    ix = {r["file"]: i for i, r in enumerate(rows)}
    P = np.full((len(rows), len(genera)), np.nan)
    for k in C.FOLDS:
        z = np.load(C.WORK / "runs" / run / f"fold_{k}" / "test_probs.npz")
        P[[ix[str(f)] for f in z["files"]]] = z["P_single"]
    return P


def setup(mode="main"):
    rows = C.library(mode)
    genera = sorted({r["genus"] for r in rows})
    y = np.array([genera.index(r["genus"]) for r in rows])
    B = C.draws([C.plate(r) for r in rows])
    return rows, genera, y, B


def main():
    rows, G, y, B = setup()
    P = C.pooled("main", rows, G)
    p = P.argmax(1)
    ok = p == y
    t3 = C.top3(y, P)
    fold = np.array([r["fold"] for r in rows])
    out = {"main": C.with_ci(y, P, B), "per_fold_accuracy": [float(ok[fold == k].mean()) for k in C.FOLDS]}
    out["per_genus"] = {g: {"n": int((y == i).sum()), "recall": float(ok[y == i].mean()), "top3": float(t3[y == i].mean())} for i, g in enumerate(G)}
    out["genera_at_least_0.95"] = sorted(g for g, v in out["per_genus"].items() if v["recall"] >= 0.95)
    out["genera_below_0.60"] = {g: v for g, v in out["per_genus"].items() if v["recall"] < 0.60}
    bad = ~ok
    t, q = np.array(G)[y[bad]], np.array(G)[p[bad]]
    out["errors"] = int(bad.sum())
    out["errors_within_similar_genera"] = [int(sum(a in s and b in s for a, b in zip(t, q))) for s in SIMILAR]
    rng = dating.read_ranges(C.REPO / "fusuid" / "data" / "ranges_main.csv")
    over = [rng[a][0] <= rng[b][1] and rng[b][0] <= rng[a][1] for a, b in zip(t, q)]
    out["errors_ranges_overlap"] = int(sum(over))
    out["errors_ranges_apart"] = int(len(over) - sum(over))
    out["largest_errors_ranges_apart"] = Counter(f"{a}->{b}" for a, b, o in zip(t, q, over) if not o).most_common(5)
    out["confusions"] = Counter(f"{a}->{b}" for a, b in zip(t, q)).most_common(20)
    C.dump(out, R / "main.json")
    o3 = np.argsort(-P, 1)[:, :3]
    C.wcsv(R / "main_predictions.csv", ["file", "genus", "fold", "top1", "top2", "top3", "p1", "p2", "p3"],
           [[r["file"], r["genus"], r["fold"], *[G[i] for i in o3[j]], *[round(float(P[j, i]), 4) for i in o3[j]]] for j, r in enumerate(rows)])
    print({k: out[k] for k in ("main", "per_fold_accuracy", "errors", "errors_within_similar_genera", "errors_ranges_overlap", "errors_ranges_apart")})


def ablation():
    rows, G, y, B = setup()
    P0 = C.pooled("main", rows, G)
    out = {"FusuID": C.with_ci(y, P0, B)}
    per = {"test images": np.bincount(y, minlength=len(G)).tolist(), "FusuID": np.bincount(y[P0.argmax(1) == y], minlength=len(G)).tolist()}
    table = [["FusuID", *[round(out["FusuID"][k], 3) for k in ("accuracy", "top3", "macro_f1")], ""]]
    for label, run in VARIANTS:
        try:
            P = run_probs(run, rows, G)
        except FileNotFoundError:
            print("missing", run)
            continue
        s = C.scores(y, P)
        d = C.paired(y, P, P0, B)["accuracy"]
        out[label] = {**s, "accuracy_minus_FusuID": d}
        per[label] = np.bincount(y[P.argmax(1) == y], minlength=len(G)).tolist()
        table.append([label, *[round(s[k], 3) for k in ("accuracy", "top3", "macro_f1")], f"{d[0]:.3f} ({d[1]:.3f} to {d[2]:.3f})"])
    out["correct_per_genus"] = {"genera": G, **per}
    C.dump(out, R / "ablation.json")
    C.wcsv(R / "table3_ablation.csv", ["model", "accuracy", "top3", "macro_f1", "accuracy minus FusuID (95% CI)"], table)
    for r in table:
        print(*r, sep="\t")


def extended():
    rows, G, _, _ = setup("extended")
    by = {r["file"]: r for r in rows}                      # images in the order of the fold predictions (this order defines the resamples)
    rows = [by[str(f)] for k in C.FOLDS for f in np.load(C.WORK / "runs" / "extended" / f"fold_{k}" / "test_probs.npz")["files"]]
    y = np.array([G.index(r["genus"]) for r in rows])
    P = C.pooled("extended", rows, G)
    mrows, G0, _, _ = setup("main")
    P0 = C.pooled("main", mrows, G0)
    ix = {r["file"]: i for i, r in enumerate(rows)}
    Q = np.zeros_like(P)                                   # main-mode probabilities in the 72-genus order (0 for the 378 images)
    Q[np.ix_([ix[r["file"]] for r in mrows], [G.index(g) for g in G0])] = P0
    old = np.isin(np.array(G)[y], G0)
    units = np.array([C.plate(r) for r in rows])
    full = lambda m, X: C.with_ci(y[m], X[m], C.draws(list(units[m])))
    p, t3 = P.argmax(1), C.top3(y, P)
    ofm = Counter(r["genus"] for r in C.ofm_training("extended"))
    lib = Counter((r["genus"], r["fold"]) for r in rows)
    n_train = np.array([sum(v for (g, k), v in lib.items() if g == r["genus"] and k != r["fold"]) + ofm[r["genus"]] for r in rows])  # before repetition
    out = {"all_2514": full(np.ones(len(y), bool), P),
           "main_mode_on_all_2514": {"accuracy": float((Q.argmax(1) == y)[old].sum() / len(y)), "top3": float(C.top3(y, Q)[old].sum() / len(y))},
           "35_genera": {"extended": full(old, P), "extended_minus_main": C.paired(y[old], P[old], Q[old], C.draws(list(units[old]))),
                         "share_named_as_additional_genus": float((~np.isin(np.array(G)[p[old]], G0)).mean())},
           "additional_378": full(~old, P),
           "additional_by_training_images": {n: {"n": int(m.sum()), "accuracy": float((p == y)[m].mean()), "top3": float(t3[m].mean())}
                                             for n, m in (("1-4", ~old & (n_train < 5)), ("5-9", ~old & (n_train >= 5) & (n_train < 10)), ("10 or more", ~old & (n_train >= 10)))},
           "per_additional_genus": {g: {"n": int((y == i).sum()), "first": float((p[y == i] == i).mean()), "top3": float(t3[y == i].mean())} for i, g in enumerate(G) if g not in G0}}
    out["additional_genera_never_ranked_first"] = sorted(g for g, v in out["per_additional_genus"].items() if v["first"] == 0)
    C.dump(out, R / "extended.json")
    print({k: v for k, v in out.items() if k != "per_additional_genus"})

def epochs():
    best = {}
    for k in (1, 2, 3):
        h = C.load_json(C.WORK / "runs" / "epochs" / f"split_{k}" / "log.json")["history"]
        f1 = [e["val_macro_f1"] for e in h]
        best[f"split_{k}"] = {"best_epoch": int(np.argmax(f1)) + 1, "val_macro_f1": f1}
    out = {**best, "median_best_epoch": float(np.median([v["best_epoch"] for v in best.values()]))}
    C.dump(out, R / "epochs.json")
    print({k: v["best_epoch"] for k, v in best.items()}, "median", out["median_best_epoch"])


if __name__ == "__main__":
    {"main": main, "ablation": ablation, "extended": extended, "epochs": epochs}[sys.argv[1]]()
