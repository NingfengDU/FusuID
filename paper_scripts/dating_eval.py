"""Dating against the reported beds of the specimens (Sections 3.3, 3.4 and 4.5, Fig. 10).

The constants T, c, beta and eta are chosen by the log probability of the correct genus (T) or of the horizon (c, beta,
eta) on out-of-fold predictions: for the images of fold k on the other four folds, and for the released tool on all five.
Single images and the images of one bed in the same fold are scored against the horizons; the baselines are the
constant answers that score best on the test horizons.

python dating_eval.py [run] [mode]     default: main main -> WORK/results/dating_<run>.json, dating_<run>_images.csv,
                                       dating_<run>_beds.csv, and the tool constants dating_<run>_tool.json
"""
import sys
from collections import Counter, defaultdict

import numpy as np

import common as C
from fusuid import dating as D
from fusuid.stages import CODES, INDEX, N_STAGES

TS = [round(0.3 + 0.05 * i, 2) for i in range(25)]   # temperature
CS = [1, 2, 4, 8, 16, 32, 64]                        # constant c added to the occurrences per stage
BETAS = [0.0, 0.25, 0.5, 0.75, 1.0]
ETAS = [0.05, 0.1, 0.2, 0.3]
LEVELS = [.1, .2, .3, .4, .5, .6, .7, .8, .9, .95]
MIX = 0.1                                            # share of an even distribution mixed in for the log score


def weights(genera, ranges, c, change=None):
    """w(s|g); change "wide": every range one stage longer at both ends, "Triticites": Triticites up to the Asselian."""
    R = {}
    for g in genera:
        a, b, n = ranges[g]
        if change == "wide":
            a, b = max(0, a - 1), min(N_STAGES - 1, b + 1)
        elif change == "Triticites" and g == "Triticites":
            b = INDEX["Ass"]
        R[g] = (a, b, n)
    return D.stage_weights(genera, R, c)


def groups(keys):
    d = defaultdict(list)
    for i, k in enumerate(keys):
        d[k].append(i)
    return d


def choose(P, y, hz, unit, genera, ranges):
    """Constants from out-of-fold predictions P (all images), true genera y, horizons hz (None if unknown) and bed units."""
    nll = {T: float(-np.log(D.sharpen(P, T)[np.arange(len(y)), y] + 1e-12).mean()) for T in TS}
    T = min(nll, key=nll.get)
    k = [i for i, h in enumerate(hz) if h]
    Q, h = D.sharpen(P[k], T), [hz[i] for i in k]
    beds = groups([unit[i].split("|", 1)[1] for i in k]).values()
    ls = lambda S: float(np.mean([np.mean([np.log(max(S[i][h[i][0]:h[i][1] + 1].sum(), 1e-6)) for i in v]) for v in beds]))
    sc = {c: ls(Q @ weights(genera, ranges, c)) for c in CS}
    c = max(sc, key=sc.get)
    S = Q @ weights(genera, ranges, c)
    B = [v for v in groups([unit[i] for i in k]).values() if len(v) >= 2]
    sb = {(b, e): float(np.mean([np.log(max(D.pool(S[v], b, e)[h[v[0]][0]:h[v[0]][1] + 1].sum(), 1e-6)) for v in B])) for b in BETAS for e in ETAS}
    b, e = max(sb, key=sb.get)
    return {"T": T, "c": float(c), "beta": b, "eta": e, "n_images": len(y), "n_with_horizon": len(k), "n_beds_2": len(B)}


def off(iv, p):
    return np.maximum(0, np.maximum(iv[:, 0] - p, p - iv[:, 1]))


def summary(S, I):
    r = np.array([D.interval(s) for s in S])
    p = np.array([D.median_stage(s) for s in S])
    o = off(I, p)
    return {"width": (r[:, 1] - r[:, 0] + 1).astype(float), "cover": ((r[:, 0] <= I[:, 1]) & (I[:, 0] <= r[:, 1])).astype(float),
            "exact": (o == 0).astype(float), "within1": (o <= 1).astype(float)}


def ci(v, units, n=C.NB):
    """Mean with a 95 % interval from resamples of whole beds."""
    rng = np.random.default_rng(0)
    d = [np.array(x) for x in groups(units).values()]
    vals = [np.asarray(v)[x] for x in d]
    b = [np.concatenate([vals[j] for j in rng.integers(0, len(d), len(d))]).mean() for _ in range(n)]
    return [float(np.mean(v)), *map(float, np.percentile(b, [2.5, 97.5]))]


def obs(h):
    o = np.zeros(N_STAGES)
    o[h[0]:h[1] + 1] = 1 / (h[1] - h[0] + 1)
    return o


def proper(S, I):
    """Log score of the horizon (after mixing in 10 % of an even distribution; higher is better) and ranked probability score."""
    M = (1 - MIX) * S + MIX / N_STAGES
    O = np.stack([obs(h) for h in I])
    return {"log": np.log([m[a:b + 1].sum() for m, (a, b) in zip(M, I)]), "rps": ((S.cumsum(1) - O.cumsum(1)) ** 2).sum(1) / (N_STAGES - 1)}


def constants(I):
    """Best constant answers chosen with knowledge of the horizons: one stage, and one run of w stages."""
    e = np.stack([off(I, np.full(len(I), k)) for k in range(N_STAGES)])
    o = {"exact": [CODES[int((e == 0).mean(1).argmax())], float((e == 0).mean(1).max())],
         "within1": [CODES[int((e <= 1).mean(1).argmax())], float((e <= 1).mean(1).max())]}
    for w in range(1, 9):
        c = [float(np.mean((I[:, 0] <= a + w - 1) & (a <= I[:, 1]))) for a in range(N_STAGES - w + 1)]
        o[f"run{w}"] = [f"{CODES[int(np.argmax(c))]}-{CODES[int(np.argmax(c)) + w - 1]}", max(c)]
    return o


def report(S, I, units, ok=None, prior=None):
    s = summary(S, I)
    R = {"n": len(I), "units": len(set(units)), **{k: ci(s[k], units) for k in s}, **{k: ci(v, units) for k, v in proper(S, I).items()}, "constant": constants(I)}
    for name, d in (("prior", prior), ("oracle", np.mean([obs(h) for h in I], 0))):
        X = np.repeat(d[None], len(I), 0) if d.ndim == 1 else d
        p, q = proper(X, I), proper(S, I)
        R[f"constant_{name}"] = {"log": float(p["log"].mean()), **{k: float(v.mean()) for k, v in summary(X, I).items()}}
        R[f"minus_{name}"] = {k: ci(q[k] - p[k], units) for k in ("log", "rps")}
    R["reliability"] = {str(l): float(np.mean([(lambda a, b: a <= h[1] and h[0] <= b)(*D.interval(x, l)) for x, h in zip(S, I)])) for l in LEVELS}
    if ok is not None:
        for name, q in (("genus_correct", ok), ("genus_wrong", ~ok)):
            u = [x for x, t in zip(units, q) if t]
            R[name] = {"n": int(q.sum()), **{k: ci(v[q], u) for k, v in s.items()}}
    return R


def main(run="main", mode="main"):
    rows = C.library(mode)
    genera = sorted({r["genus"] for r in rows})
    ranges = D.read_ranges(C.REPO / "fusuid" / "data" / f"ranges_{mode}.csv")
    y = np.array([genera.index(r["genus"]) for r in rows])
    P = C.pooled(run, rows, genera)
    fold = np.array([r["fold"] for r in rows])
    H = C.horizons()
    hz = [H[r["file"]][:2] if r["file"] in H else None for r in rows]
    unit = [f"{r['fold']}|{H[r['file']][2]}" if r["file"] in H else "" for r in rows]
    has = np.array([h is not None for h in hz])
    sub = lambda q: choose(P[q], y[q], [h for h, t in zip(hz, q) if t], [u for u, t in zip(unit, q) if t], genera, ranges)
    par = {"tool": sub(np.ones(len(y), bool)), **{f"fold_{k}": sub(fold != k) for k in C.FOLDS}}
    C.dump({k: par["tool"][k] for k in ("T", "c", "beta", "eta")} | {"chosen_on": par["tool"]}, C.WORK / "results" / f"dating_{run}_tool.json")
    idx = np.nonzero(has)[0]
    I = np.array([hz[i] for i in idx])
    key = [f"fold_{fold[i]}" for i in idx]
    units = [unit[i] for i in idx]
    beds_of = [u.split("|", 1)[1] for u in units]
    dist = lambda q: np.mean([obs(h) for h, t in zip(hz, q & has) if t], 0)
    prior = np.stack([dist(fold != fold[i]) for i in idx])

    def stage(change=None, even=False):
        return np.stack([D.sharpen(P[i][None], par[k]["T"])[0] @ weights(genera, ranges, 1e9 if even else par[k]["c"], change) for i, k in zip(idx, key)])

    S = stage()
    ok = P[idx].argmax(1) == y[idx]
    out = {"parameters": par, "images": report(S, I, beds_of, ok, prior)}
    if mode == "extended":                             # the images of the 35 genera of the main mode (Supplementary Note 3)
        main_genera = {r["genus"] for r in C.library("main")}
        q = np.array([genera[y[i]] in main_genera for i in idx])
        s = summary(S[q], I[q])
        out["images_of_main_genera"] = {"n": int(q.sum()), **{k: ci(s[k], [u for u, t in zip(beds_of, q) if t]) for k in s}}
        print("images of the 35 genera", out["images_of_main_genera"])
    for name, X in (("even_weights", stage(even=True)), ("wider_ranges", stage("wide")), ("Triticites_to_Asselian", stage("Triticites")),
                    ("true_genus", np.stack([weights(genera, ranges, par[k]["c"])[y[i]] for i, k in zip(idx, key)]))):
        s = summary(X, I)
        out[name] = {k: ci(s[k], beds_of) for k in s}
    G = {u: v for u, v in groups(units).items() if len(v) >= 2}
    Z = np.stack([D.pool(S[v], par[key[v[0]]]["beta"], par[key[v[0]]]["eta"]) for v in G.values()])
    Ib = np.array([I[v[0]] for v in G.values()])
    ub = [u.split("|", 1)[1] for u in G]
    s1 = summary(S, I)
    out["beds"] = report(Z, Ib, ub, None, np.stack([prior[v[0]] for v in G.values()]))
    out["beds"].update(n_images=sum(map(len, G.values())), median_images=float(np.median([len(v) for v in G.values()])), distinct_beds=len(set(ub)),
                       single_images_same_beds={a: float(np.mean([s1[a][v].mean() for v in G.values()])) for a in ("cover", "width", "exact", "within1")})
    files = [rows[i]["file"] for i in idx]
    miss = [genera[y[i]] for i, c in zip(idx, s1["cover"]) if not c]
    out["image_misses"] = {"n": len(miss), "by_genus": Counter(miss).most_common(5)}
    keep = np.array([genera[y[i]] != "Staffella" for i in idx])
    out["coverage_without_Staffella"] = float(s1["cover"][keep].mean())
    C.dump(out, C.WORK / "results" / f"dating_{run}.json")
    C.wcsv(C.WORK / "results" / f"dating_{run}_images.csv", ["file", "fold", "genus", "predicted", "horizon_first", "horizon_last", "interval_first", "interval_last", "median_stage", "covered"],
           [[f, k, genera[y[i]], genera[P[i].argmax()], CODES[h[0]], CODES[h[1]], *[CODES[x] for x in D.interval(s)], CODES[D.median_stage(s)], int(c)]
            for f, k, i, h, s, c in zip(files, key, idx, I, S, s1["cover"])])
    C.wcsv(C.WORK / "results" / f"dating_{run}_beds.csv", ["bed", "n_images", "horizon_first", "horizon_last", "interval_first", "interval_last", "median_stage", "covered", "predicted_genera"],
           [[u, len(v), CODES[h[0]], CODES[h[1]], *[CODES[x] for x in D.interval(z)], CODES[D.median_stage(z)], int(D.interval(z)[0] <= h[1] and h[0] <= D.interval(z)[1]),
             "; ".join(f"{g} {n}" for g, n in Counter(genera[P[idx[i]].argmax()] for i in v).most_common())] for (u, v), z, h in zip(G.items(), Z, Ib)])
    im, bd = out["images"], out["beds"]
    print("tool", {k: par["tool"][k] for k in ("T", "c", "beta", "eta")}, "| folds", [(par[f"fold_{k}"]["T"], par[f"fold_{k}"]["c"], par[f"fold_{k}"]["beta"], par[f"fold_{k}"]["eta"]) for k in C.FOLDS])
    print("images", im["n"], "cover", [round(x, 3) for x in im["cover"]], "width", round(im["width"][0], 2), "exact", round(im["exact"][0], 3), "within1", round(im["within1"][0], 3),
          "log-prior", [round(x, 2) for x in im["minus_prior"]["log"]], "constant", im["constant"]["exact"], im["constant"]["within1"], im["constant"]["run4"])
    print("beds", bd["n"], "distinct", bd["distinct_beds"], "median", bd["median_images"], "cover", [round(x, 3) for x in bd["cover"]], "width", round(bd["width"][0], 2), "exact", round(bd["exact"][0], 3),
          "within1", round(bd["within1"][0], 3), "log-prior", [round(x, 2) for x in bd["minus_prior"]["log"]], "log-oracle", [round(x, 2) for x in bd["minus_oracle"]["log"]], "constant", bd["constant"]["run2"], bd["constant"]["exact"], bd["constant"]["within1"])
    print("single images of same beds", bd["single_images_same_beds"], "| misses", out["image_misses"], "without Staffella", round(out["coverage_without_Staffella"], 3))
    print("correct/wrong genus", {k: (im[k]["n"], round(im[k]["exact"][0], 3), round(im[k]["cover"][0], 3)) for k in ("genus_correct", "genus_wrong")},
          "| true genus", round(out["true_genus"]["width"][0], 2), round(out["true_genus"]["exact"][0], 3),
          "| wide", round(out["wider_ranges"]["cover"][0], 3), round(out["wider_ranges"]["width"][0], 2), "| Triticites", round(out["Triticites_to_Asselian"]["cover"][0], 3), round(out["Triticites_to_Asselian"]["width"][0], 2),
          "| even", round(out["even_weights"]["cover"][0], 3), round(out["even_weights"]["width"][0], 2))


if __name__ == "__main__":
    main(*sys.argv[1:])
