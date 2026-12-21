"""Occurrences of each genus per stage in the Paleobiology Database (PBDB), stored with the ranges in
fusuid/data/ranges_<mode>.csv (columns n_Tou ... n_Cha) and used as the weights n(g, s) of the dating step (Section 3.3).

For every genus the PBDB taxon that is a foraminifer is taken (homonyms in other groups are rejected), and all its
occurrences are downloaded. Occurrences dated to within 12 Myr (max_ma - min_ma <= 12) are counted in the stage that
contains the midpoint of their age. Only genus names are sent to the PBDB.

python ranges.py fetch [MODE]     download into WORK/pbdb/ (cached; MODE main or extended)
python ranges.py count [MODE]     counts per stage -> WORK/results/pbdb_counts_<mode>.csv, compared with the range table
"""
import json
import sys
import time
import urllib.parse
import urllib.request

import common as C
from fusuid.stages import CODES, STAGES

API = "https://paleobiodb.org/data1.2"
TOP = 251.902                     # Permian-Triassic boundary (Ma)
WELL = 12.0                       # largest age uncertainty of a counted occurrence (Myr)
ALT = {"Gallowaiinella": ["Gallowayinella"], "Presumatrina": ["Praesumatrina"], "Beedina": ["Beedeina"],
       "Zellerella": ["Zellerinella"], "Dutkevitchia": ["Dutkevichia"], "Brevaxina": ["Misellina (Brevaxina)"]}
CACHE = C.WORK / "pbdb"


def table(mode):
    return C.rd(C.REPO / "fusuid" / "data" / f"ranges_{mode}.csv")


def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "research-script"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read().decode("utf-8"))


def fetch(g):
    """The foraminifer taxon of this name (or of an alternative spelling) with most occurrences, and its occurrences."""
    p = CACHE / f"{g.replace(' ', '_')}.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    out = {"queried": g, "name_used": None, "taxon": None, "occs": [], "rejected": []}
    for name in [g] + ALT.get(g, []):
        recs = get(f"{API}/taxa/list.json?name={urllib.parse.quote(name)}&show=app,attr,parent,class&vocab=pbdb").get("records", [])
        foram = [r for r in recs if "Foraminifera" in (r.get("phylum", ""), r.get("class", ""), r.get("order", ""))
                 or r.get("order") == "Fusulinida" or r.get("class") == "Fusulinata"]
        out["rejected"] += [f"{r.get('taxon_name')} ({r.get('phylum')}/{r.get('class')}/{r.get('order')})" for r in recs if r not in foram]
        if foram:
            tx = max(foram, key=lambda r: r.get("n_occs", 0))
            out["name_used"], out["taxon"] = name, tx
            out["occs"] = get(f"{API}/occs/list.json?base_id={tx['accepted_no']}&vocab=pbdb").get("records", [])
            break
        time.sleep(0.3)
    CACHE.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    time.sleep(0.3)
    return out


def stage_of(ma):
    """Index of the stage that contains an age, or None outside the Tournaisian-Changhsingian."""
    bases = [s[2] for s in STAGES] + [TOP]
    for i in range(len(STAGES)):
        if bases[i] >= ma > bases[i + 1]:
            return i
    return None


def count(occs):
    n = [0] * len(STAGES)
    for o in occs:
        try:
            a, b = float(o["max_ma"]), float(o["min_ma"])
        except (KeyError, ValueError):
            continue
        s = stage_of((a + b) / 2) if a - b <= WELL else None
        if s is not None:
            n[s] += 1
    return n


def main(cmd, mode="main"):
    rows = table(mode)
    if cmd == "fetch":
        for r in rows:
            fetch(r["genus"])
        print("cached", CACHE)
        return
    out, differ = [], []
    for r in rows:
        n = count(fetch(r["genus"])["occs"])
        out.append([r["genus"], *n])
        if n != [int(r[f"n_{c}"]) for c in CODES]:
            differ.append(r["genus"])
    C.wcsv(C.WORK / "results" / f"pbdb_counts_{mode}.csv", ["genus", *[f"n_{c}" for c in CODES]], out)
    print(len(rows), "genera;", "counts differ from the range table for:", differ or "none")


if __name__ == "__main__":
    main(*sys.argv[1:])
