"""Run SPARQL queries on AIFig-KG and write the complete results as CSV.
Usage: python scripts/run_queries.py queries/*.rq [--out queries/results]     (without --out: print the first 20 rows)"""
import argparse, csv, os
from kg import load

ap = argparse.ArgumentParser(); ap.add_argument("queries", nargs="+"); ap.add_argument("--out", default="")
a = ap.parse_args(); st = load()
for f in a.queries:
    name = os.path.splitext(os.path.basename(f))[0]
    res = st.query(open(f, encoding="utf-8").read())
    head = [v.value for v in res.variables]; rows = [["" if x is None else x.value for x in r] for r in res]
    extra = f", {len({r[head.index('figure')] for r in rows})} figures" if "figure" in head else ""
    print(f"{name}: {len(rows)} rows{extra}")
    if a.out:
        with open(os.path.join(a.out, name + ".csv"), "w", newline="", encoding="utf-8") as o:
            w = csv.writer(o, lineterminator="\n"); w.writerow(head); w.writerows(rows)
    else:
        for r in [head] + rows[:20]: print("\t".join(r))
