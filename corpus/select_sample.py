"""Stratified sample of venue papers that have an arXiv version.
Usage: select_sample.py meta_dir total_target out.csv
Allocation: each venue gets a share proportional to sqrt(#arXiv-linked papers), at least MIN_PER_VENUE
(or all it has); within a venue the quota is split as evenly as possible across years 2024-2026.
An arXiv id is kept in one venue only. Seeded, so the sample is reproducible."""
import csv, glob, json, math, os, random, sys
from collections import defaultdict

meta_dir, total, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
MIN_PER_VENUE, YEARS, SEED = 25, (2024, 2025, 2026), 2027

pool = defaultdict(lambda: defaultdict(list))   # venue -> year -> rows
seen = set()
for path in sorted(glob.glob(os.path.join(meta_dir, "s2_*.jsonl"))):
    venue = os.path.basename(path)[3:-6]
    for line in open(path):
        x = json.loads(line)
        aid = (x.get("externalIds") or {}).get("ArXiv")
        if not aid or x.get("year") not in YEARS or aid in seen:
            continue
        seen.add(aid)
        pool[venue][x["year"]].append({"arxiv_id": aid, "venue": venue, "year": x["year"],
                                       "s2_paper_id": x["paperId"], "s2_venue": x.get("venue", ""),
                                       "title": x.get("title", "")})

sizes = {v: sum(map(len, ys.values())) for v, ys in pool.items()}
weights = {v: math.sqrt(n) for v, n in sizes.items()}
W = sum(weights.values())
quota = {v: min(sizes[v], max(MIN_PER_VENUE, round(total * w / W))) for v, w in weights.items()}
# hand spare quota from small venues to the others until the target is met
for _ in range(20):
    spare = total - sum(quota.values())
    open_v = [v for v in quota if quota[v] < sizes[v]]
    if spare <= 0 or not open_v:
        break
    ow = sum(weights[v] for v in open_v)
    for v in open_v:
        quota[v] = min(sizes[v], quota[v] + max(1, round(spare * weights[v] / ow)))

rng = random.Random(SEED)
rows = []
for v in sorted(pool):
    years = {y: sorted(pool[v][y], key=lambda r: r["arxiv_id"]) for y in YEARS if pool[v][y]}
    for y in years:
        rng.shuffle(years[y])
    q, take = quota[v], {y: 0 for y in years}
    while q > 0:                       # round-robin over years -> even split, leftovers to bigger years
        progressed = False
        for y in years:
            if q and take[y] < len(years[y]):
                take[y] += 1; q -= 1; progressed = True
        if not progressed:
            break
    for y in years:
        rows += years[y][:take[y]]

with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader(); w.writerows(rows)

print(f"{'venue':14s} {'arXiv-linked':>12s} {'sampled':>8s}  per year")
for v in sorted(pool, key=lambda v: -quota[v]):
    per = {y: sum(1 for r in rows if r["venue"] == v and r["year"] == y) for y in YEARS}
    print(f"{v:14s} {sizes[v]:12d} {quota[v]:8d}  {per}")
print("total sampled", len(rows), "of", sum(sizes.values()), "arXiv-linked venue papers")
