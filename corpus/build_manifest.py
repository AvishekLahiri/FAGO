"""Write corpus.csv (one row per downloaded paper) and print venue / licence statistics.
Usage: build_manifest.py selection.csv data_dir     (data_dir: output of arxiv_download.py)"""
import csv, json, os, sys
from collections import Counter

selection, root = sys.argv[1], sys.argv[2]
LIC = {"by/4.0": "CC BY 4.0", "by-sa/4.0": "CC BY-SA 4.0", "by-nc-sa/4.0": "CC BY-NC-SA 4.0",
       "by-nc-nd/4.0": "CC BY-NC-ND 4.0", "zero/1.0": "CC0 1.0", "nonexclusive-distrib": "arXiv default",
       "by-nc/4.0": "CC BY-NC 4.0", "by-nd/4.0": "CC BY-ND 4.0", "by/3.0": "CC BY 3.0"}
rows, missing = [], []
for sel in csv.DictReader(open(selection)):
    aid = sel["arxiv_id"]; safe = aid.replace("/", "_")
    pdf = os.path.join("pdf", safe + ".pdf")
    mj = os.path.join(root, "arxiv_meta", safe + ".json")
    m = json.load(open(mj)) if os.path.exists(mj) else {}
    if not os.path.exists(os.path.join(root, pdf)):
        missing.append((aid, sel["venue"], sel["year"], m.get("comments", "")))
        continue
    lic = m.get("license", "")
    short = next((v for k, v in LIC.items() if k in lic), lic or "none recorded")
    rows.append({"arxiv_id": aid, "venue": sel["venue"], "year": sel["year"], "title": m.get("title") or sel["title"],
                 "license_url": lic, "license": short, "primary_category": (m.get("categories") or [""])[0],
                 "categories": " ".join(m.get("categories", [])), "doi": m.get("doi", ""),
                 "s2_paper_id": sel["s2_paper_id"], "pdf": pdf,
                 "pdf_bytes": os.path.getsize(os.path.join(root, pdf))})

with open(os.path.join(root, "corpus.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
with open(os.path.join(root, "not_downloaded.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["arxiv_id", "venue", "year", "arxiv_comment"]); w.writerows(missing)

n = len(rows)
print(f"papers: {n}  missing: {len(missing)}  size: {sum(r['pdf_bytes'] for r in rows)/2**30:.1f} GiB")
print("licences:", ", ".join(f"{k} {v} ({100*v/n:.1f}%)" for k, v in Counter(r["license"] for r in rows).most_common()))
print("years:", dict(sorted(Counter(r["year"] for r in rows).items())))
print("primary arXiv category (top 12):", Counter(r["primary_category"] for r in rows).most_common(12))
print("venues:", len(Counter(r["venue"] for r in rows)))
