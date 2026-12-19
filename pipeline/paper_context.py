"""Title + abstract of each sampled paper (abstract from the LaTeX source; title from the corpus metadata).
Usage: paper_context.py OUT.jsonl sample_NAME.csv [...]     (run from inside WORK_DIR)"""
import csv, json, os, re, sys
sys.path.insert(0, os.path.dirname(__file__))
sys.argv[1:1] = [".", "."]; OUT = sys.argv[3]   # extract_figures reads two directories from argv
from extract_figures import find_main, expand, totext, braced

def abstract(doc):
    m = re.search(r"\\begin\{abstract\*?\}(.*?)\\end\{abstract\*?\}", doc, re.S)
    if m: return m.group(1)
    i = doc.find("\\abstract{")
    if i >= 0:
        try: return braced(doc, i + len("\\abstract"))[0]
        except Exception: return ""
    return ""

rows = [r for f in sys.argv[4:] for r in csv.DictReader(open(f))]
with open(OUT, "w") as fo:
    for r in rows:
        d = os.path.join("src", r["arxiv_id"]); ab = ""
        if os.path.isdir(d):
            try:
                main = find_main(d)
                a = abstract(expand(main, d)) if main else ""
                if not a.strip():  # abstract in a separate file, or main not found
                    for root, _, fs in os.walk(d):
                        for f in sorted(fs):
                            if f.endswith(".tex"):
                                a = abstract(expand(os.path.join(root, f), d))
                                if a.strip(): break
                        if a.strip(): break
                ab = totext(a)
            except Exception as e:
                print(r["arxiv_id"], e, file=sys.stderr)
        fo.write(json.dumps({"paper": r["arxiv_id"], "title": r["title"], "abstract": re.sub(r"\s+", " ", ab).strip()[:2000]}) + "\n")
