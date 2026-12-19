"""Merge the two passes: visual type, functions and panels from the adapted model, figure-level entities and keywords
from the base model.
Usage: merge_passes.py ADAPTED.jsonl BASE.jsonl OUT.jsonl"""
import json, sys

adapted, base, out = sys.argv[1:4]
B = {r["fig_id"]: r for r in map(json.loads, open(base)) if "_error" not in r}
n = 0
with open(out, "w") as o:
    for r in map(json.loads, open(adapted)):
        if "_error" in r: continue
        b = B.get(r["fig_id"])
        if b:
            for k in ("tasks", "methods", "datasets", "metrics", "kw"): r[k] = b.get(k, [])
        r["_ent_src"] = "zs" if b else "lora"      # which model the entities come from; build_kg.py records it
        o.write(json.dumps(r) + "\n"); n += 1
print(out, n)
