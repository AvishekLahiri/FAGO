"""Score automatic FAGO annotations against the reference labels of the benchmark.

Usage: evaluate.py pred.jsonl [pred2.jsonl ...] [--gold benchmark/test.jsonl] [--ids ids.txt] [--json out.json] [--boot 1000]
A figure missing from a prediction file counts as an error.
Metrics
  vt_acc / vt_macroF1 / vt_kappa : figure visual type (exact concept); vt_fam_acc: same top concept (Chart, Diagram, Image, ...)
  unit_vt_acc                    : visual type per visual unit (each panel, or the figure if it has none), where letters match
  fn_exact / fn_microF1          : function set exact match / micro-F1; fn_fam_microF1 with Results children merged
  panel_det_F1                   : does the figure have panels; panel_letters_J: Jaccard of panel letters when both have panels
  ent_<type>_F1, ent_F1          : micro-F1 of the figure-level entity names (fuzzy name match, one-to-one)
"""
import argparse, json, os, re, collections as C
from rapidfuzz import fuzz

PARENT = {"TrainingCurve": "LineChart", "LineChart": "Chart", "BarChart": "Chart", "ScatterPlot": "Chart",
          "EmbeddingPlot": "ScatterPlot", "Heatmap": "Chart", "ConfusionMatrix": "Heatmap", "AttentionMap": "Heatmap",
          "Flowchart": "Diagram", "NeuralArchitecture": "Diagram", "ImageGrid": "Image", "GeneratedSamples": "ImageGrid",
          "Screenshot": "Image", "PromptResponseExample": "TextOrCode",
          "MainResult": "Results", "AblationStudy": "Results", "QualitativeResults": "Results", "Analysis": "Results"}
ENT = ["tasks", "methods", "datasets", "metrics"]


def top(c):
    while c in PARENT: c = PARENT[c]
    return c


def norm(s):
    s = s.lower().replace("–", "-")
    s = re.sub(r"[^a-z0-9+#.\- ]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def variants(s):
    v = {norm(s)}
    m = re.match(r"^(.*?)\s*\((.*)\)\s*$", s)
    if m: v |= {norm(m.group(1)), norm(m.group(2))}
    return {x for x in v if x}


def expand_acronyms(x, y):
    """Replace short tokens of x that are the initials of consecutive words of y by those words."""
    xt, yt = x.split(), y.split()
    out = []
    for t in xt:
        rep = t
        if t.isalpha() and 2 <= len(t) <= 5:
            for i in range(len(yt) - len(t) + 1):
                if "".join(w[0] for w in yt[i:i + len(t)]) == t:
                    rep = " ".join(yt[i:i + len(t)]); break
        out.append(rep)
    return " ".join(out)


def same(a, b):
    va, vb = variants(a), variants(b)
    va |= {expand_acronyms(x, y) for x in va for y in vb}
    vb |= {expand_acronyms(y, x) for x in va for y in vb}
    if va & vb: return True
    return any(fuzz.token_set_ratio(x, y) >= 90 and min(len(x), len(y)) >= 4 for x in va for y in vb)


def match(P, G):
    used, tp = set(), 0
    for p in P:
        for j, g in enumerate(G):
            if j not in used and same(p, g):
                used.add(j); tp += 1; break
    return tp


def letter(l):
    return re.sub(r"[^a-z0-9]", "", l.lower())


def prf(tp, np_, ng):
    p = tp / np_ if np_ else 1.0; r = tp / ng if ng else 1.0
    return 2 * p * r / (p + r) if p + r else 0.0


def kappa(pairs):
    n = len(pairs); po = sum(a == b for a, b in pairs) / n
    ca, cb = C.Counter(a for a, _ in pairs), C.Counter(b for _, b in pairs)
    pe = sum(ca[k] * cb[k] for k in ca) / n / n
    return (po - pe) / (1 - pe)


def score(pred, gold, ids):
    S = C.defaultdict(float); n = 0; vt_pairs = []; err = 0
    fn_tp = fn_np = fn_ng = ff_tp = ff_np = ff_ng = 0
    ent = {e: [0, 0, 0] for e in ENT}
    pd = [0, 0, 0]; pj = []; units = [0, 0]
    for fid in ids:
        g = gold[fid]; p = pred.get(fid)
        if p is None or "_error" in p:
            err += 1; p = {"vt": "OtherVisual", "fn": ["OtherFunction"]}
        n += 1
        vt_pairs.append((g["vt"], p["vt"]))
        S["vt_fam_acc"] += top(g["vt"]) == top(p["vt"])
        gf, pf = set(g["fn"]), set(p["fn"])
        S["fn_exact"] += gf == pf
        fn_tp += len(gf & pf); fn_np += len(pf); fn_ng += len(gf)
        gff, pff = {top(x) for x in gf}, {top(x) for x in pf}
        ff_tp += len(gff & pff); ff_np += len(pff); ff_ng += len(gff)
        for e in ENT:
            G, P = g.get(e, []), p.get(e, [])
            ent[e][0] += match(P, G); ent[e][1] += len(P); ent[e][2] += len(G)
        gp, pp = g.get("panels", []), p.get("panels", [])
        pd[0] += bool(gp) and bool(pp); pd[1] += bool(pp); pd[2] += bool(gp)
        if gp and pp:
            gl, pl = {letter(x["letter"]) for x in gp}, {letter(x["letter"]) for x in pp}
            pj.append(len(gl & pl) / len(gl | pl))
        # visual units
        gu = {letter(x["letter"]): x.get("vt", g["vt"]) for x in gp} or {"": g["vt"]}
        pu = {letter(x["letter"]): x.get("vt", p["vt"]) for x in pp} or {"": p["vt"]}
        for k, v in gu.items():
            units[1] += 1
            pv = pu.get(k, p["vt"]) if k else (p["vt"])
            units[0] += pv == v
    labels = sorted({a for a, _ in vt_pairs} | {b for _, b in vt_pairs})
    f1s = []
    for l in {a for a, _ in vt_pairs}:
        tp = sum(a == b == l for a, b in vt_pairs); f1s.append(prf(tp, sum(b == l for _, b in vt_pairs), sum(a == l for a, _ in vt_pairs)))
    out = {"n": n, "errors": err,
           "vt_acc": sum(a == b for a, b in vt_pairs) / n, "vt_macroF1": sum(f1s) / len(f1s), "vt_kappa": kappa(vt_pairs),
           "vt_fam_acc": S["vt_fam_acc"] / n, "unit_vt_acc": units[0] / units[1],
           "fn_exact": S["fn_exact"] / n, "fn_microF1": prf(fn_tp, fn_np, fn_ng), "fn_fam_microF1": prf(ff_tp, ff_np, ff_ng),
           "panel_det_F1": prf(*pd), "panel_letters_J": sum(pj) / len(pj) if pj else 0}
    for e in ENT:
        out[f"ent_{e}_F1"] = prf(*ent[e])
    out["ent_F1"] = prf(*(sum(ent[e][i] for e in ENT) for i in range(3)))
    return {k: round(v, 3) if isinstance(v, float) else v for k, v in out.items()}, vt_pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("preds", nargs="+"); ap.add_argument("--gold", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "benchmark", "test.jsonl"))
    ap.add_argument("--ids"); ap.add_argument("--json"); ap.add_argument("--confusion", action="store_true")
    ap.add_argument("--boot", type=int, default=0, help="paired bootstrap (resampling papers) of each pred vs the first")
    a = ap.parse_args()
    preds = {}
    gold = {json.loads(l)["fig_id"]: json.loads(l) for l in open(a.gold)}
    res = {}
    for f in a.preds:
        pred = {}
        for l in open(f):
            r = json.loads(l); pred[r["fig_id"]] = r
        preds[f] = pred
        ids = open(a.ids).read().split() if a.ids else list(gold)
        res[f], pairs = score(pred, gold, ids)
        if a.confusion:
            print(f, C.Counter(f"{g}->{p}" for g, p in pairs if g != p).most_common(25))
    keys = list(next(iter(res.values())))
    w = max(len(k) for k in keys)
    print(" " * w, *[f.split("/")[-1][:22].rjust(22) for f in res])
    for k in keys:
        print(k.ljust(w), *[str(res[f][k]).rjust(22) for f in res])
    if a.boot and len(res) > 1:
        import random
        rng = random.Random(0)
        byp = C.defaultdict(list)
        for i in ids: byp[i.rsplit("-", 1)[0]].append(i)
        P = list(byp); K = ["vt_acc", "unit_vt_acc", "fn_microF1", "fn_exact", "panel_det_F1", "ent_tasks_F1",
                            "ent_methods_F1", "ent_datasets_F1", "ent_metrics_F1", "ent_F1"]
        fs = list(res); D = {f: {k: [] for k in K} for f in fs[1:]}
        for _ in range(a.boot):
            bi = [i for p in (rng.choice(P) for _ in P) for i in byp[p]]
            s0 = score(preds[fs[0]], gold, bi)[0]
            for f in fs[1:]:
                s1 = score(preds[f], gold, bi)[0]
                for k in K: D[f][k].append(s1[k] - s0[k])
        print(f"\npaired bootstrap over {len(P)} papers vs {fs[0].split('/')[-1]}: delta [95% CI], P(delta>0)")
        for f in fs[1:]:
            print(f.split("/")[-1])
            for k in K:
                d = sorted(D[f][k]); m = res[f][k] - res[fs[0]][k]
                print(f"  {k.ljust(16)} {m:+.3f} [{d[int(.025*len(d))]:+.3f}, {d[int(.975*len(d))-1]:+.3f}]  {sum(x > 0 for x in d)/len(d):.2f}")
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
