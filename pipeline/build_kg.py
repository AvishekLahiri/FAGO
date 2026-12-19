"""Build and validate AIFig-KG (RDF) from the merged model output.

Usage: build_kg.py OUT_DIR --work WORK_DIR --data DATA_DIR --adapter adapter_model.safetensors
                   [--workers 24] [--papers-per-unit 25] [--limit-units N]
WORK_DIR: sample_cNNN.csv, figures_cNNN.jsonl and annot/ (run_corpus.sh); DATA_DIR: arxiv_meta/ (corpus/arxiv_download.py).

Papers are handled in independent units (each unit: build -> SHACL -> inheritance rules), in parallel. This is
equivalent to validating the whole graph at once: every FAGO shape and rule only follows links inside one paper, or to
the shared agents, prompt, licences and concept schemes, which are added to every unit. scripts/kg_stats.py checks on the
merged graph that no figure, panel or section is shared between papers.

Named graphs per paper (each a fago:AssertionGraph with its own activity, agent and time):
  <id>-metadata        arXiv metadata and licence                      importer
  <id>-figures         figures, numbers, captions, citing text         LaTeX/PDF extractor
  <id>-types           panels, visual types, functions                 Qwen3.8-27B + FAGO LoRA adapter
  <id>-entities        entities and keywords of whole figures          Qwen3.8-27B (base model)
  <id>-panel-entities  entities stated on single panels                Qwen3.8-27B + FAGO LoRA adapter
plus g:inherited (written to its own file): values passed from figures to panels and from versions to figures.

The entity vocabulary comes from the figure-level entities; a panel statement with a name outside it is left out.

Licence policy: captions, sub-captions, citing text and image copies only for CC/CC0 papers. For arXiv's default licence
the graph holds metadata, figure numbers, section headings, a link to the PDF page, and the model's statements.
"""
import argparse, collections as C, csv, glob, gzip, hashlib, json, multiprocessing as mp, os, re, sys, time
from datetime import datetime, timezone
import rdflib
from rdflib import Dataset, Graph, Literal, Namespace, URIRef
from rdflib.namespace import RDF, XSD, DCTERMS, SKOS

HERE = os.path.dirname(os.path.abspath(__file__)); ONT = os.path.join(HERE, "..", "ontology")
CO = META = ADAPTER = ""      # set from the command line in main()
BASE_REV = "c3a462cc3d38cf351f3b26cbd763469eeb74ef81"

FAGO = Namespace("https://w3id.org/fago/ontology#"); FAGOV = Namespace("https://w3id.org/fago/vocab/")
FAGOAI = Namespace("https://w3id.org/fago/ai#"); AIFIG = Namespace("https://w3id.org/aifig/resource/")
IMG = Namespace("https://w3id.org/aifig/image/"); G = Namespace("https://w3id.org/aifig/graph/")
ENT = Namespace("https://w3id.org/aifig/entity/")
PROV = Namespace("http://www.w3.org/ns/prov#"); SCHEMA = Namespace("https://schema.org/")
FABIO = Namespace("http://purl.org/spar/fabio/"); FRBR = Namespace("http://purl.org/vocab/frbr/core#")
DOCO = Namespace("http://purl.org/spar/doco/"); PO = Namespace("http://www.essepuntato.it/2008/12/pattern#")
DEO = Namespace("http://purl.org/spar/deo/"); PRISM = Namespace("http://prismstandard.org/namespaces/basic/2.0/")
SH = Namespace("http://www.w3.org/ns/shacl#")
PREFIX = dict(fago=FAGO, fagov=FAGOV, fagoai=FAGOAI, aifig=AIFIG, img=IMG, g=G, ent=ENT, prov=PROV, schema=SCHEMA,
              fabio=FABIO, frbr=FRBR, doco=DOCO, po=PO, deo=DEO, dcterms=DCTERMS, prism=PRISM)

AI_VT = {"NeuralArchitecture", "TrainingCurve", "ConfusionMatrix", "AttentionMap", "EmbeddingPlot", "GeneratedSamples",
         "PromptResponseExample"}
vt_iri = lambda v: (FAGOAI if v in AI_VT else FAGOV)[v]
KIND = {"tasks": ("task", FAGOAI.showsTask, FAGOAI.Task), "methods": ("method", FAGOAI.showsMethod, FAGOAI.Method),
        "datasets": ("dataset", FAGOAI.showsDataset, FAGOAI.Dataset), "metrics": ("metric", FAGOAI.showsMetric, FAGOAI.Metric)}
CCL = "http://creativecommons.org/"
LIC = {"arXiv default": "http://arxiv.org/licenses/nonexclusive-distrib/1.0/", "CC BY 4.0": CCL + "licenses/by/4.0/",
       "CC BY-SA 4.0": CCL + "licenses/by-sa/4.0/", "CC BY-NC-SA 4.0": CCL + "licenses/by-nc-sa/4.0/",
       "CC BY-NC-ND 4.0": CCL + "licenses/by-nc-nd/4.0/", "CC0 1.0": CCL + "publicdomain/zero/1.0/"}
DEO_OF = [(r"intro", DEO.Introduction), (r"related|prior work|literature", DEO.RelatedWork),
          (r"background|preliminar", DEO.Background), (r"problem|task definition|formulation|setting", DEO.ProblemStatement),
          (r"method|approach|model|framework|architecture|our ", DEO.Methods), (r"data|benchmark|corpus", DEO.DatasetDescription),
          (r"experiment|result|evaluation|ablation|analysis|study", DEO.Results), (r"discussion|limitation", DEO.Discussion),
          (r"conclusion|summary", DEO.Conclusion)]

IMPORTER, EXTRACTOR, RULES = AIFIG["agent/importer"], AIFIG["agent/tex-extractor"], AIFIG["agent/fago-rules"]
BASE, LORA = AIFIG["agent/qwen3.8-27b-fp8"], AIFIG["agent/qwen3.8-27b-fp8-fago-lora"]
PROMPT = AIFIG["prompt/auto-annotate-v5"]


def txt(s):
    s = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\ufffe\uffff]", "", s)
    return s.encode("utf-8", "replace").decode("utf-8")


def slug(s):
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")


def ekey(s):  # names that differ only in case are one entity
    return s.lower().strip()


def letter(s):
    return re.sub(r"[^a-z0-9]", "", s.lower())


def stamp(path):
    return Literal(datetime.fromtimestamp(os.path.getmtime(path), timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), datatype=XSD.dateTime)


def natkey(f):
    return [(0, int(x), "") if x.isdigit() else (1, 0, x) for x in re.split(r"(\d+)", f) if x]


def shared():
    """Agents and the prompt: described once, in the default graph."""
    sys.path.insert(0, HERE)
    import annotate as AA
    g = Graph(); sha = hashlib.sha256(open(ADAPTER, "rb").read()).hexdigest()
    for a, name, ver in ((IMPORTER, "AIFig metadata importer (arXiv OAI-PMH)", "0.1.0"),
                         (EXTRACTOR, "AIFig figure extractor (LaTeX source and PDF)", "0.2.0"),
                         (BASE, "Qwen3.8-27B-FP8 (zero-shot)", BASE_REV),
                         (LORA, "Qwen3.8-27B-FP8 with the FAGO LoRA adapter", f"{BASE_REV}; adapter sha256 {sha}"),
                         (RULES, "FAGO inheritance rules (fago-rules.ttl) run with pySHACL", "1.0.0")):
        g.add((a, RDF.type, PROV.SoftwareAgent)); g.add((a, SCHEMA.name, Literal(name))); g.add((a, SCHEMA.softwareVersion, Literal(ver)))
    g.add((PROMPT, RDF.type, FAGO.Prompt)); g.add((PROMPT, DCTERMS.created, Literal("2026-12-14", datatype=XSD.date)))
    g.add((PROMPT, SCHEMA.text, Literal(txt(AA.PROMPT))))
    return g


def new_ds():
    ds = Dataset()
    for p, n in PREFIX.items(): ds.bind(p, n)
    return ds


def build(ds, aid, m, figs, anns, chunk, EIRI, cnt):
    dg = ds.default_graph; j = json.load(open(os.path.join(META, aid + ".json")))
    cc = m["license"] != "arXiv default"
    work, ver = AIFIG[f"work/{aid}"], AIFIG[f"preprint/{aid}"]
    H = f"{CO}/annot"
    t_meta, t_fig = stamp(os.path.join(META, aid + ".json")), stamp(f"{CO}/figures_{chunk}.jsonl")
    t_lora, t_zs = stamp(f"{H}/adapted_{chunk}.jsonl"), stamp(f"{H}/base_{chunk}.jsonl")
    made = {}

    def graph(name, agent, used, when):
        if name not in made:
            gr, act = G[f"{aid}-{name}"], AIFIG[f"activity/{aid}-{name}"]
            for t in ((gr, RDF.type, FAGO.AssertionGraph), (gr, PROV.wasGeneratedBy, act), (act, RDF.type, FAGO.ExtractionActivity),
                      (act, PROV.wasAssociatedWith, agent), (act, PROV.endedAtTime, when)): dg.add(t)
            for u in used: dg.add((act, PROV.used, u))
            made[name] = ds.graph(gr)
        return made[name]
    pdf = f"https://arxiv.org/pdf/{aid}"
    gM = graph("metadata", IMPORTER, [URIRef(f"https://export.arxiv.org/oai2?verb=GetRecord&identifier=oai:arXiv.org:{aid}&metadataPrefix=arXiv")], t_meta)
    gF = graph("figures", EXTRACTOR, [URIRef(f"https://arxiv.org/e-print/{aid}"), URIRef(pdf)], t_fig)
    gT = graph("types", LORA, [PROMPT, G[f"{aid}-figures"]], t_lora)
    ents = {"zs": lambda: graph("entities", BASE, [PROMPT, G[f"{aid}-figures"]], t_zs),
            "lora": lambda: graph("panel-entities", LORA, [PROMPT, G[f"{aid}-figures"]], t_lora)}

    def entities(s, o, src):
        for k, (kind, prop, cls) in KIND.items():
            for e in o.get(k) or []:
                if (kind, ekey(txt(e))) not in EIRI: cnt["panel_entities_outside_vocabulary"] += 1; continue
                g = ents[src](); e = txt(e).strip(); i = ENT[f"{kind}/{EIRI[kind, ekey(e)]}"]
                g.add((s, prop, i)); g.add((i, RDF.type, cls)); g.add((i, SCHEMA.name, Literal(e)))
    gM.add((work, RDF.type, FABIO.ResearchPaper)); gM.add((work, DCTERMS.title, Literal(txt(" ".join(j["title"].split())), lang="en")))
    gM.add((work, FRBR.realization, ver)); gM.add((work, SCHEMA.keywords, Literal(f"venue: {m['venue']} {m['year']}")))
    gM.add((ver, RDF.type, FABIO.Preprint)); gM.add((ver, FABIO.hasArXivId, Literal(aid)))
    # year of first submission, from the arXiv identifier (OAI "created" can be the date of a later version)
    gM.add((ver, FABIO.hasPublicationYear, Literal("20" + aid[:2], datatype=XSD.gYear)))
    gM.add((ver, SCHEMA.url, URIRef(f"https://arxiv.org/abs/{aid}"))); gM.add((ver, DCTERMS.license, URIRef(LIC[m["license"]])))
    if j.get("doi"): gM.add((ver, PRISM.doi, Literal(txt(j["doi"]))))
    secs = set()
    for fid in sorted(anns, key=natkey):
        r, a, fig = figs[fid], anns[fid], AIFIG[f"figure/{fid}"]
        page = r.get("pdf_page"); loc = URIRef(pdf + (f"#page={page}" if page else ""))
        gF.add((ver, PO.contains, fig)); gF.add((fig, RDF.type, FAGO.Figure)); gF.add((fig, FAGO.figureNumber, Literal(txt(r["figure_number"]))))
        gF.add((fig, SCHEMA.url, loc)); gF.add((fig, SCHEMA.image, IMG[f"{fid}.png"] if cc else loc)); cnt["figures"] += 1
        if cc and r["caption"]: gF.add((fig, SCHEMA.caption, Literal(txt(r["caption"]))))
        for mt in r["mentions"]:
            sl = slug(txt(mt["section"] or ""))[:80]
            if sl:
                sec = AIFIG[f"section/{aid}-{sl}"]
                if sec not in secs:
                    secs.add(sec); gF.add((ver, PO.contains, sec)); gF.add((sec, RDF.type, DOCO.Section)); gF.add((sec, DCTERMS.title, Literal(txt(mt["section"]))))
                    for pat, cls in DEO_OF:
                        if re.search(pat, mt["section"].lower()): gF.add((sec, RDF.type, cls)); break
                gF.add((fig, FAGO.mentionedIn, sec))
            if cc and len(mt["text"]) > 12: gF.add((fig, FAGO.mentionText, Literal(txt(mt["text"]))))
        gT.add((fig, FAGO.visualType, vt_iri(a["vt"])))
        for f in a["fn"]: gT.add((fig, FAGO.function, FAGOV[f]))
        entities(fig, a, a["_ent_src"])
        for k in a.get("kw") or []:
            if k.strip(): ents[a["_ent_src"]]().add((fig, SCHEMA.keywords, Literal(txt(k).strip())))
        src = {letter(p["letter"]): p for p in r["panels"]}; seen = C.Counter()
        for p in a.get("panels") or []:
            l = letter(p["letter"])
            if not l: cnt["panels_without_letter"] += 1; continue
            seen[l] += 1; pn = AIFIG[f"panel/{fid}-{l}" + (f"-{seen[l]}" if seen[l] > 1 else "")]; cnt["panels"] += 1   # a repeated letter gets -2, -3, ...
            gT.add((fig, FAGO.hasPanel, pn)); gT.add((pn, RDF.type, FAGO.Panel)); gT.add((pn, FAGO.figureNumber, Literal(txt(p["letter"]))))
            if p.get("vt"): gT.add((pn, FAGO.visualType, vt_iri(p["vt"])))
            for f in p.get("fn") or []: gT.add((pn, FAGO.function, FAGOV[f]))
            entities(pn, p, "lora")
            q = src.get(l) if seen[l] == 1 else None
            if cc and q and q.get("caption"): gF.add((pn, SCHEMA.caption, Literal(txt(q["caption"]))))


def union(ds):
    g = Graph()
    for c in ds.graphs():
        for t in c: g.add(t)
    return g


def nq(t, gr=None):
    return " ".join(x.n3() for x in t) + (f" {gr.n3()}" if gr is not None else "") + " .\n"


def unit(job):
    from pyshacl import shacl_rules, validate
    k, papers = job; cnt = C.Counter(); ds = new_ds()
    for aid, m, figs, anns, chunk in papers: build(ds, aid, m, figs, anns, chunk, W["EIRI"], cnt)
    body = ds.serialize(format="trig"); part = os.path.join(W["out"], "parts", f"u{k:04d}.trig")
    open(part, "w", encoding="utf-8").write(body)
    data = union(ds); full = W["onto"] + W["shared"] + data
    ok, res, _ = validate(full, shacl_graph=W["shapes"], inference="none", advanced=True)
    bad = []
    for r in res.subjects(RDF.type, SH.ValidationResult):
        bad.append((str(res.value(r, SH.resultSeverity)).split("#")[1], str(res.value(r, SH.focusNode)), str(res.value(r, SH.resultMessage))))
    exp = shacl_rules(data, shacl_graph=W["rules"], inplace=False)
    if isinstance(exp, Dataset): exp = {q[:3] for q in exp.quads((None, None, None, None))}
    inh = sorted(nq(t) for t in exp if t not in data)
    open(os.path.join(W["out"], "parts", f"i{k:04d}.nt"), "w", encoding="utf-8").writelines(inh)
    cnt["quads"] = sum(len(c) for c in ds.graphs()); cnt["inherited"] = len(inh); cnt["papers"] = len(papers)
    return k, ok, bad, cnt


W = {}


def main():
    global CO, META, ADAPTER
    ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--work", required=True)
    ap.add_argument("--data", required=True); ap.add_argument("--adapter", required=True); ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--papers-per-unit", type=int, default=25); ap.add_argument("--limit-units", type=int, default=0)
    a = ap.parse_args(); t0 = time.time()
    CO, META, ADAPTER = a.work, os.path.join(a.data, "arxiv_meta"), a.adapter; os.makedirs(os.path.join(a.out, "parts"), exist_ok=True)
    for f in glob.glob(os.path.join(a.out, "parts", "[ui][0-9]*")): os.remove(f)
    ann = C.defaultdict(dict)
    for l in open(f"{CO}/annot/merged.jsonl"):
        r = json.loads(l); ann[r["fig_id"].rsplit("-", 1)[0]][r["fig_id"]] = r
    # entity IRIs: readable slug, plus a short hash where a slug would merge different names, is cut, or is empty
    by = C.defaultdict(set)
    for fs in ann.values():
        for r in fs.values():
            for k, (kind, _, _) in KIND.items():
                for e in r.get(k) or []: by[kind, slug(txt(e))[:80]].add((ekey(txt(e)), slug(txt(e))))
    EIRI = {}
    for (kind, s), keys in by.items():
        plain = next((k for k, _ in sorted(keys) if k.replace(" ", "-") == s), None)     # at most one name gets the bare slug
        for key, full in keys:
            EIRI[kind, key] = s if s and full == s and (key == plain or len(keys) == 1) else \
                f"{s or 'x'}-{hashlib.sha1(key.encode()).hexdigest()[:6]}"
    assert len({(k[0], v) for k, v in EIRI.items()}) == len(EIRI), "two names share an entity IRI"
    jobs, cur = [], []
    for p in sorted(glob.glob(f"{CO}/sample_c*.csv")):
        ch = re.search(r"c\d+", os.path.basename(p)).group(0); figs = C.defaultdict(dict)
        for l in open(f"{CO}/figures_{ch}.jsonl"):
            r = json.loads(l); figs[r["paper"]][r["fig_id"]] = r
        for m in csv.DictReader(open(p)):
            if m["arxiv_id"] in ann: cur.append((m["arxiv_id"], m, figs[m["arxiv_id"]], ann[m["arxiv_id"]], ch))
            if len(cur) == a.papers_per_unit: jobs.append((len(jobs), cur)); cur = []
    if cur: jobs.append((len(jobs), cur))
    if a.limit_units: jobs = jobs[:a.limit_units]
    onto = Graph()
    for f in ("fago.ttl", "fago-ai.ttl", "fago-licences.ttl"): onto.parse(os.path.join(ONT, f))
    W.update(out=a.out, EIRI=EIRI, shared=shared(), onto=onto, shapes=Graph().parse(os.path.join(ONT, "fago-shapes.ttl")),
             rules=Graph().parse(os.path.join(ONT, "fago-rules.ttl")))
    print(f"{len(jobs)} units, {len(EIRI)} entities, setup {time.time() - t0:.0f}s", flush=True)
    tot, bad, oks = C.Counter(), [], 0
    with mp.get_context("fork").Pool(a.workers) as pool:
        for n, (k, ok, b, c) in enumerate(pool.imap_unordered(unit, jobs), 1):
            tot.update(c); bad += b; oks += ok
            if n % 40 == 0 or n == len(jobs): print(f"{n}/{len(jobs)} units, {len(bad)} SHACL results, {time.time() - t0:.0f}s", flush=True)
    # merge: one TriG file (prefixes once) and one file for the inherited graph
    heads = [i for i in range(len(jobs))]
    with gzip.open(os.path.join(a.out, "aifig-kg.trig.gz"), "wt", encoding="utf-8", compresslevel=6) as o:
        ds = new_ds()
        for t in W["shared"]: ds.default_graph.add(t)
        o.write("".join(f"@prefix {p}: <{n}> .\n" for p, n in PREFIX.items()) + "@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .\n\n")
        o.write(ds.serialize(format="trig"))
        for i in heads: o.write(open(os.path.join(a.out, "parts", f"u{i:04d}.trig"), encoding="utf-8").read())
    gi, ai = G.inherited, AIFIG["activity/inheritance"]; now = Literal(datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), datatype=XSD.dateTime)
    with gzip.open(os.path.join(a.out, "aifig-kg-inherited.nq.gz"), "wt", encoding="utf-8", compresslevel=6) as o:
        for t in ((gi, RDF.type, FAGO.AssertionGraph), (gi, PROV.wasGeneratedBy, ai), (ai, RDF.type, FAGO.ExtractionActivity),
                  (ai, PROV.wasAssociatedWith, RULES), (ai, PROV.endedAtTime, now)): o.write(nq(t))
        for i in heads:
            for l in open(os.path.join(a.out, "parts", f"i{i:04d}.nt"), encoding="utf-8"): o.write(l[:-2] + gi.n3() + " .\n")
    rep = {"units": len(jobs), "units_conforming": oks, "shacl_violations": sum(b[0] == "Violation" for b in bad),
           "shacl_warnings": sum(b[0] == "Warning" for b in bad), "results_sample": bad[:50], **tot}
    json.dump(rep, open(os.path.join(a.out, "build_validation.json"), "w"), indent=1)
    print(json.dumps(rep, indent=1)[:3000]); print(f"total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
