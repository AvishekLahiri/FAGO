"""Validate FAGO (core + AI layer + licence terms) on the bundled example knowledge graph.

1. Syntax of the ontology files (Turtle) and the example (TriG); OWL 2 DL profile of the
   ontology alone and with the example data (OWL API, if Java is available)
2. Statement provenance: every named graph is an assertion graph described in the default graph
3. SHACL conformance of the union of all graphs (pySHACL)
4. Inheritance rules (SHACL-AF, fago-rules.ttl) on the stated data: values stated on a figure go to
   panels without their own (and licences from paper versions to figures); results are checked and
   stored in their own assertion graph, with the rule engine as source
5. OWL 2 DL consistency and inference with HermiT (owlready2); expected entailments are checked
   one by one and inferred entity links go into their own assertion graph, with the reasoner as source
6. Faulty-record tests: each mutation must be rejected by a SHACL violation at the mutated node
7. Competency questions (SPARQL): each query must return exactly the expected rows, and queries
   with a wrong parameter (distractor dataset, user or figure) must return nothing

Usage: python scripts/validate.py   (from the repository root; needs Java for steps 1 and 5)
"""
import datetime
import glob
import os
import shutil
import subprocess
import sys
import tempfile

import owlready2
import rdflib
from pyshacl import shacl_rules, validate
import pyshacl
from rdflib import RDF, RDFS, Literal, URIRef, XSD

root = sys.argv[1] if len(sys.argv) > 1 else "."
ont = os.path.join(root, "ontology")
modules = [os.path.join(ont, f) for f in ("fago.ttl", "fago-ai.ttl", "fago-licences.ttl")]
shapes = rdflib.Graph().parse(os.path.join(ont, "fago-shapes.ttl"))
rules = rdflib.Graph().parse(os.path.join(ont, "fago-rules.ttl"))
example = os.path.join(root, "examples", "example-kg.trig")

FAGO = rdflib.Namespace("https://w3id.org/fago/ontology#")
FAGOV = rdflib.Namespace("https://w3id.org/fago/vocab/")
FA = rdflib.Namespace("https://w3id.org/fago/ai#")
PROV = rdflib.Namespace("http://www.w3.org/ns/prov#")
SCHEMA = rdflib.Namespace("https://schema.org/")
OA = rdflib.Namespace("http://www.w3.org/ns/oa#")
DCT = rdflib.namespace.DCTERMS
SH = rdflib.Namespace("http://www.w3.org/ns/shacl#")
GBASE = "https://w3id.org/aifig/graph/"
G = rdflib.Namespace(GBASE)
AIFIG = rdflib.Namespace("https://w3id.org/aifig/resource/")
LPWC_T = rdflib.Namespace("https://linkedpaperswithcode.com/task/")
LPWC_M = rdflib.Namespace("https://linkedpaperswithcode.com/method/")
LPWC_D = rdflib.Namespace("https://linkedpaperswithcode.com/dataset/")
ONTO_IRIS = {URIRef("https://w3id.org/fago/ai"), URIRef("https://w3id.org/fago/licences")}

# --- 1. syntax and OWL 2 DL profile --------------------------------------------------
g_onto = rdflib.Graph()
for f in modules:
    g_onto.parse(f)
rdflib.Graph().parse(os.path.join(ont, "fago-all.ttl"))
ds = rdflib.Dataset(default_union=True)
ds.parse(example, format="trig")
default = ds.default_graph
named = [c for c in ds.graphs() if c.identifier != default.identifier and len(c) > 0]
print(f"[syntax] ontology: {len(g_onto)} triples; example: {len(named)} named graphs, "
      f"{sum(len(c) for c in named)} statements + {len(default)} provenance triples")

own = {k: sorted(s for s in g_onto.subjects(RDF.type, v)
                 if str(s).startswith(("https://w3id.org/fago/ontology#", str(FA))))
       for k, v in (("classes", rdflib.OWL.Class), ("object properties", rdflib.OWL.ObjectProperty),
                    ("datatype properties", rdflib.OWL.DatatypeProperty))}
concepts = [s for s in g_onto.subjects(rdflib.SKOS.inScheme, None)]
print("[terms] own " + ", ".join(f"{k}: {len(v)}" for k, v in own.items()) + f"; concepts: {len(concepts)}; "
      f"licences described: {len(set(g_onto.subjects(RDF.type, URIRef('http://creativecommons.org/ns#License'))))}")

dl_ok = True
jar = os.path.join(os.path.dirname(owlready2.__file__), "hermit", "HermiT.jar")
if shutil.which("java") and shutil.which("javac") and os.path.exists(jar):
    with tempfile.TemporaryDirectory() as td:
        subprocess.run(["javac", "-cp", jar, "-d", td, os.path.join(root, "scripts", "DLProfileCheck.java")],
                       check=True, capture_output=True)
        tbox = rdflib.Graph()
        for t in g_onto:
            if t[1] != rdflib.OWL.imports and not (t[0] in ONTO_IRIS and t[1] == RDF.type):
                tbox.add(t)
        both = rdflib.Graph() + tbox
        for c in ds.graphs():
            for t in c:
                both.add(t)
        for label, g_ in (("ontology", tbox), ("ontology + example data", both)):
            f = os.path.join(td, "x.owl")
            g_.serialize(f, format="xml")
            out = subprocess.run(["java", "-cp", f"{jar}{os.pathsep}{td}", "DLProfileCheck", f],
                                 capture_output=True, text=True).stdout.splitlines()
            line = next((l for l in out if l.startswith("inDL=")), "inDL=? (check failed)")
            dl_ok &= line.startswith("inDL=true")
            print(f"[dl] OWL 2 DL profile, {label}: {line}")
            if not line.startswith("inDL=true"):
                print("\n".join(out[:15]))
else:
    print("[dl] OWL 2 DL profile check skipped (Java not available)")

# --- 2. every named graph is described -----------------------------------------------
undescribed = [c.identifier for c in named if (c.identifier, RDF.type, FAGO.AssertionGraph) not in default]
print(f"[prov] named graphs without a provenance description: {len(undescribed)}")


def union(dataset):
    g = rdflib.Graph()
    for c in dataset.graphs():
        for t in c:
            g.add(t)
    return g


def shacl(g, with_results=False):
    ok_, results, report_ = validate(g_onto + g, shacl_graph=shapes, inference="none", advanced=True)
    violated = {fn for r in results.subjects(SH.resultSeverity, SH.Violation)
                for fn in results.objects(r, SH.focusNode)}
    warnings = len(list(results.subjects(SH.resultSeverity, SH.Warning)))
    return (ok_, report_, violated, warnings) if with_results else (ok_, report_)


# --- 3. SHACL --------------------------------------------------------------------------
g_data = union(ds)
ok, report, _, n_warn = shacl(g_data, with_results=True)
print(f"[shacl] conforms = {ok} ({n_warn} warnings)")
if not ok:
    print(report)

# --- 4. inheritance rules ---------------------------------------------------------------
expanded = shacl_rules(union(ds), shacl_graph=rules, inplace=False)
if isinstance(expanded, rdflib.Dataset):
    expanded = {q[:3] for q in expanded.quads((None, None, None, None))}
inherited_t = {t for t in expanded if t not in g_data}
g_inh = G.inherited
ictx = ds.graph(g_inh)
for t in inherited_t:
    ictx.add(t)
act_i, rules_agent = AIFIG.act_inheritance, AIFIG.fagoRules
for t in [(g_inh, RDF.type, FAGO.AssertionGraph), (g_inh, PROV.wasGeneratedBy, act_i),
          (act_i, RDF.type, FAGO.ExtractionActivity), (act_i, PROV.wasAssociatedWith, rules_agent),
          (act_i, PROV.endedAtTime, Literal(datetime.datetime.now(datetime.timezone.utc)
                                            .replace(microsecond=0), datatype=XSD.dateTime)),
          (rules_agent, RDF.type, PROV.SoftwareAgent),
          (rules_agent, SCHEMA.name, Literal("FAGO inheritance rules")),
          (rules_agent, SCHEMA.softwareVersion, Literal(f"fago-rules 1.0.0; pySHACL {pyshacl.__version__}"))]:
    default.add(t)
for c in named:
    default.add((act_i, PROV.used, c.identifier))
CCL = rdflib.Namespace("http://creativecommons.org/licenses/")
inherit_expected = {   # (triple, should it be inherited?)
    "panel takes the figure's function": ((AIFIG.fig2_a, FAGO.function, FAGOV.Results), True),
    "panel with its own function keeps only it": ((AIFIG.fig2_b, FAGO.function, FAGOV.Results), False),
    "both panels take the figure's task": ((AIFIG.fig2_b, FA.showsTask, LPWC_T["named-entity-recognition"]), True),
    "panel with its own dataset still takes the task": ((AIFIG.fig8_b, FA.showsTask, LPWC_T["named-entity-recognition"]), True),
    "no inheritance between sibling panels (function)": ((AIFIG.fig8_a, FAGO.function, FAGOV.DataDescription), False),
    "no inheritance between sibling panels (dataset)": ((AIFIG.fig8_a, FA.showsDataset, LPWC_D["conll-2003"]), False),
    "panels take the figure's visual type": ((AIFIG.fig7_a, FAGO.visualType, FA.GeneratedSamples), True),
    "panels take the figure's model": ((AIFIG.fig7_a, FA.showsMethod, AIFIG.smallDiffusion), True),
    "panel with its own model keeps only it": ((AIFIG.fig7_c, FA.showsMethod, AIFIG.smallDiffusion), False),
    "figure takes the paper version's licence": ((AIFIG.fig2, DCT.license, CCL["by/4.0/"]), True),
    "figure with its own licence keeps it": ((AIFIG.fig4, DCT.license, URIRef("https://w3id.org/fago/vocab/NoPublicLicence")), False),
    "panel takes the licence through its figure": ((AIFIG.fig7_c, DCT.license, CCL["by-nc-nd/4.0/"]), True),
}
inh_ok = True
for name, (t, want) in inherit_expected.items():
    good = (t in inherited_t) == want
    inh_ok &= good
    print(f"[rules] {'ok   ' if good else 'WRONG'} {name}")
# a fine-grained function assigned by a model sits in that model's assertion graph
fine_q = """SELECT ?model WHERE { GRAPH ?g { <https://w3id.org/aifig/resource/fig4> <https://w3id.org/fago/ontology#function>
    <https://w3id.org/fago/vocab/MainResult> } ?g <http://www.w3.org/ns/prov#wasGeneratedBy>/<http://www.w3.org/ns/prov#wasAssociatedWith>
    /<https://schema.org/name> ?model }"""
fine = [str(r[0]) for r in ds.query(fine_q)]
inh_ok &= fine == ["Qwen3-VL"]
print(f"[rules] {'ok   ' if fine == ['Qwen3-VL'] else 'WRONG'} fine-grained function (main result) is recorded as the model's: {fine}")
eff = g_data + ictx
panels = set(eff.subjects(RDF.type, FAGO.Panel))
complete = all(len(set(eff.objects(p_, FAGO.visualType))) == 1 and any(eff.objects(p_, FAGO.function))
               for p_ in panels)
inh_ok &= complete
print(f"[rules] {len(inherited_t)} inherited triples (graph 'inherited'); every one of {len(panels)} panels now "
      f"has exactly one visual type and a function: {complete}")

# --- 5. reasoning ----------------------------------------------------------------------
with tempfile.TemporaryDirectory() as td:
    nt = os.path.join(td, "all.nt")
    g_r = rdflib.Graph()
    for t in g_onto + g_data + ictx:
        if t[1] != rdflib.OWL.imports:
            g_r.add(t)
    g_r.serialize(nt, format="nt", encoding="utf-8")
    w = owlready2.World()
    o = w.get_ontology("file://" + nt).load()
    with o:
        owlready2.sync_reasoner(w, infer_property_values=True, debug=0)
    unsat = list(w.inconsistent_classes())
    print(f"[owl] HermiT: consistent; unsatisfiable classes = {len(unsat)}")
    if unsat:
        sys.exit(1)
    wg = rdflib.Graph()
    for t in w.as_rdflib_graph():
        wg.add(t)
# owlready2 does not write back values implied only by subproperty or range axioms (HermiT uses
# them, e.g. for chains); add them with the RDFS rules rdfs7 (subproperty) and rdfs3 (range).
sup, rng = {}, {}
for p_, q_ in g_onto.subject_objects(RDFS.subPropertyOf):
    sup.setdefault(p_, set()).add(q_)
for p_, c_ in g_onto.subject_objects(RDFS.range):
    if (c_, RDF.type, rdflib.OWL.Class) in g_onto:
        rng.setdefault(p_, set()).add(c_)
changed = True
while changed:
    changed = False
    for p_, qs in list(sup.items()):
        for q_ in list(qs):
            for r_ in sup.get(q_, ()):
                if r_ not in qs:
                    qs.add(r_); changed = True
for s_, p_, o_ in list(g_data) + list(ictx) + list(wg):
    for q_ in set(sup.get(p_, ())) | {p_}:
        if q_ != p_:
            wg.add((s_, q_, o_))
        for c_ in rng.get(q_, ()):
            wg.add((o_, RDF.type, c_))
entailments = {
    "subproperty: panel showsDataset -> depicts":   (AIFIG.fig2_a, FA.depicts, LPWC_D["conll-2003"]),
    "chain: figure depicts what its panels show":  (AIFIG.fig2, FA.depicts, LPWC_D["conll-2003"]),
    "chain: figure depicts a method in a panel":       (AIFIG.fig2, FA.depicts, LPWC_M.bert),
    "chain: figure depicts model whose output it shows": (AIFIG.fig2, FA.depicts, AIFIG.ourTagger),
    "range: showsDataset object is a dataset":      (LPWC_D["conll-2003"], RDF.type, FA.Dataset),
    "range: showsMetric object is a metric":       (AIFIG.metric_f1, RDF.type, FA.Metric),
    "range: showsMethod object is a method":       (LPWC_M.bert, RDF.type, FA.Method),
    "range: showsTask object is a task":           (LPWC_T["named-entity-recognition"], RDF.type, FA.Task),
    "symmetry: similarTo":                          (AIFIG.fig1, FAGO.similarTo, AIFIG.fig6),
    "subproperty: reproduced is derived (PROV)":   (AIFIG.fig4, PROV.wasDerivedFrom, AIFIG.fig2),
    "chain: figure depicts a panel's own model":   (AIFIG.fig7, FA.depicts, LPWC_M.ddpm),
    "inherited link feeds subproperty":            (AIFIG.fig7_a, FA.depicts, AIFIG.smallDiffusion),
}
not_entailed = {"no downward chain: sibling panel's dataset": (AIFIG.fig8_a, FA.depicts, LPWC_D["conll-2003"])}
ent_ok = True
for name, t in entailments.items():
    hit = t in wg
    ent_ok &= hit
    print(f"[owl] {'entailed' if hit else 'MISSING '}  {name}")
for name, t in not_entailed.items():
    hit = t in wg
    ent_ok &= not hit
    print(f"[owl] {'absent  ' if not hit else 'WRONGLY entailed'}  {name}")
print(f"[owl] {sum(t in wg for t in entailments.values())}/{len(entailments)} expected entailments hold; "
      f"{sum(t not in wg for t in not_entailed.values())}/{len(not_entailed)} non-entailments hold")
inferred = {(s, p, o_) for s, p, o_ in wg
            if ((p == FA.depicts) or (p == RDF.type and str(o_).startswith(str(FA))))
            and (s, p, o_) not in g_data and (s, p, o_) not in inherited_t}

g_inf = G.inferred
ctx = ds.graph(g_inf)
for t in inferred:
    ctx.add(t)
act, reasoner = AIFIG.act_reasoning, AIFIG.hermit
for t in [(g_inf, RDF.type, FAGO.AssertionGraph), (g_inf, PROV.wasGeneratedBy, act),
          (act, RDF.type, FAGO.ExtractionActivity), (act, PROV.wasAssociatedWith, reasoner),
          (act, PROV.endedAtTime, Literal(datetime.datetime.now(datetime.timezone.utc)
                                          .replace(microsecond=0), datatype=XSD.dateTime)),
          (reasoner, RDF.type, PROV.SoftwareAgent),
          (reasoner, SCHEMA.name, Literal("HermiT (bundled with owlready2)")),
          (reasoner, SCHEMA.softwareVersion, Literal(f"owlready2 {owlready2.VERSION}"))]:
    default.add(t)
for c in named:
    default.add((act, PROV.used, c.identifier))
print(f"[owl] inferred entity links and types: {len(inferred)} triples (stored in graph 'inferred')")

# --- 6. faulty records -------------------------------------------------------------------
CC = rdflib.Namespace("http://creativecommons.org/ns#")


def drop(*pattern):
    return lambda g: [g.remove(t) for t in list(g.triples(pattern))]


def add(*triple):
    return lambda g: g.add(triple)


def both(*fs):
    return lambda g: [f(g) for f in fs]


PO = rdflib.Namespace("http://www.essepuntato.it/2008/12/pattern#")
# name: (mutation, node at which a violation is expected)
mutations = {
    "figure outside any paper version": (drop(None, PO.contains, AIFIG.fig1), AIFIG.fig1),
    "figure with neither panels nor visual type": (drop(AIFIG.fig4, FAGO.visualType, None), AIFIG.fig4),
    "panel with two visual types": (add(AIFIG.fig2_a, FAGO.visualType, FAGOV.BarChart), AIFIG.fig2_a),
    "figure without function": (drop(AIFIG.fig6, FAGO.function, None), AIFIG.fig6),
    "panel without function, none on its figure": (drop(AIFIG.fig8_b, FAGO.function, None), AIFIG.fig8),
    "panel without visual type, none on its figure": (drop(AIFIG.fig8_a, FAGO.visualType, None), AIFIG.fig8_a),
    "panel outside any figure": (drop(AIFIG.fig7, FAGO.hasPanel, AIFIG.fig7_b), AIFIG.fig7_b),
    "visual type outside the scheme": (both(drop(AIFIG.fig2_b, FAGO.visualType, None),
                                            add(AIFIG.fig2_b, FAGO.visualType, FAGOV.Results)), AIFIG.fig2_b),
    "mentioned in something that is not a section": (add(AIFIG.fig1, FAGO.mentionedIn, AIFIG.fig2), AIFIG.fig1),
    "chart data without format": (drop(AIFIG.fig2a_data, DCT.conformsTo, None), AIFIG.fig2a_data),
    "figure without image file": (drop(AIFIG.fig6, SCHEMA.image, None), AIFIG.fig6),
    "licence without described reuse terms": (both(drop(AIFIG.fig4, DCT.license, None),
                                                   add(AIFIG.fig4, DCT.license, URIRef("http://example.org/my-licence"))), AIFIG.fig4),
    "reprinted figure without licence or rights": (both(drop(AIFIG.fig4, DCT.license, None),
                                                        drop(AIFIG.fig4, DCT.rights, None)), AIFIG.fig4),
    "adapted from no-derivatives work without permission": (drop(AIFIG.fig5, DCT.rights, None), AIFIG.fig5),
    "description without date": (drop(AIFIG.desc1, DCT.created, None), AIFIG.desc1),
    "description without generator or author": (drop(AIFIG.desc1, PROV.wasGeneratedBy, None), AIFIG.desc1),
    "confidence outside [0,1]": (both(drop(AIFIG.desc1, FAGO.confidence, None),
                                      add(AIFIG.desc1, FAGO.confidence, Literal("1.4", datatype=XSD.decimal))), AIFIG.desc1),
    "personal note without access right": (drop(AIFIG.note1, DCT.accessRights, None), AIFIG.note1),
    "assertion graph without activity": (drop(G["p1-types"], PROV.wasGeneratedBy, None), G["p1-types"]),
    "activity without end time": (drop(AIFIG.act_vt1, PROV.endedAtTime, None), AIFIG.act_vt1),
    "model without version": (drop(AIFIG.qwen, SCHEMA.softwareVersion, None), AIFIG.act_vt1),
    "prompt without text or file": (drop(AIFIG.prompt_vt_v1, SCHEMA.text, None), AIFIG.prompt_vt_v1),
}
caught = 0
for name, (mutate, node) in mutations.items():
    g = union(ds)
    mutate(g)
    bad_ok, _, violated, _w = shacl(g, with_results=True)
    hit = (not bad_ok) and node in violated
    caught += hit
    print(f"[mutation] {'caught ' if hit else 'MISSED '} {name}  (violation at {node.split('/')[-1]})")
print(f"[mutation] {caught}/{len(mutations)} faulty records rejected at the intended node")

# --- 7. competency questions ---------------------------------------------------------------
ds.graph(URIRef("https://w3id.org/fago/ontology")).__iadd__(g_onto)


def ln(x):
    if x is None:
        return "None"
    v = str(x)
    return v.rstrip("/").split("/")[-1].split("#")[-1] if isinstance(x, URIRef) else v


T, F_ = "true", "false"
QW = ("Qwen3-VL", "illustrative")
RULES_V = f"fago-rules 1.0.0; pySHACL {pyshacl.__version__}"
# query: (number of leading columns compared, expected rows) -- exact match of the row set
EXPECTED = {
    "cq1": (5, {("fig2", "fig2_a", "TrainingCurve", m, "2501.00001-fig2a.vl.json") for m in ("bert", "ourTagger")}),
    "cq2": (7, {("fig1", "CC BY 4.0", "paper version", T, T, T, T), ("fig2", "CC BY 4.0", "paper version", T, T, T, T),
                ("fig3", "no public licence", "paper version", F_, F_, F_, F_),
                ("fig4", "CC BY 4.0", "figure", T, T, T, T),
                ("fig5", "no public licence", "figure", F_, F_, F_, F_),
                ("fig6", "CC BY-NC-ND 4.0", "paper version", T, F_, F_, T),
                ("fig7", "CC BY-NC-ND 4.0", "paper version", T, F_, F_, T),
                ("fig8", "CC BY 4.0", "paper version", T, T, T, T)}),
    "cq3": (4, {("fig1", "Claude", "digitalCreation", F_), ("fig3", "Gemini", "trainedAlgorithmicMedia", T)}),
    "cq4": (7, {("fig2", "fig2", "None", *QW, "2026-11-20", "0.74"),
                ("fig2", "fig2_a", "annotator 3", "None", "None", "None", "None")}
               | {(f, *["None"] * 6) for f in ("fig3", "fig4", "fig5", "fig6", "fig7", "fig8")}),
    "cq5": (6, {("fig2", "function", "Results", *QW, "annotator 3"),
                ("fig2_a", "function", "Results", "FAGO inheritance rules", RULES_V, "None"),
                ("fig2_a", "visualType", "TrainingCurve", *QW, "annotator 3"),
                ("fig2_b", "function", "MethodOverview", *QW, "annotator 3"),
                ("fig2_b", "visualType", "PromptResponseExample", *QW, "annotator 3")}),
    "cq6": (6, {("fig4", "reproduced", "fig2", "p1_pre", "CC BY 4.0", "Reprinted from [7] under CC BY 4.0."),
                ("fig5", "adapted", "fig6", "p3_pre", "CC BY-NC-ND 4.0", "Adapted from [12] with the authors' permission.")}),
    "cq7": (4, {("fig2", "Good baseline comparison for my related-work slide.", t, "NON_PUBLIC")
                for t in ("TrainingCurve", "PromptResponseExample")}),
    "cq9": (3, {("fig1", "fig1", "entity link"), ("fig1", "fig1", "keyword")}),
    "cq10": (3, {("fig1", "3 Method", "Figure 1 gives an overview of our tagger."),
                 ("fig1", "3 Method", "As Figure 1 shows, the span classifier reads every candidate span from the encoder output and assigns it an entity type or none.")}),
    "cq8": (5, {("fig6", "p3_pre", "CC BY-NC-ND 4.0", "0.91", "AIFig similarity finder (image embeddings)")}),
}
NEGATIVE = [  # (query, text to replace, replacement): each must return no rows
    ("cq1", "lpwcd:conll-2003", "lpwcd:squad"),
    ("cq7", "GRAPH g:user17", "GRAPH g:user99"),
    ("cq8", "aifig:fig1", "aifig:fig3"),
    ("cq9", "transformer", "lstm"),
    ("cq10", "deo:Methods", "deo:Results"),
]
files = {os.path.basename(f).split("_")[0]: f for f in glob.glob(os.path.join(root, "examples", "queries", "cq*.rq"))}
# schema.org export: every figure becomes an ImageObject with an image URL and a licence
exp = rdflib.Graph()
for t in ds.query(open(os.path.join(root, "examples", "queries", "export_schemaorg.rq")).read()):
    exp.add(t)
imgs = set(exp.subjects(RDF.type, SCHEMA.ImageObject))
exp_ok = len(imgs) == 8 and all((i, SCHEMA.license, None) in exp and (i, SCHEMA.contentUrl, None) in exp for i in imgs)
exp.bind("schema", SCHEMA)
exp.serialize(os.path.join(root, "examples", "schemaorg-figures.jsonld"), format="json-ld",
              context={"@vocab": "https://schema.org/"}, indent=2)
print(f"[web] {'ok   ' if exp_ok else 'WRONG'} schema.org export: {len(imgs)} ImageObjects, each with contentUrl and license "
      f"(examples/schemaorg-figures.jsonld)")
all_ok = True
for key in sorted(files):
    rows = [tuple(ln(x) for x in r) for r in ds.query(open(files[key]).read())]
    k, want = EXPECTED[key]
    got = {r[:k] for r in rows}
    good = got == want and len(rows) == len(want)
    all_ok &= good
    print(f"[cq] {'ok   ' if good else 'WRONG'} {os.path.basename(files[key])}: {len(rows)} row(s)")
    if not good:
        print("       expected:", sorted(want)); print("       got:     ", sorted(rows))
neg_ok = True
for key, old, new in NEGATIVE:
    q = open(files[key]).read()
    assert old in q, (key, old)
    n = len(list(ds.query(q.replace(old, new))))
    neg_ok &= n == 0
    print(f"[cq] {'ok   ' if n == 0 else 'WRONG'} {key} with {new.split()[-1]}: {n} row(s), expected 0")
print(f"[cq] all {len(files)} competency questions return exactly the expected rows: {all_ok}; "
      f"distractors return nothing: {neg_ok}")

if not dl_ok or undescribed or not ok or not exp_ok or not inh_ok or not ent_ok or caught != len(mutations) or not all_ok or not neg_ok:
    sys.exit(1)
