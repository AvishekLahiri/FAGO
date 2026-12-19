"""Count what is in AIFig-KG and check the structure of the merged graph (every check should give 0).
Usage: python scripts/kg_stats.py"""
from kg import load

st = load(ontology=False)
PX = """PREFIX fago: <https://w3id.org/fago/ontology#> PREFIX fagoai: <https://w3id.org/fago/ai#> PREFIX g: <https://w3id.org/aifig/graph/>
PREFIX schema: <https://schema.org/> PREFIX po: <http://www.essepuntato.it/2008/12/pattern#> PREFIX prov: <http://www.w3.org/ns/prov#>
PREFIX dcterms: <http://purl.org/dc/terms/> PREFIX fabio: <http://purl.org/spar/fabio/> """
ARXIV = "<http://arxiv.org/licenses/nonexclusive-distrib/1.0/>"
one = lambda s: int(next(iter(st.query(PX + s)))[0].value)
count = lambda pattern: one(f"SELECT (COUNT(DISTINCT ?x) AS ?n) WHERE {{ {pattern} }}")
groups = lambda body, having: one(f"SELECT (COUNT(*) AS ?n) WHERE {{ SELECT ?x WHERE {{ {body} }} GROUP BY ?x HAVING ({having}) }}")

STATS = {"papers": "?x a fabio:Preprint", "figures": "?x a fago:Figure", "figures with panels": "?x fago:hasPanel ?p", "panels": "?x a fago:Panel",
         "figures with caption": "?x a fago:Figure ; schema:caption ?c", "figures with citing sentences": "?x a fago:Figure ; fago:mentionText ?c",
         "assertion graphs": "?x a fago:AssertionGraph FILTER(?x != g:inherited)",
         "entities": "?f fagoai:showsTask|fagoai:showsMethod|fagoai:showsDataset|fagoai:showsMetric ?x",
         **{f"entities: {k.lower()}s": f"?f fagoai:shows{k} ?x" for k in ("Task", "Method", "Dataset", "Metric")}}
for k, p in STATS.items(): print(f"{k:32s}{count(p):>10,}")
print(f"{'distinct stated triples':32s}" + format(one("SELECT (COUNT(*) AS ?n) WHERE { SELECT DISTINCT ?s ?p ?o WHERE { GRAPH ?g { ?s ?p ?o } FILTER(?g != g:inherited) } }"), ">10,"))

CHECKS = {
    "figures not in exactly one paper version": groups("?x a fago:Figure . OPTIONAL { ?v po:contains ?x }", "COUNT(DISTINCT ?v) != 1"),
    "panels not in exactly one figure": groups("?x a fago:Panel . OPTIONAL { ?v fago:hasPanel ?x }", "COUNT(DISTINCT ?v) != 1"),
    "figures or panels with several visual types": groups("?x fago:visualType ?t", "COUNT(DISTINCT ?t) > 1"),
    "panels without type, function or licence": count("?x a fago:Panel FILTER(!EXISTS{?x fago:visualType ?t} || !EXISTS{?x fago:function ?f} || !EXISTS{?x dcterms:license ?l})"),
    "captions or citing text under arXiv's default licence": count(f"?v dcterms:license {ARXIV} ; po:contains ?f . ?f fago:hasPanel? ?x . ?x schema:caption|fago:mentionText ?t"),
    "assertion graphs without agent": count("?x a fago:AssertionGraph FILTER NOT EXISTS { ?x prov:wasGeneratedBy/prov:wasAssociatedWith ?a }")}
print("\nchecks (expected 0)")
for k, v in CHECKS.items(): print(f"{k:56s}{v}")
raise SystemExit(any(CHECKS.values()))
