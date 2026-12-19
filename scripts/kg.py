"""Load AIFig-KG and the ontology into an in-memory Oxigraph store (shared by run_queries.py and kg_stats.py)."""
import gzip, os
import pyoxigraph as ox

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


def load(ontology=True):
    st = ox.Store()
    st.bulk_load(input=gzip.open(f"{ROOT}/kg/aifig-kg.trig.gz"), format=ox.RdfFormat.TRIG)
    st.bulk_load(input=gzip.open(f"{ROOT}/kg/aifig-kg-inherited.nq.gz"), format=ox.RdfFormat.N_QUADS)
    # the default graph becomes the merge of all graphs (the named graphs stay), so queries need no GRAPH clause
    named = [q for q in st if q.graph_name != ox.DefaultGraph()]
    st.bulk_extend(ox.Quad(q.subject, q.predicate, q.object) for q in named)
    if ontology:
        for f in ("fago.ttl", "fago-ai.ttl", "fago-licences.ttl"):
            st.load(path=f"{ROOT}/ontology/{f}", format=ox.RdfFormat.TURTLE)
    return st
