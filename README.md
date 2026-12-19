# FAGO: An Ontology for Figures in Scholarly Papers

**FAGO** (FAceted fiGure Ontology) is a modular OWL 2 DL ontology that describes scholarly figures as resources in their own right: what they look like, why they are in the paper, which research entities they show, how they may be reused, and where each statement comes from.

**AIFig-KG** is a knowledge graph built with FAGO: 38,120 figures from 4,870 AI papers (arXiv versions, 2024–2026, 45 ICORE2026 A\*/A venues).

This repository holds the ontology, the knowledge graph, the benchmark and the code for the paper *FAGO: An Ontology for Figures in Scholarly Papers* (Avishek Lahiri and Debarshi Kumar Sanyal, Indian Association for the Cultivation of Science).

| folder | content |
|---|---|
| [`ontology/`](ontology) | FAGO core, AI-specific layer, licence terms, SHACL shapes, inheritance rules; [list of terms](ontology/TERMS.md) |
| [`kg/`](kg) | AIFig-KG as named RDF graphs |
| [`queries/`](queries) | the SPARQL queries of the paper, with complete results |
| [`benchmark/`](benchmark) | 720 labelled figures with paper-disjoint splits, and the test predictions of every system |
| [`examples/`](examples) | a small synthetic graph that uses all of FAGO, with ten competency-question queries |
| [`corpus/`](corpus) | venues, sampled papers and their arXiv licences, and the scripts that collected them |
| [`pipeline/`](pipeline) | figure extraction, annotation, LoRA training, baselines and graph construction |
| [`scripts/`](scripts) | validation, queries, statistics and evaluation |

## Quick start

```bash
pip install -r requirements.txt

python scripts/run_queries.py queries/*.rq            # query AIFig-KG
python scripts/kg_stats.py                            # counts and structure checks
python scripts/evaluate.py benchmark/predictions/*.jsonl   # Table 2 of the paper
python scripts/validate.py                            # test the ontology (needs a JDK)
```

No SPARQL server is needed: the scripts load the graph into an in-memory store.

## Ontology

| module | IRI | own terms |
|---|---|---|
| `fago.ttl` | `https://w3id.org/fago/ontology` | 9 classes, 7 object properties, 4 datatype properties |
| `fago-ai.ttl` | `https://w3id.org/fago/ai` | 4 classes, 5 object properties |
| `fago-licences.ttl` | `https://w3id.org/fago/licences` | reuse terms of common licences, in ccREL |
| `fago-shapes.ttl`, `fago-rules.ttl` | | SHACL shapes; rules that pass values from figures to panels and licences from papers to figures |

`fago-all.ttl` imports the first three. The two modules together define 30 concepts for visual types and scientific functions. FAGO reuses FaBiO, DoCO, SKOS, PROV-O, Web Annotation, Dublin Core and ccREL. To cover another discipline, import the core and add a layer in the way `fago-ai.ttl` does.

`validate.py` checks the OWL 2 DL profile, consistency and expected entailments (HermiT), SHACL conformance, the inheritance rules, the rejection of 22 faulty records, and the competency questions on the example graph.

## Knowledge graph

`aifig-kg.trig.gz` holds the stated graph (TriG) and `aifig-kg-inherited.nq.gz` the values added by the inheritance rules (N-Quads, in their own named graph).

| | |
|---|---:|
| papers / figures | 4,870 / 38,120 |
| figures with panels / panels | 7,989 / 25,411 |
| entities (tasks, methods, datasets, metrics) | 57,654 (8,714 / 28,900 / 9,398 / 10,642) |
| assertion graphs | 20,014 |
| distinct stated triples | 1,042,014 |

Statements are grouped into one assertion graph per paper and kind of statement. Each graph records the software or model, the prompt and the time. The graph conforms to the FAGO SHACL shapes.

Entity names that differ only in case are one entity. The entity vocabulary is taken from the figure-level entities; 268 panel-level statements that use a name outside it are left out. Where a figure repeats a panel letter, the later panels get an identifier ending in `-2`, `-3` and so on.

### Queries of the paper

| query | result |
|---|---|
| [`imagenet_main_result_charts.rq`](queries/imagenet_main_result_charts.rq) | [21 figures](queries/results/imagenet_main_result_charts.csv) from 16 papers |
| [`reusable_transformer_diagrams.rq`](queries/reusable_transformer_diagrams.rq) | [39 figures](queries/results/reusable_transformer_diagrams.csv) (one row per figure and method name) |
| [`functions_by_venue.rq`](queries/functions_by_venue.rq) | [functions per venue](queries/results/functions_by_venue.csv), e.g. qualitative results: CVPR 38.1%, ACL 8.6% |

### Limits

- Visual types, functions, panels and entities in AIFig-KG are model output; see the benchmark for the accuracy to expect.
- Entities are identified by name and are not linked to external knowledge bases, so "ImageNet" and "ImageNet-1K" are separate.
- AIFig-KG has no values for creation tools, added descriptions, user notes, chart data or links between figures. FAGO supports them, and the example graph shows how.
- Image files are not distributed here. Each figure links to its page in the arXiv PDF through `schema:url`; the `https://w3id.org/aifig/image/` IRIs are identifiers only.

## Results

Test split of the benchmark: 200 figures from 62 papers.

| system | visual type acc. | macro-F1 | κ | family | function micro-F1 | exact | panels F1 | entities F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| *Linear probe* | | | | | | | | |
| C-RADIOv4-H (image) | .630 | .459 | .595 | .855 | .560 | .365 | – | – |
| C-RADIOv4-H + Qwen3-Embedding (text) | .665 | .541 | .634 | .880 | .683 | .540 | – | – |
| *Zero-shot* | | | | | | | | |
| Qwen3-VL-8B-Instruct | .655 | .635 | .624 | .885 | .635 | .590 | .872 | .604 |
| Qwen3.5-9B | .725 | .667 | .700 | .905 | .718 | .650 | .838 | .664 |
| Gemma 4 31B-it | .725 | .698 | .702 | .890 | .735 | .615 | **.969** | .701 |
| Qwen3.8-27B | .745 | .736 | .723 | .910 | .744 | .695 | .929 | **.708** |
| *Fine-tuned* | | | | | | | | |
| Qwen3.5-9B LoRA | .795 | .718 | .777 | **.940** | .806 | .760 | .947 | .689 |
| Qwen3.8-27B LoRA | **.810** | **.760** | **.794** | .915 | **.850** | **.805** | **.969** | .687 |
| Qwen3.8-27B LoRA + base entities (used for AIFig-KG) | **.810** | **.760** | **.794** | .915 | **.850** | **.805** | **.969** | **.708** |

## Licence

- Ontology, knowledge graph, benchmark labels and other data: [CC BY 4.0](LICENSE-CC-BY-4.0.txt).
- Code: [MIT](LICENSE).
- Captions and citing sentences in AIFig-KG are quoted from papers and stay under the licence of their paper, which the graph records for every paper and figure. They are included only for papers under a Creative Commons licence or CC0. For papers under arXiv's default licence the graph has metadata, section headings, locations and annotations only.

## Citation

```bibtex
@inproceedings{lahiri2027fago,
  title     = {{FAGO}: An Ontology for Figures in Scholarly Papers},
  author    = {Lahiri, Avishek and Sanyal, Debarshi Kumar},
  booktitle = {Proceedings of the ACM Web Conference 2027 (WWW '27)},
  year      = {2027}
}
```

Questions, corrections and extensions are welcome as GitHub issues and pull requests.
