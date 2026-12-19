# Pipeline

Run from the repository root. `data/` holds the papers and `work/` the intermediate files. Annotation and training need an NVIDIA GPU with 48 GB (the paper used one L40S per model).

```bash
pip install -r pipeline/requirements.txt -r requirements.txt
mkdir -p data work
```

**1. Corpus.** The sample is given in `corpus/selection.csv` (5,023 papers; `corpus/corpus.csv` lists the 5,020 that could be downloaded, with licences). The PDFs take about 30 GB.

```bash
python corpus/arxiv_download.py corpus/selection.csv data     # PDFs and arXiv metadata, about 3 s per request
python corpus/build_manifest.py corpus/selection.csv data     # data/corpus.csv
```

`s2_harvest.py` and `select_sample.py` made the selection from the venues in `venues.json` through the Semantic Scholar API. Running them again gives a different sample, as the API's content changes.

**2. Benchmark figures and LoRA adapter.**

```bash
for s in train test; do
  cp benchmark/${s}_papers.csv work/sample_$s.csv
  bash pipeline/extract.sh work data $s
done
python pipeline/train_lora.py --model Qwen/Qwen3.8-27B-FP8 --work work --out work/lora     # -> work/lora/full
```

The adapter uses rank 16, α = 32, dropout 0.05, learning rate 1e-4 and two epochs (defaults of the script). The weights (about 320 MB) are not in this repository.

**3. Annotation.** The adapted model gives visual types, functions and panels; the base model gives the entities.

```bash
bash pipeline/serve.sh work/lora/full &          # wait until the server answers
bash pipeline/run_corpus.sh work data
```

To annotate only the test split:

```bash
IDS=work/test_ids.txt; python -c "import json; [print(json.loads(l)['fig_id']) for l in open('benchmark/test.jsonl')]" > $IDS
python pipeline/annotate.py --work work --figs figures_test.jsonl --papers papers_test.jsonl --ids $IDS --model fago --max-side 1024 --out work/adapted_test.jsonl
python pipeline/annotate.py --work work --figs figures_test.jsonl --papers papers_test.jsonl --ids $IDS --model base --out work/base_test.jsonl
python pipeline/merge_passes.py work/adapted_test.jsonl work/base_test.jsonl work/merged_test.jsonl
python scripts/evaluate.py work/merged_test.jsonl
```

**4. Knowledge graph.** Builds the named graphs, validates them with SHACL and applies the inheritance rules.

```bash
python pipeline/build_kg.py work/kg --work work --data data --adapter work/lora/full/adapter_model.safetensors
```

**Linear probes.**

```bash
for s in train test; do for f in image text; do
  python pipeline/probe_features.py $f --work work --name $s --labels benchmark/$s.jsonl
done; done
python pipeline/probe.py image work/probe_image.jsonl --work work
python pipeline/probe.py image+text work/probe_image_text.jsonl --work work
```

arXiv serves the latest version of a paper, so figures of papers revised after December 2026 can differ from those in the benchmark and the graph.
