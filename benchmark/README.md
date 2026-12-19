# Benchmark

| file | content |
|---|---|
| `train.jsonl`, `train_papers.csv` | 520 figures from 109 papers: training, prompt design, model selection, cross-validation |
| `test.jsonl`, `test_papers.csv` | 200 figures from 62 other papers, at most four per paper |
| `predictions/` | output of the nine systems of Table 2 on the test split |

The splits share no paper. One JSON object per figure:

| key | content |
|---|---|
| `fig_id` | arXiv id and figure number, e.g. `2412.19663-fig2` |
| `vt` | visual type (FAGO concept) |
| `fn` | one or more scientific functions |
| `tasks`, `methods`, `datasets`, `metrics` | names of the entities shown |
| `panels` | labelled panels; each has a `letter` and only the values that differ from the figure's |
| `kw`, `note` | optional keywords and remarks |

Missing keys mean "none". The label definitions are in [`../pipeline/guide.md`](../pipeline/guide.md).

Images and captions are not included, because many of the papers do not allow redistribution. [`../pipeline`](../pipeline) describes how to extract them from arXiv.

```bash
python scripts/evaluate.py my_predictions.jsonl
python scripts/evaluate.py benchmark/predictions/qwen3.8-27b.jsonl benchmark/predictions/qwen3.8-27b_lora.jsonl --boot 1000   # paired bootstrap over papers, as in the paper
```
