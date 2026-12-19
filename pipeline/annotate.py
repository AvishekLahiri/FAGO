"""Annotate figures with FAGO using an open-weight VLM served by vLLM (OpenAI-compatible API).

Input per figure: the image, figure number, section, caption, panel sub-captions and citing sentences, plus the paper's
title and abstract. The system prompt is guide.md and the clarifications below. vLLM's structured decoding enforces the
JSON schema with the FAGO concepts. Output: one JSON line per figure. Resumable: finished figures are skipped.

Usage: annotate.py --work WORK_DIR --figs figures_NAME.jsonl --papers papers_NAME.jsonl --out OUT.jsonl
       [--ids ids.txt] [--url http://localhost:8011/v1] [--model base|fago] [--max-side 1600] [--conc 24]
"""
import argparse, base64, concurrent.futures as cf, io, json, os, sys, time
from PIL import Image
from openai import OpenAI

VT = ["LineChart", "TrainingCurve", "BarChart", "ScatterPlot", "EmbeddingPlot", "Heatmap", "ConfusionMatrix",
      "AttentionMap", "Chart", "Diagram", "Flowchart", "NeuralArchitecture", "Image", "ImageGrid", "GeneratedSamples",
      "Screenshot", "Illustration", "TextOrCode", "PromptResponseExample", "TableImage", "OtherVisual"]
FN = ["MethodOverview", "TaskIllustration", "DataDescription", "MainResult", "AblationStudy", "QualitativeResults",
      "Analysis", "Results", "OtherFunction"]
ENT = ["tasks", "methods", "datasets", "metrics"]
strs = {"type": "array", "items": {"type": "string"}}
PANEL = {"type": "object", "properties": {"letter": {"type": "string"}, "vt": {"enum": VT},
         "fn": {"type": "array", "items": {"enum": FN}}, **{e: strs for e in ENT}},
         "required": ["letter"], "additionalProperties": False}
SCHEMA = {"type": "object", "properties": {
    "vt": {"enum": VT}, "fn": {"type": "array", "items": {"enum": FN}, "minItems": 1, "maxItems": 3},
    **{e: strs for e in ENT}, "panels": {"type": "array", "items": PANEL}, "kw": strs},
    "required": ["vt", "fn", "tasks", "methods", "datasets", "metrics", "panels", "kw"], "additionalProperties": False}

HERE = os.path.dirname(os.path.abspath(__file__))
GUIDE = open(os.path.join(HERE, "guide.md")).read()
GUIDE = GUIDE.split("## Fields", 1)[1]
SYSTEM = ("You annotate figures from AI research papers with the FAGO ontology. You see the figure image and its "
          "caption, panel sub-captions and the sentences that cite it. Follow this annotation guide exactly.\n\n## Fields"
          + GUIDE + "\n\n## Output\nReturn one JSON object with keys vt, fn, tasks, methods, datasets, metrics, panels, kw. "
          "Entity lists hold short names as written in the figure or caption; use [] when none is shown. "
          "`panels` is [] unless the figure has labelled panels ((a), (b), ...) that are separate visual units; "
          "give each panel only the fields that differ from the figure. Do not output the `note` field.")


def img_url(path, max_side):
    im = Image.open(path).convert("RGB")
    if max(im.size) > max_side:
        im.thumbnail((max_side, max_side))
    b = io.BytesIO(); im.save(b, "PNG")
    return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()


ENTITY_RULES = ("\n\n## Entity naming (pipeline clarifications)\n"
    "- `tasks`: the research task the figure is about, usually the paper's task as named in its title/abstract "
    "(e.g. 'time series forecasting', 'hyperspectral demosaicking'); keep it the same across the paper's figures. "
    "Not benchmark sub-categories or axis labels.\n"
    "- `methods`: the paper's own method by its name from the title/abstract (never 'Ours' or 'Proposed'), and the "
    "named baselines, models or algorithms shown. Modules/components of a method go in `kw`, not `methods`.\n"
    "- `datasets`: named datasets or benchmarks. `metrics`: evaluation measures shown (axis quantities such as accuracy, "
    "FID, MSE); not loss terms inside a diagram, not generic counts.\n"
    "- Use the full name with its abbreviation in parentheses when both appear (e.g. 'true positive rate (TPR)').")
VT_RULES = ("\n\n## Visual type clarifications (pipeline)\n"
    "- Box plots, violin plots, radar, pie, coefficient/forest plots, and a figure of stacked plots of different chart "
    "kinds -> `Chart` (not BarChart/ScatterPlot).\n"
    "- Any plot of learned latent spaces or embeddings (t-SNE, UMAP, PCA, latent/state-space representations) -> "
    "`EmbeddingPlot`, even when drawn as scatter points or trajectories.\n"
    "- Line plots whose x-axis is training steps, iterations, epochs, or data/model size -> `TrainingCurve`.\n"
    "- Captures of software, web pages, online maps or user interfaces -> `Screenshot`.\n"
    "- `GeneratedSamples` vs `ImageGrid`: images produced by a generative model -> `GeneratedSamples`; this includes "
    "outputs of the paper's method or baselines that generate, synthesise, edit, stylise, translate, animate, inpaint or "
    "sample images, videos, faces or 3D shapes (diffusion, GAN, VAE, text-to-image, lip-sync, face swap), also in "
    "ablations and comparisons. Restoration or enhancement results (denoising, low-light), detection/segmentation/"
    "tracking overlays, 3D reconstructions and dataset examples -> `ImageGrid`.\n"
    "- `NeuralArchitecture` vs `Flowchart`: a method/framework overview whose boxes are neural network modules "
    "(encoders, transformers, attention, decoders, diffusion U-Nets, LLMs with trainable parts) -> `NeuralArchitecture`, "
    "even when titled 'framework' or 'pipeline'; `Flowchart` for process steps, data-processing or annotation "
    "pipelines, agent workflows and algorithms without network internals.\n"
    "- Pictorial drawings with icons, objects or cartoons that explain an idea -> `Illustration`; abstract boxes, nodes "
    "and edges -> `Diagram` (or `Flowchart` for a process/pipeline, `NeuralArchitecture` for network layers/blocks, "
    "including a model's architecture drawn as modules).")
PANEL_RULES = ("\n\n## Panels (pipeline clarifications)\n"
    "- Create panels only for separate plots or images that carry their own letter ((a), (b), ...) in the figure or a "
    "sub-caption. Parts described only as left/right/top/bottom are not panels: annotate them at figure level.\n"
    "- Letters that label the columns or rows of one comparison grid (e.g. (a) Noisy (b) Method A (c) Ours) and letters "
    "on parts of one framework diagram are not panels: return [].")
PROMPT = SYSTEM + ENTITY_RULES + VT_RULES + PANEL_RULES
PAPERS = {}   # arXiv id -> {title, abstract}


def context(r, ncite=3):
    pan = [f"  {p['letter']} {p['caption'][:200]}" for p in r["panels"]]
    ms = [f"  - [{m['section']}{' (appendix)' if m['appendix'] else ''}] {m['text'][:400]}" for m in r["mentions"][:ncite]]
    pc = PAPERS.get(r["paper"])
    head = f"Paper: {pc['title']}\nAbstract: {pc['abstract'][:1500]}\n\n" if pc else ""
    return head + (f"{r['figure_number']} | section: {r['section']}{' (appendix)' if r['appendix'] else ''}\n"
            f"Caption: {r['caption'][:1200]}\n" + (f"Panel sub-captions ({len(pan)}):\n" + "\n".join(pan) + "\n" if pan else "")
            + ("Citing sentences:\n" + "\n".join(ms) + "\n" if ms else "Citing sentences: none\n"))


def messages(r, work, max_side):
    return [{"role": "system", "content": PROMPT},
            {"role": "user", "content": [{"type": "image_url", "image_url": {"url": img_url(os.path.join(work, r["image"]), max_side)}},
                                         {"type": "text", "text": context(r)}]}]


def clean(o):
    out = {"vt": o["vt"], "fn": list(dict.fromkeys(o["fn"]))}
    for e in ENT:
        v = [x.strip() for x in o.get(e, []) if x.strip()]
        if v: out[e] = list(dict.fromkeys(v))
    if o.get("panels"):
        out["panels"] = o["panels"]
    if o.get("kw"): out["kw"] = o["kw"]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True); ap.add_argument("--figs", required=True); ap.add_argument("--papers", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--ids", default="", help="default: every figure that has an image")
    ap.add_argument("--url", default="http://localhost:8011/v1"); ap.add_argument("--model", default="base")
    ap.add_argument("--max-side", type=int, default=1600); ap.add_argument("--conc", type=int, default=24)
    ap.add_argument("--max-tokens", type=int, default=6000); ap.add_argument("--timeout", type=float, default=900)
    a = ap.parse_args()
    for l in open(os.path.join(a.work, a.papers)):
        p = json.loads(l); PAPERS[p["paper"]] = p
    R = {r["fig_id"]: r for r in map(json.loads, open(os.path.join(a.work, a.figs)))}
    ids = open(a.ids).read().split() if a.ids else \
        [i for i, r in R.items() if r.get("image") and os.path.exists(os.path.join(a.work, r["image"]))]
    done = {json.loads(l)["fig_id"] for l in open(a.out)} if os.path.exists(a.out) else set()
    todo = [i for i in ids if i not in done]
    cli = OpenAI(base_url=a.url, api_key="x", timeout=a.timeout)
    extra = {"chat_template_kwargs": {"enable_thinking": False}, "structured_outputs": {"json": SCHEMA}}

    def one(fid):
        for attempt in range(3):
            try:
                resp = cli.chat.completions.create(model=a.model, messages=messages(R[fid], a.work, a.max_side),
                                                   temperature=0.0, max_tokens=a.max_tokens, extra_body=extra)
                return {"fig_id": fid, **clean(json.loads(resp.choices[0].message.content))}
            except Exception as e:
                err = repr(e)[:300]
        return {"fig_id": fid, "_error": err}

    t0 = time.time()
    with open(a.out, "a") as fo, cf.ThreadPoolExecutor(a.conc) as ex:
        for res in ex.map(one, todo):
            fo.write(json.dumps(res) + "\n"); fo.flush()
    print(f"{len(todo)} figures in {time.time() - t0:.0f}s", file=sys.stderr)


if __name__ == "__main__":
    main()
