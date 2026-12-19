# FAGO labelling guide

This text is part of the prompt (`annotate.py`). Output: one JSON object per figure.

## Fields
- `vt`: one visual type of the figure (FAGO Visual type scheme, most specific concept that fits).
  For a figure with panels of different types, `vt` is the type shared by most panels (the default),
  and panels of another type state their own `vt`.
- `fn`: one or more functions (Function scheme). Use the narrower Results concepts when clear:
  `MainResult` (method vs. baselines on the main benchmarks), `AblationStudy` (removing/changing parts of the
  method), `QualitativeResults` (example outputs shown as results), `Analysis` (behaviour beyond the main
  result: sensitivity, scaling, efficiency, error analysis, visualisation of internals). `Results` only when
  none of these is clearly right.
- `panels`: listed only when the figure has labelled panels ((a), (b), ...) that are separate visual units (labelled parts of a single diagram are not panels). Each panel:
  `letter`, and `vt` / `fn` / entities only where they differ from the figure (the figure is the default).
- `tasks`, `methods`, `datasets`, `metrics`: names of research entities the figure (or panel) shows, as named
  in the figure or its caption; the paper's own method by its name. Kept short; not linked to external KBs yet.
- `kw`: optional free keywords (e.g. "transformer", "diffusion").
- `note`: optional remark (e.g. "crop includes part of a table", "reprinted from [cite]").

## Visual type decisions
- Boxes and arrows of a system/pipeline -> `Flowchart`; a neural network's layers/blocks -> `NeuralArchitecture`;
  other structure diagrams (graphs, trees, concept maps, geometry) -> `Diagram`.
- Loss/accuracy vs. steps, epochs, data or model size -> `TrainingCurve`; other line plots -> `LineChart`.
- Bars, histograms -> `BarChart`; points -> `ScatterPlot`; t-SNE/UMAP/PCA of embeddings -> `EmbeddingPlot`;
  matrices of values -> `Heatmap`; confusion matrices -> `ConfusionMatrix`; attention/saliency/Grad-CAM -> `AttentionMap`;
  radar, pie, box, violin and mixed charts -> `Chart`.
- A grid of photos/renderings -> `ImageGrid`; if the grid shows images produced by a generative model ->
  `GeneratedSamples`; a single photo/rendering -> `Image`; UI captures -> `Screenshot`.
- Prompt/answer or chat exchange -> `PromptResponseExample`; other text, pseudo-code, equations -> `TextOrCode`.
- Conceptual drawing (teaser cartoon, icons, a scene sketch) -> `Illustration`; a table rendered as figure -> `TableImage`.

## Function decisions
- Teaser/Figure 1 that contrasts the problem with prior approaches -> `TaskIllustration` (plus `MethodOverview`
  if it also sketches the proposed method). A motivating chart showing the method winning -> `MainResult`.
- Dataset statistics, examples of data, annotation process -> `DataDescription`.
- Figures in an appendix follow the same rules (e.g. more qualitative samples -> `QualitativeResults`).
