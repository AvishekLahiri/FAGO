#!/bin/bash
# Extract and annotate the whole corpus in chunks of 100 papers, with serve.sh running.
# Usage: run_corpus.sh WORK_DIR DATA_DIR [URL]     DATA_DIR: corpus.csv and pdf/ (see ../corpus)
set -eu
H=$(cd "$(dirname "$0")" && pwd); W=$1; D=$2; URL=${3:-http://localhost:8011/v1}; mkdir -p "$W/annot"
python - "$D/corpus.csv" "$W" <<'PY'
import csv, sys
rows = list(csv.DictReader(open(sys.argv[1])))
for i in range(0, len(rows), 100):
    with open(f"{sys.argv[2]}/sample_c{i // 100:03d}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows[i:i + 100])
PY
for s in "$W"/sample_c*.csv; do
  n=$(basename "$s" .csv); n=${n#sample_}; A=$W/annot
  [ -f "$W/papers_$n.jsonl" ] || bash "$H/extract.sh" "$W" "$D" "$n"
  COMMON=(--work "$W" --figs "figures_$n.jsonl" --papers "papers_$n.jsonl" --url "$URL")
  python "$H/annotate.py" "${COMMON[@]}" --model fago --max-side 1024 --out "$A/adapted_$n.jsonl"
  python "$H/annotate.py" "${COMMON[@]}" --model base --max-side 1600 --out "$A/base_$n.jsonl"
  python "$H/merge_passes.py" "$A/adapted_$n.jsonl" "$A/base_$n.jsonl" "$A/merged_$n.jsonl"
done
cat "$W"/annot/merged_c*.jsonl > "$W/annot/merged.jsonl"
