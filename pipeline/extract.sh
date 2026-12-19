#!/bin/bash
# LaTeX sources, figures, and title + abstract for one list of papers.
# Usage: extract.sh WORK_DIR DATA_DIR NAME     reads WORK_DIR/sample_NAME.csv and DATA_DIR/pdf/
# Output in WORK_DIR: src/, figures/, figures_NAME.jsonl, papers_NAME.jsonl
set -eu
H=$(cd "$(dirname "$0")" && pwd); W=$(realpath "$1"); D=$(realpath "$2"); N=$3
python "$H/fetch_sources.py" "$W" "sample_$N.csv"
python "$H/extract_figures.py" "$W" "$D" "sample_$N.csv"
cd "$W" && python "$H/paper_context.py" "papers_$N.jsonl" "sample_$N.csv"
