#!/bin/sh
# Regenerate the frozen review, all experiments, all figures and all three PDFs.
set -eu
cd "$(dirname "$0")/.."
export MPLBACKEND=Agg
export MPLCONFIGDIR="$PWD/.build/matplotlib"
mkdir -p "$MPLCONFIGDIR"
python tools/evidence.py
python -m unittest discover -s tests -v
python experiments/simulate.py
python figures/source/evidence.py
python figures/source/diagrams.py
python tools/supplement.py --pdf
(cd manuscript && latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex)
(cd submission && latexmk -pdf -interaction=nonstopmode -halt-on-error statement-of-significance.tex)
python tools/verify.py
